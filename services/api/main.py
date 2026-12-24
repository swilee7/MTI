"""Service d'analyse (image ``mti-api``) : le seul composant qui exécute MediaPipe.

Routes :
    GET  /health
    GET  /exercises                     exercices disponibles (+ modèle ML présent ?)
    POST /videos                        analyse d'une vidéo importée (tâche de fond)
    GET  /sessions?kind=live|video      séances enregistrées, la plus récente d'abord
    GET  /sessions/{id}                 état, progression et bilan
    GET  /sessions/{id}/detail          répétitions et courbe d'angle (JSON, pour l'interface)
    GET  /sessions/{id}/files/{name}    fichiers du bilan (CSV, MP4, PNG, MD, JSON)
    WS   /live                          analyse en direct, image par image

Protocole WebSocket ``/live?exercise=squat&sets=3&reps=12&lite=0`` :
    serveur → {"type": "ready", "session_id": ...}
    client  → image JPEG (binaire)
    serveur → {"type": "frame", ...état...} puis l'image annotée en JPEG (binaire)
    client  → {"type": "start"}  démarrer sans attendre le cadrage
    client  → {"type": "stop"}   ; serveur → {"type": "summary", ...} puis fermeture
Le client n'envoie l'image suivante qu'après avoir reçu la précédente : le débit
s'adapte tout seul à la vitesse de traitement.

Confidentialité (ENF-07) : les images ne sont jamais écrites sur disque en mode
direct ; seuls les angles et le bilan le sont. Les origines autorisées pour la
WebSocket sont limitées (variable ``ALLOWED_ORIGINS``).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from coach import __version__
from coach.acquisition.sources import VIDEO_EXTENSIONS, VideoFileSource, resize_max_width
from coach.acquisition.writer import AnnotatedVideoWriter
from coach.config import STATES, list_exercises, load_exercise
from coach.ml.classifier import load_for_exercise
from coach.pipeline import CoachPipeline
from coach.pose.estimator import PoseEstimator
from coach.report import DISCLAIMER, write_report
from coach.session import SessionManager
from coach.ui.overlay import STATE_LABELS
from services.api.sessions import OUTPUTS_DIR, REPORT_FILES, SessionStore

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "500"))
MAX_CURVE_POINTS = 1200
ALLOWED_ORIGINS = {
    o.strip() for o in os.environ.get(
        "ALLOWED_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
    ).split(",") if o.strip()
}

app = FastAPI(title="Coach sportif virtuel – API d'analyse", version=__version__)
store = SessionStore(Path(os.environ.get("OUTPUTS_DIR", OUTPUTS_DIR)))
video_jobs = ThreadPoolExecutor(max_workers=int(os.environ.get("VIDEO_WORKERS", "1")))


def _exercise_or_404(name: str):
    if name not in list_exercises():
        raise HTTPException(404, f"Exercice inconnu : {name}")
    return load_exercise(name)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.get("/exercises")
def exercises() -> list[dict]:
    out = []
    for name in list_exercises():
        ex = load_exercise(name)
        sm = ex.state_machine
        out.append({
            "name": ex.name,
            "display_name": ex.display_name,
            "camera_view": ex.camera_view,
            "primary_metric": ex.primary_metric,
            "thresholds": {"up": sm.up, "down": sm.down, "rise": sm.rise},
            "direction": sm.direction,
            "category": ex.category,
            "description": ex.description,
            "phase_labels": {s: ex.phase_labels.get(s, STATE_LABELS[s]) for s in STATES},
            "checks": [{"label": r.label, "message": r.message, "view": r.view, "critical": r.critical} for r in ex.rules],
            "has_model": load_for_exercise(ex.name) is not None,
        })
    return out


# --------------------------------------------------------------------------- vidéo importée
def _analyze_video(sid: str, path: Path, exercise_name: str, sets: int, reps: int, lite: bool, use_ml: bool) -> None:
    ex = load_exercise(exercise_name)
    out = store.dir(sid)
    try:
        source = VideoFileSource(path)
        session = SessionManager(ex.name, sets, reps)
        writer = AnnotatedVideoWriter(out / "annotated.mp4", source.fps)
        classifier = load_for_exercise(ex.name) if use_ml else None
        total = max(1, source.frame_count)
        with PoseEstimator(model_complexity=0 if lite else 1) as est:
            pipe = CoachPipeline(ex, session, est, classifier)
            for i, (frame, t) in enumerate(source):
                res = pipe.process(frame, t)
                writer.write(res.image)
                if i % 15 == 0:
                    store.set_progress(sid, min(0.99, i / total))
        source.release()
        writer.close()
        write_report(session, out, ex.display_name, ex.primary_metric, use_target=False)
        store.update(sid, status="done", ml=classifier is not None)
    except Exception as exc:  # l'erreur est rapportée au client via /sessions/{id}
        store.update(sid, status="error", error=str(exc))
    finally:
        store.set_progress(sid, None)
        path.unlink(missing_ok=True)  # la vidéo brute n'est pas conservée


@app.post("/videos", status_code=202)
async def upload_video(
    file: UploadFile = File(...),
    exercise: str = Form("squat"),
    sets: int = Form(3),
    reps: int = Form(12),
    lite: bool = Form(False),
    use_ml: bool = Form(True),
) -> dict:
    _exercise_or_404(exercise)
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in VIDEO_EXTENSIONS:
        raise HTTPException(415, f"Format non pris en charge : {suffix or '?'} (attendu : {', '.join(VIDEO_EXTENSIONS)})")
    sid = store.new("video", exercise, filename=file.filename, sets=sets, reps=reps)
    dest = store.dir(sid) / f"input{suffix}"
    size = 0
    with open(dest, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB << 20:
                f.close()
                shutil.rmtree(store.dir(sid), ignore_errors=True)
                raise HTTPException(413, f"Vidéo trop volumineuse (max {MAX_UPLOAD_MB} Mo)")
            f.write(chunk)
    store.set_progress(sid, 0.0)
    video_jobs.submit(_analyze_video, sid, dest, exercise, sets, reps, lite, use_ml)
    return {"session_id": sid, "status": "running"}


# --------------------------------------------------------------------------- séances
@app.get("/sessions")
def sessions(kind: str | None = Query(None, pattern="^(live|video)$"), limit: int = 20) -> list[dict]:
    return store.list(kind)[:limit]


@app.get("/sessions/{sid}")
def session(sid: str) -> dict:
    if not store.exists(sid):
        raise HTTPException(404, "Séance introuvable")
    return store.meta(sid)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame()


def _records(df: pd.DataFrame) -> list[dict]:
    """Lignes d'un tableau, sans NaN (non représentable en JSON)."""
    return json.loads(df.to_json(orient="records", force_ascii=False))


@app.get("/sessions/{sid}/detail")
def session_detail(sid: str) -> dict:
    if not store.exists(sid):
        raise HTTPException(404, "Séance introuvable")
    meta = store.meta(sid)
    reps = _read_csv(store.dir(sid) / "reps.csv")
    frames = _read_csv(store.dir(sid) / "frames.csv")
    primary = _exercise_or_404(meta["exercise"]).primary_metric
    curve = pd.DataFrame()
    if primary in frames.columns:
        step = max(1, len(frames) // MAX_CURVE_POINTS)
        curve = frames[["t", primary]].iloc[::step].round(3).rename(columns={primary: "angle"})
    return {"reps": _records(reps), "curve": _records(curve)}


@app.get("/sessions/{sid}/files/{name}")
def session_file(sid: str, name: str):
    if name not in REPORT_FILES or not store.exists(sid):
        raise HTTPException(404, "Fichier introuvable")
    path = store.dir(sid) / name
    if not path.exists():
        raise HTTPException(404, "Fichier introuvable")
    return FileResponse(path, media_type=REPORT_FILES[name], filename=name)


# --------------------------------------------------------------------------- direct
class LiveSession:
    def __init__(self, exercise: str, sets: int, reps: int, lite: bool, use_ml: bool, hud: bool = True):
        self.ex = load_exercise(exercise)
        self.session = SessionManager(self.ex.name, sets, reps)
        self.estimator = PoseEstimator(model_complexity=0 if lite else 1)
        classifier = load_for_exercise(self.ex.name) if use_ml else None
        self.pipeline = CoachPipeline(self.ex, self.session, self.estimator, classifier, require_framing=True, hud=hud)
        self.ml = classifier is not None
        self.t0 = time.monotonic()

    def process(self, jpeg: bytes) -> tuple[dict, bytes]:
        frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("image JPEG illisible")
        frame = resize_max_width(frame, 640)
        res = self.pipeline.process(frame, time.monotonic() - self.t0)
        ok, buf = cv2.imencode(".jpg", res.image, [cv2.IMWRITE_JPEG_QUALITY, 75])
        s = self.session
        angle = res.metrics.get(self.ex.primary_metric, math.nan)
        state = {
            "type": "frame",
            "started": self.pipeline.started,
            "state": res.state,
            "set": s.current_set, "target_sets": s.target_sets,
            "rep_in_set": s.rep_in_set, "target_reps": s.target_reps,
            "total_reps": s.total_reps, "good_reps": s.good_reps,
            "partial_reps": len(s.partials),
            "angle": None if math.isnan(angle) else round(angle, 1),
            "person": res.landmarks is not None,
            "framing": res.framing.messages if res.framing else [],
            "notice": {"text": res.notice[0], "good": res.notice[1]} if res.notice else None,
            "messages": res.messages,
            "new_alerts": res.new_alerts,
            "objective_reached": s.objective_reached,
        }
        return state, buf.tobytes()

    def close(self) -> None:
        self.estimator.close()


@app.websocket("/live")
async def live(
    ws: WebSocket,
    exercise: str = "squat",
    sets: int = 3,
    reps: int = 12,
    lite: bool = False,
    use_ml: bool = True,
    hud: bool = True,
):
    origin = ws.headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        await ws.close(code=1008, reason="origine non autorisée")
        return
    if exercise not in list_exercises():
        await ws.close(code=1008, reason="exercice inconnu")
        return
    await ws.accept()
    live_session = await run_in_threadpool(LiveSession, exercise, sets, reps, lite, use_ml, hud)
    sid = store.new("live", exercise, sets=sets, reps=reps)
    await ws.send_json({"type": "ready", "session_id": sid, "exercise": live_session.ex.display_name,
                        "camera_view": live_session.ex.camera_view, "ml": live_session.ml, "disclaimer": DISCLAIMER})
    stopped = False
    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if msg.get("bytes") is not None:
                try:
                    state, jpeg = await run_in_threadpool(live_session.process, msg["bytes"])
                except ValueError as exc:
                    await ws.send_json({"type": "error", "message": str(exc)})
                    continue
                await ws.send_json(state)
                await ws.send_bytes(jpeg)
            elif msg.get("text"):
                cmd = json.loads(msg["text"]).get("type")
                if cmd == "start":
                    live_session.pipeline.start()
                elif cmd == "stop":
                    stopped = True
                    break
    except WebSocketDisconnect:
        pass
    finally:
        ex = live_session.ex
        summary = await run_in_threadpool(write_report, live_session.session, store.dir(sid), ex.display_name, ex.primary_metric, True)
        store.update(sid, status="done", ml=live_session.ml)
        live_session.close()
        if stopped:
            await ws.send_json({"type": "summary", "session_id": sid, "summary": summary})
            await ws.close()
