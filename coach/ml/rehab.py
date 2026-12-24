"""Import des jeux de données publics REHAB24-6 et REHAB26-ViewAngles (Zenodo).

Chaque répétition annotée passe par le même pipeline que l'application : les
caractéristiques apprises sont donc exactement celles calculées en séance.

* REHAB24-6 (10 personnes, vidéos) : https://doi.org/10.5281/zenodo.13305825
* REHAB26-ViewAngles (5 personnes, points MediaPipe) : https://doi.org/10.5281/zenodo.23018127

Licence : recherche académique ou à but non lucratif, avec citation des articles
(voir README). Les fichiers bruts ne doivent pas être versionnés.

Usage :
    python -m coach.ml.rehab pose  --rehab24 DOSSIER --cache DOSSIER --workers 4
    python -m coach.ml.rehab build --rehab24 DOSSIER --rehab26 DOSSIER --cache DOSSIER --out data/processed
"""
from __future__ import annotations

import argparse
import io
import sys
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from coach.config import ROOT_DIR, load_exercise
from coach.pipeline import CoachPipeline

FPS = 30.0
PAD = 20  # images gardées avant et après chaque répétition annotée
# Pompes de REHAB24-6 (mains sur une table) et « bras V-W » non repris.
EXERCISES = {1: "arm_abduction", 4: "leg_abduction", 5: "lunge", 6: "squat", 7: "shoulder_extension"}
FRONT = {"arm_abduction", "leg_abduction"}
MAX_OFF_AXIS = 25  # ° d'écart toléré avec la vue conseillée
ERROR_TYPES = {
    "ERR_ARM_FORWARD": "bras en avant", "ERR_ELEVATED_SHOULDER": "épaule haussée", "ERR_HEAD_TO_SIDE": "tête penchée",
    "ERR_LOW_ABDUCTION": "amplitude insuffisante", "ERR_BENT_ARM": "bras plié", "ERR_KNEES_INSIDE": "genoux rentrés",
    "ERR_TORSO_TO_SIDE": "buste incliné sur le côté", "ERR_SHALLOW_SQUAT": "amplitude insuffisante",
    "ERR_KNEES_FORWARD": "genoux trop en avant", "ERR_LIFTED_HEELS": "talons décollés", "ERR_TORSO_FORWARD": "buste penché",
    "ERR_TORSO_ROTATION": "buste tourné", "ERR_ARM_TO_SIDE": "bras écarté sur le côté",
}


def run_rep(landmarks: np.ndarray, exercise_name: str, aspect: float) -> tuple[str, dict]:
    """Rejoue une répétition annotée. Renvoie (issue, caractéristiques et verdict des règles)."""
    ex = load_exercise(exercise_name)
    found: list[dict] = []

    def on_rep(buf, event, verdict):
        found.append({"t_start": round(event.t_start, 3), "t_end": round(event.t_end, 3),
                      "rule_errors": "; ".join(verdict.errors), "rule_bad": not verdict.is_good, **verdict.features})

    pipe = CoachPipeline(ex, draw=False, on_rep=on_rep)
    for i, lm in enumerate(landmarks):
        pipe.process_landmarks(None if np.isnan(lm).any() else lm, i / FPS, aspect)
    if len(found) == 1:
        return "counted", found[0]
    if found:
        return "double", max(found, key=lambda r: r["t_end"] - r["t_start"])
    return ("partial" if pipe.session.partials else "missed"), {}


# --------------------------------------------------------------------------- REHAB26 : points fournis
def _rehab26_job(args) -> list[dict]:
    archive, video_id, ex_id, cam, rows = args
    with zipfile.ZipFile(archive) as z:
        raw = z.read(f"mediapipe/ex{ex_id}/{video_id}_cam{cam}_2d.npy")
    pts = np.load(io.BytesIO(raw), allow_pickle=False).astype(float)
    pts[:, :, :2] /= 1000.0  # pixels : repère déjà isotrope, d'où aspect = 1
    out = []
    for r in rows:
        view = {1: 0, 2: 45, 3: 90}[cam] - r["person_orientation"]  # 0 = face, ±90 = profil
        angle, name = abs(view), EXERCISES[ex_id]
        if name == "shoulder_extension" and view < 0:
            continue  # bras droit caché derrière le corps
        if (angle if name in FRONT else 90 - angle) > MAX_OFF_AXIS:
            continue
        a, b = max(0, r["first_frame"] - PAD), r["last_frame"] + PAD
        outcome, feats = run_rep(pts[a:b], name, 1.0)
        good = r["correctness_score"] == 1
        out.append({"video": f"rehab26/{video_id}_cam{cam}", "person_id": r["pid"], "exercise": name,
                    "rep": f"{video_id}-{r['first_frame']}", "outcome": outcome, **feats, "label": "good" if good else "bad",
                    "error_type": "" if good else ERROR_TYPES.get(r["error_description"], "")})
    return out


def rehab26_jobs(root: Path) -> list[tuple]:
    seg = pd.read_csv(root / "Segmentation.csv", sep=";").fillna("")
    pids = {p: f"R26-{i:02d}" for i, p in enumerate(sorted(seg["person"].unique()), 1)}  # prénoms non conservés
    seg["pid"] = seg["person"].map(pids)
    return [(root / "jointSequences-mediapipe.zip", vid, int(g["exercise_id"].iloc[0]), cam, g.to_dict("records"))
            for vid, g in seg.groupby("video_id") for cam in (1, 2, 3)]


# --------------------------------------------------------------------------- REHAB24 : vidéos
def _usable(name: str, orientation: str, cam: int) -> bool:
    """Vue conseillée ? La caméra 18 est perpendiculaire à la caméra 17."""
    if orientation == "half-profile":
        return False
    front = (orientation == "front") == (cam == 17)
    return front == (name in FRONT)


def rehab24_segments(root: Path) -> pd.DataFrame:
    seg = pd.read_csv(root / "Segmentation.csv", sep=";")
    seg = seg[seg["exercise_id"].isin(EXERCISES)].copy()
    seg["exercise"] = seg["exercise_id"].map(EXERCISES)
    both = pd.concat([seg.assign(cam=17), seg.assign(cam=18)], ignore_index=True)
    ok = [_usable(e, o, c) for e, o, c in zip(both["exercise"], both["cam17_orientation"], both["cam"])]
    both = both[ok]
    extra = np.where(both["cam"] == 17, both["extra_person_in_cam17"], both["extra_person_in_cam18"])
    return both[extra < 2]  # autre personne bien visible : MediaPipe pourrait suivre la mauvaise


def _find_video(names: list[str], video_id: str, cam: int) -> str | None:
    hits = [n for n in names if video_id in n and f"{cam}" in Path(n).stem.replace(video_id, "") and n.lower().endswith(".mp4")]
    return hits[0] if len(hits) == 1 else None


def _pose_job(args) -> tuple[str, int]:
    archive, member, spans, dest = args
    import cv2

    from coach.acquisition.sources import resize_max_width
    from coach.pose.estimator import PoseEstimator

    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "video.mp4"
        with zipfile.ZipFile(archive) as z, z.open(member) as src, open(path, "wb") as f:
            while chunk := src.read(1 << 20):
                f.write(chunk)
        cap = cv2.VideoCapture(str(path))
        out, frames, aspect, i, k = [], [], 1.0, 0, 0
        est = PoseEstimator(model_complexity=1)
        while k < len(spans) and cap.grab():
            a, b = spans[k]
            if i >= a:
                ok, img = cap.retrieve()
                if ok:
                    aspect = img.shape[1] / img.shape[0]
                    lm = est.detect(resize_max_width(img, 640), i / FPS)
                    out.append(np.full((33, 4), np.nan) if lm is None else lm)
                    frames.append(i)
            i += 1
            if i >= b:
                k += 1
        cap.release()
        est.close()
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_dest, landmarks=np.array(out, dtype=np.float32), frames=np.array(frames), aspect=aspect)
    tmp_dest.replace(dest)
    return member, len(out)


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[list[int]] = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def pose(rehab24: Path, cache: Path, workers: int) -> None:
    """Passe les vidéos REHAB24-6 utiles dans MediaPipe. Reprend là où il s'était arrêté."""
    archive = rehab24 / "videos.zip"
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
    jobs = []
    for (vid, cam), g in rehab24_segments(rehab24).groupby(["video_id", "cam"]):
        dest = cache / f"{vid}_c{cam}.npz"
        member = _find_video(names, vid, cam)
        if member is None:
            print(f"vidéo introuvable ou ambiguë : {vid} caméra {cam}")
        elif not dest.exists():
            jobs.append((archive, member, _merge([(max(0, a - PAD), b + PAD) for a, b in zip(g["first_frame"], g["last_frame"])]), dest))
    jobs.sort(key=lambda j: -sum(b - a for a, b in j[2]))
    print(f"{len(jobs)} vidéos, {sum(b - a for j in jobs for a, b in j[2])} images", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for n, fut in enumerate(as_completed([pool.submit(_pose_job, j) for j in jobs]), 1):
            print(f"[{n}/{len(jobs)}] {fut.result()}", flush=True)


def _rehab24_job(args) -> list[dict]:
    path, rows = args
    with np.load(path, allow_pickle=False) as z:
        lms, frames, aspect = z["landmarks"].astype(float), z["frames"], float(z["aspect"])
    out = []
    for r in rows:
        keep = (frames >= r["first_frame"] - PAD) & (frames < r["last_frame"] + PAD)
        outcome, feats = run_rep(lms[keep], r["exercise"], aspect)
        out.append({"video": f"rehab24/{r['video_id']}_c{r['cam']}", "person_id": f"R24-{r['person_id']:02d}", "exercise": r["exercise"],
                    "rep": f"{r['video_id']}-{r['first_frame']}", "outcome": outcome, **feats,
                    "label": "good" if r["correctness"] == 1 else "bad", "error_type": ""})
    return out


# --------------------------------------------------------------------------- assemblage
def build(rehab24: Path | None, rehab26: Path | None, cache: Path, out_dir: Path, workers: int) -> pd.DataFrame:
    rows: list[dict] = []
    with ProcessPoolExecutor(workers) as pool:
        if rehab26:
            for part in pool.map(_rehab26_job, rehab26_jobs(rehab26)):
                rows += part
        if rehab24:
            jobs = [(cache / f"{v}_c{c}.npz", g.to_dict("records")) for (v, c), g in rehab24_segments(rehab24).groupby(["video_id", "cam"])]
            for part in pool.map(_rehab24_job, [j for j in jobs if j[0].exists()]):
                rows += part
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, g in df.groupby("exercise"):
        usable = g[g["outcome"].isin(["counted", "double"])].dropna(axis=1, how="all")
        usable.to_csv(out_dir / f"{name}_reps.csv", index=False)
        print(f"{name:20s} {len(g):5d} vues, {dict(Counter(g['outcome']))} ; {g['person_id'].nunique()} personnes, {len(usable)} lignes")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["pose", "build"])
    ap.add_argument("--rehab24", type=Path)
    ap.add_argument("--rehab26", type=Path)
    ap.add_argument("--cache", type=Path, default=ROOT_DIR / "data" / "raw" / "rehab24_pose")
    ap.add_argument("--out", type=Path, default=ROOT_DIR / "data" / "processed")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)
    if args.task == "pose":
        if not args.rehab24:
            ap.error("--rehab24 est requis")
        pose(args.rehab24, args.cache, args.workers)
    else:
        if not (args.rehab24 or args.rehab26):
            ap.error("--rehab24 ou --rehab26 est requis")
        build(args.rehab24, args.rehab26, args.cache, args.out, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
