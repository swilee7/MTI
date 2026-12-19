"""Interface Streamlit : configuration, analyse en direct (WebRTC) ou sur vidéo, bilan.

Lancement : ``streamlit run app.py``

Confidentialité (ENF-07) : l'application tourne en local ; la connexion
WebRTC est configurée sans serveur STUN/TURN, les images restent sur la machine.
"""
from __future__ import annotations

import tempfile
import threading
import time
from pathlib import Path

import av
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from coach.acquisition.sources import VideoFileSource, resize_max_width
from coach.acquisition.writer import AnnotatedVideoWriter
from coach.config import ExerciseConfig, list_exercises, load_exercise
from coach.ml.classifier import load_for_exercise
from coach.pipeline import CoachPipeline
from coach.pose.estimator import PoseEstimator
from coach.report import DISCLAIMER, summary_markdown
from coach.session import SessionManager, fmt_score
from coach.ui.overlay import ANGLE_LABELS

LOCAL_ONLY_RTC = {"iceServers": []}


# --------------------------------------------------------------------------- utilitaires
@st.cache_data
def _exercises() -> dict[str, str]:
    return {load_exercise(n).display_name: n for n in list_exercises()}


def _sidebar() -> dict:
    st.sidebar.header("Configurer la séance")
    names = _exercises()
    display = st.sidebar.selectbox("Exercice", list(names))
    ex = load_exercise(names[display])
    sets = st.sidebar.number_input("Séries", 1, 10, 3)
    reps = st.sidebar.number_input("Répétitions par série", 1, 50, 12)
    mode = st.sidebar.radio("Source", ["Caméra en direct", "Vidéo importée"])
    st.sidebar.divider()
    lite = st.sidebar.checkbox("Modèle MediaPipe « lite » (plus rapide)", value=False)
    clf = load_for_exercise(ex.name)
    use_ml = st.sidebar.checkbox(
        "Classifieur ML" + ("" if clf else " (aucun modèle entraîné)"), value=clf is not None, disabled=clf is None
    )
    if ex.camera_view:
        st.sidebar.info(f"Caméra conseillée : {ex.camera_view}")
    return {"exercise": ex, "sets": int(sets), "reps": int(reps), "mode": mode, "lite": lite, "classifier": clf if use_ml else None}


def _angle_chart(session: SessionManager, ex: ExerciseConfig) -> go.Figure | None:
    df = session.frames_dataframe()
    metric = ex.primary_metric
    if df.empty or metric not in df.columns:
        return None
    fig = go.Figure(go.Scatter(x=df["t"], y=df[metric], mode="lines", name=ANGLE_LABELS.get(metric, metric), line=dict(width=1.6)))
    for r in session.reps:
        fig.add_vrect(x0=r.t_start, x1=r.t_end, fillcolor="green" if r.is_good else "red", opacity=0.12, line_width=0)
    for p in session.partials:
        fig.add_vrect(x0=p.t_start, x1=p.t_end, fillcolor="orange", opacity=0.15, line_width=0)
    sm = ex.state_machine
    for y, label in ((sm.up, "haut"), (sm.down, "bas")):
        fig.add_hline(y=y, line_dash="dot", line_color="grey", annotation_text=label)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="temps (s)", yaxis_title="angle (°)",
                      title="Angle principal (vert : correcte, rouge : incorrecte, orange : incomplète)")
    return fig


def show_report(session: SessionManager, ex: ExerciseConfig, use_target: bool, video_path: Path | None = None) -> None:
    s = session.summary(use_target)
    st.subheader("Bilan de séance")
    c = st.columns(4)
    c[0].metric("Répétitions", s["total_reps"])
    c[1].metric("Correctes", s["good_reps"])
    c[2].metric("Bonne exécution", f"{s['good_rate'] * 100:.0f} %")
    c[3].metric("Score global", fmt_score(s))
    if s["partial_reps"]:
        st.caption(f"{s['partial_reps']} tentative(s) incomplète(s), non comptée(s).")

    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Erreurs fréquentes**")
        if s["frequent_errors"]:
            st.dataframe(pd.DataFrame(s["frequent_errors"], columns=["Erreur", "Nombre"]), hide_index=True, width="stretch")
        else:
            st.success("Aucune erreur détectée.")
        if s["warnings"]:
            st.markdown("**Points d'attention**")
            st.dataframe(pd.DataFrame(s["warnings"], columns=["Point", "Nombre"]), hide_index=True, width="stretch")
    with right:
        fig = _angle_chart(session, ex)
        if fig:
            st.plotly_chart(fig, width="stretch")

    reps_df = session.reps_dataframe()
    if not reps_df.empty:
        with st.expander("Détail des répétitions"):
            st.dataframe(reps_df, hide_index=True, width="stretch")

    st.markdown("**Exporter les résultats**")
    d = st.columns(4)
    d[0].download_button("Historique (CSV)", reps_df.to_csv(index=False).encode("utf-8"), f"{ex.name}_repetitions.csv", "text/csv")
    d[1].download_button("Angles (CSV)", session.frames_dataframe().to_csv(index=False).encode("utf-8"), f"{ex.name}_angles.csv", "text/csv")
    d[2].download_button("Rapport (Markdown)", summary_markdown(s, ex.display_name).encode("utf-8"), f"{ex.name}_bilan.md", "text/markdown")
    if video_path and video_path.exists():
        d[3].download_button("Vidéo annotée (MP4)", video_path.read_bytes(), f"{ex.name}_annotee.mp4", "video/mp4")


# --------------------------------------------------------------------------- mode direct
class LiveProcessor:
    """Traite chaque image reçue par WebRTC dans le fil de streamlit-webrtc."""

    def __init__(self, ex: ExerciseConfig, session: SessionManager, classifier, lite: bool):
        self.lock = threading.Lock()
        self.estimator = PoseEstimator(model_complexity=0 if lite else 1)
        self.pipeline = CoachPipeline(ex, session, self.estimator, classifier, require_framing=True)
        self.t0 = time.monotonic()

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = resize_max_width(frame.to_ndarray(format="bgr24"), 640)
        img = np.ascontiguousarray(img[:, ::-1])  # effet miroir
        with self.lock:
            res = self.pipeline.process(img, time.monotonic() - self.t0)
        return av.VideoFrame.from_ndarray(res.image, format="bgr24")

    def on_ended(self):
        self.estimator.close()


def live_mode(cfg: dict) -> None:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer

    ex: ExerciseConfig = cfg["exercise"]
    key = f"live-{ex.name}-{cfg['sets']}-{cfg['reps']}"
    if st.session_state.get("live_key") != key:
        st.session_state["live_key"] = key
        st.session_state["live_session"] = SessionManager(ex.name, cfg["sets"], cfg["reps"])
    session: SessionManager = st.session_state["live_session"]

    st.markdown(
        "1. Autorisez l'accès à la caméra puis cliquez sur **START**.\n"
        "2. Placez-vous pour que **tout le corps** soit visible : l'analyse démarre quand le cadrage est correct.\n"
        "3. Cliquez sur **STOP** pour terminer la séance et afficher le bilan."
    )
    ctx = webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=LOCAL_ONLY_RTC,
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
        video_processor_factory=lambda: LiveProcessor(ex, session, cfg["classifier"], cfg["lite"]),
        async_processing=True,
    )
    status = st.empty()
    if ctx.state.playing:
        while ctx.state.playing:
            done = session.objective_reached
            status.info(
                f"Série {session.current_set}/{session.target_sets} · "
                f"{session.total_reps} répétitions ({session.good_reps} correctes)"
                + (" · Objectif atteint ! Cliquez sur STOP." if done else "")
            )
            time.sleep(0.5)
    elif session.total_reps or session.partials:
        show_report(session, ex, use_target=True)
        if st.button("Nouvelle séance"):
            st.session_state.pop("live_key", None)
            st.rerun()


# --------------------------------------------------------------------------- mode vidéo
def video_mode(cfg: dict) -> None:
    ex: ExerciseConfig = cfg["exercise"]
    up = st.file_uploader("Importer une vidéo", type=["mp4", "avi", "mov", "mkv"])
    if up is None:
        return
    tmp_dir = Path(tempfile.gettempdir()) / "coach_sportif"
    tmp_dir.mkdir(exist_ok=True)
    src_path = tmp_dir / f"input_{abs(hash((up.name, up.size)))}{Path(up.name).suffix.lower()}"
    if not src_path.exists():
        src_path.write_bytes(up.getbuffer())

    run_key = (up.name, up.size, ex.name, cfg["sets"], cfg["reps"], cfg["lite"], cfg["classifier"] is not None)
    if st.button("Analyser la vidéo", type="primary"):
        out_path = tmp_dir / f"annotated_{abs(hash(run_key))}.mp4"
        source = VideoFileSource(src_path)
        session = SessionManager(ex.name, cfg["sets"], cfg["reps"])
        writer = AnnotatedVideoWriter(out_path, source.fps)
        progress = st.progress(0.0, text="Analyse en cours…")
        preview = st.empty()
        with PoseEstimator(model_complexity=0 if cfg["lite"] else 1) as est:
            pipe = CoachPipeline(ex, session, est, cfg["classifier"])
            n_total = max(1, source.frame_count)
            for i, (frame, t) in enumerate(source):
                res = pipe.process(frame, t)
                writer.write(res.image)
                if i % 10 == 0:
                    preview.image(res.image, channels="BGR", width="stretch")
                    progress.progress(min(1.0, i / n_total), text=f"Analyse en cours… image {i}/{n_total}")
        source.release()
        writer.close()
        progress.empty()
        preview.empty()
        st.session_state["video_result"] = (run_key, session, out_path)

    result = st.session_state.get("video_result")
    if result and result[0] == run_key:
        _, session, out_path = result
        if out_path.exists():
            st.video(str(out_path))
        show_report(session, ex, use_target=False, video_path=out_path)


# --------------------------------------------------------------------------- page
def main() -> None:
    st.set_page_config(page_title="Coach sportif virtuel", page_icon="🏋️", layout="wide")
    st.title("Coach sportif virtuel")
    st.caption("Estimation de posture (MediaPipe) · comptage des répétitions · correction en temps réel")
    st.warning(DISCLAIMER, icon="⚠️")
    cfg = _sidebar()
    if cfg["mode"] == "Caméra en direct":
        live_mode(cfg)
    else:
        video_mode(cfg)
