"""Interface web (image ``mti-web``) : configuration, direct, vidéo, bilans.

Aucun calcul de posture ici : tout passe par l'API (``mti-api``).
* ``API_URL``        : adresse de l'API vue depuis ce conteneur (réseau Docker).
* ``PUBLIC_API_URL`` : adresse de l'API vue depuis le navigateur (flux caméra).

Lancement : ``streamlit run services/web/app.py``
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
PUBLIC_API_URL = os.environ.get("PUBLIC_API_URL", "http://localhost:8000").rstrip("/")
LIVE_HTML = (Path(__file__).parent / "live_component.html").read_text(encoding="utf-8")
DISCLAIMER = (
    "Cette application donne des conseils d'exécution et ne constitue pas un avis médical. "
    "En cas de douleur, arrêtez l'exercice et consultez un professionnel de santé."
)
ANGLE_LABELS = {"knee": "Genou", "elbow": "Coude", "front_knee": "Genou avant"}


# --------------------------------------------------------------------------- accès API
def api_get(path: str, **params):
    r = requests.get(f"{API_URL}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r


@st.cache_data(ttl=30)
def fetch_exercises() -> list[dict]:
    return api_get("/exercises").json()


@st.cache_data(show_spinner=False)
def fetch_file(sid: str, name: str) -> bytes:
    return api_get(f"/sessions/{sid}/files/{name}").content


def ws_url(cfg: dict) -> str:
    base = PUBLIC_API_URL.replace("https://", "wss://").replace("http://", "ws://")
    q = f"exercise={cfg['ex']['name']}&sets={cfg['sets']}&reps={cfg['reps']}&lite={str(cfg['lite']).lower()}&use_ml={str(cfg['use_ml']).lower()}"
    return f"{base}/live?{q}"


# --------------------------------------------------------------------------- bilan
def angle_chart(frames: pd.DataFrame, reps: pd.DataFrame, ex: dict) -> go.Figure | None:
    metric = ex["primary_metric"]
    if frames.empty or metric not in frames.columns:
        return None
    fig = go.Figure(go.Scatter(x=frames["t"], y=frames[metric], mode="lines", name=ANGLE_LABELS.get(metric, metric), line=dict(width=1.6)))
    colors = {"correcte": "green", "incorrecte": "red"}
    for _, r in reps.iterrows():
        fig.add_vrect(x0=r["t_start"], x1=r["t_end"], fillcolor=colors.get(r["status"], "orange"), opacity=0.13, line_width=0)
    th = ex["thresholds"]
    for y, label in ((th["up"], "haut"), (th["down"], "bas")):
        fig.add_hline(y=y, line_dash="dot", line_color="grey", annotation_text=label)
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="temps (s)", yaxis_title="angle (°)",
                      title="Angle principal (vert : correcte, rouge : incorrecte, orange : incomplète)")
    return fig


def show_report(meta: dict, ex: dict) -> None:
    s = meta.get("summary")
    if not s:
        st.info("Pas encore de bilan pour cette séance.")
        return
    sid = meta["id"]
    st.subheader(f"Bilan de séance – {ex['display_name']}")
    c = st.columns(4)
    c[0].metric("Répétitions", s["total_reps"])
    c[1].metric("Correctes", s["good_reps"])
    c[2].metric("Bonne exécution", f"{s['good_rate'] * 100:.0f} %")
    c[3].metric("Score global", f"{s['score']}/100")
    if s["partial_reps"]:
        st.caption(f"{s['partial_reps']} tentative(s) incomplète(s), non comptée(s).")

    reps_bytes = fetch_file(sid, "reps.csv") if "reps.csv" in meta["files"] else b""
    frames_bytes = fetch_file(sid, "frames.csv") if "frames.csv" in meta["files"] else b""
    reps = pd.read_csv(io.BytesIO(reps_bytes)) if reps_bytes.strip() else pd.DataFrame()
    frames = pd.read_csv(io.BytesIO(frames_bytes)) if frames_bytes.strip() else pd.DataFrame()

    left, right = st.columns([1, 2])
    with left:
        st.markdown("**Erreurs fréquentes**")
        if s["frequent_errors"]:
            st.dataframe(pd.DataFrame(s["frequent_errors"], columns=["Erreur", "Nombre"]), hide_index=True, width="stretch")
        else:
            st.success("Aucune erreur détectée.")
        if s.get("warnings"):
            st.markdown("**Points d'attention**")
            st.dataframe(pd.DataFrame(s["warnings"], columns=["Point", "Nombre"]), hide_index=True, width="stretch")
    with right:
        fig = angle_chart(frames, reps, ex) if not reps.empty or not frames.empty else None
        if fig:
            st.plotly_chart(fig, width="stretch")
    if not reps.empty:
        with st.expander("Détail des répétitions"):
            st.dataframe(reps, hide_index=True, width="stretch")

    st.markdown("**Exporter les résultats**")
    d = st.columns(4)
    d[0].download_button("Historique (CSV)", reps_bytes, f"{ex['name']}_repetitions.csv", "text/csv", key=f"r{sid}")
    d[1].download_button("Angles (CSV)", frames_bytes, f"{ex['name']}_angles.csv", "text/csv", key=f"f{sid}")
    if "report.md" in meta["files"]:
        d[2].download_button("Rapport (Markdown)", fetch_file(sid, "report.md"), f"{ex['name']}_bilan.md", "text/markdown", key=f"m{sid}")
    if "annotated.mp4" in meta["files"]:
        d[3].download_button("Vidéo annotée (MP4)", fetch_file(sid, "annotated.mp4"), f"{ex['name']}_annotee.mp4", "video/mp4", key=f"v{sid}")


# --------------------------------------------------------------------------- pages
def sidebar(exercises: list[dict]) -> dict:
    st.sidebar.header("Configurer la séance")
    by_name = {e["display_name"]: e for e in exercises}
    ex = by_name[st.sidebar.selectbox("Exercice", list(by_name))]
    sets = int(st.sidebar.number_input("Séries", 1, 10, 3))
    reps = int(st.sidebar.number_input("Répétitions par série", 1, 50, 12))
    mode = st.sidebar.radio("Source", ["Caméra en direct", "Vidéo importée"])
    st.sidebar.divider()
    lite = st.sidebar.checkbox("Modèle MediaPipe « lite » (plus rapide)")
    use_ml = st.sidebar.checkbox("Classifieur ML" + ("" if ex["has_model"] else " (aucun modèle entraîné)"),
                                 value=ex["has_model"], disabled=not ex["has_model"])
    if ex["camera_view"]:
        st.sidebar.info(f"Caméra conseillée : {ex['camera_view']}")
    return {"ex": ex, "sets": sets, "reps": reps, "mode": mode, "lite": lite, "use_ml": use_ml}


def live_page(cfg: dict) -> None:
    st.markdown(
        "1. Cliquez sur **Démarrer la caméra** et autorisez l'accès.\n"
        "2. Placez-vous pour que **tout le corps** soit visible : l'analyse démarre quand le cadrage est correct.\n"
        "3. Cliquez sur **Terminer la séance** pour obtenir le bilan."
    )
    components.html(LIVE_HTML.replace("__WS_URL__", ws_url(cfg)), height=700)
    if st.button("Afficher le bilan détaillé de la dernière séance"):
        sessions = api_get("/sessions", kind="live", limit=1).json()
        st.session_state["live_report"] = sessions[0]["id"] if sessions else None
    sid = st.session_state.get("live_report")
    if sid:
        meta = api_get(f"/sessions/{sid}").json()
        ex = next((e for e in fetch_exercises() if e["name"] == meta["exercise"]), cfg["ex"])
        show_report(meta, ex)
    elif "live_report" in st.session_state:
        st.info("Aucune séance en direct enregistrée pour l'instant.")


def video_page(cfg: dict) -> None:
    up = st.file_uploader("Importer une vidéo", type=["mp4", "avi", "mov", "mkv"])
    if up is not None and st.button("Analyser la vidéo", type="primary"):
        r = requests.post(
            f"{API_URL}/videos",
            files={"file": (up.name, up.getvalue())},
            data={"exercise": cfg["ex"]["name"], "sets": cfg["sets"], "reps": cfg["reps"],
                  "lite": cfg["lite"], "use_ml": cfg["use_ml"]},
            timeout=600,
        )
        if r.status_code != 202:
            st.error(r.json().get("detail", r.text))
            return
        sid = r.json()["session_id"]
        bar = st.progress(0.0, text="Analyse en cours…")
        while True:
            meta = api_get(f"/sessions/{sid}").json()
            if meta["status"] != "running":
                break
            bar.progress(meta.get("progress", 0.0), text=f"Analyse en cours… {meta.get('progress', 0) * 100:.0f} %")
            time.sleep(0.5)
        bar.empty()
        if meta["status"] == "error":
            st.error(f"Échec de l'analyse : {meta.get('error')}")
            return
        st.session_state["video_report"] = sid

    sid = st.session_state.get("video_report")
    if sid:
        meta = api_get(f"/sessions/{sid}").json()
        if "annotated.mp4" in meta["files"]:
            st.video(fetch_file(sid, "annotated.mp4"))
        ex = next((e for e in fetch_exercises() if e["name"] == meta["exercise"]), cfg["ex"])
        show_report(meta, ex)


def main() -> None:
    st.set_page_config(page_title="Coach sportif virtuel", page_icon="🏋️", layout="wide")
    st.title("Coach sportif virtuel")
    st.caption("Estimation de posture (MediaPipe) · comptage des répétitions · correction en temps réel")
    st.warning(DISCLAIMER, icon="⚠️")
    try:
        exercises = fetch_exercises()
    except requests.RequestException:
        st.error(f"Le service d'analyse est injoignable ({API_URL}). Vérifiez que le conteneur « api » est démarré.")
        st.stop()
    cfg = sidebar(exercises)
    if cfg["mode"] == "Caméra en direct":
        live_page(cfg)
    else:
        video_page(cfg)


main()
