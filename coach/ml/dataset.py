"""Construction du jeu de données annoté à partir de vidéos (section 9.6, livrable L2).

Le manifeste est un CSV avec les colonnes :
    video,person_id,exercise,label,error_type
* ``label`` : ``good`` ou ``bad`` (toutes les répétitions de la vidéo) ;
* ``error_type`` : type d'erreur simulée (vide pour ``good``) ;
* ``video`` : chemin relatif au manifeste ou absolu.

Sorties (seuls les points du squelette sont conservés, aucune image) :
    <out>/<exercise>_reps.csv       une ligne par répétition (caractéristiques + étiquette)
    <out>/<exercise>_keypoints.csv  points du squelette de chaque image des répétitions

Usage :
    python -m coach.ml.dataset --manifest data/manifest.csv --out data/processed
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from coach.acquisition.sources import VideoFileSource
from coach.config import ROOT_DIR, load_exercise
from coach.pipeline import CoachPipeline
from coach.pose.estimator import PoseEstimator
from coach.session import SessionManager

REQUIRED_COLUMNS = ("video", "person_id", "exercise", "label")


def process_video(path: Path, exercise_name: str, estimator: PoseEstimator) -> tuple[list[dict], list[dict], int]:
    exercise = load_exercise(exercise_name)
    reps, keypoints = [], []

    def on_rep(buf, event, verdict):
        idx = len(reps) + 1
        reps.append({
            "rep_index": idx,
            "t_start": round(event.t_start, 3),
            "t_end": round(event.t_end, 3),
            "rule_errors": "; ".join(verdict.errors),
            **verdict.features,
        })
        for t, state, lm in zip(buf.times, buf.states, buf.landmarks):
            row = {"rep_index": idx, "t": round(t, 3), "state": state}
            for i, (x, y, z, v) in enumerate(lm):
                row.update({f"x{i}": round(x, 5), f"y{i}": round(y, 5), f"z{i}": round(z, 5), f"v{i}": round(v, 3)})
            keypoints.append(row)

    source = VideoFileSource(path)
    pipeline = CoachPipeline(exercise, SessionManager(exercise.name), estimator, draw=False, on_rep=on_rep)
    try:
        for frame, t in source:
            pipeline.process(frame, t)
    finally:
        source.release()
    return reps, keypoints, len(pipeline.session.partials)


def build_dataset(manifest: Path, out_dir: Path, lite: bool = False) -> dict[str, Path]:
    df = pd.read_csv(manifest)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans le manifeste : {missing}")
    if "error_type" not in df.columns:
        df["error_type"] = ""
    bad_labels = set(df["label"]) - {"good", "bad"}
    if bad_labels:
        raise ValueError(f"Étiquettes invalides : {bad_labels} (attendu good / bad)")

    out_dir.mkdir(parents=True, exist_ok=True)
    all_reps: dict[str, list] = {}
    all_kp: dict[str, list] = {}
    for _, row in df.iterrows():
        video = Path(row["video"])
        if not video.is_absolute():
            video = manifest.parent / video
        with PoseEstimator(model_complexity=0 if lite else 1) as est:
            reps, kps, n_partial = process_video(video, row["exercise"], est)
        meta = {
            "video": str(row["video"]),
            "person_id": str(row["person_id"]),
            "exercise": row["exercise"],
        }
        label_meta = {"label": row["label"], "error_type": "" if pd.isna(row["error_type"]) else row["error_type"]}
        all_reps.setdefault(row["exercise"], []).extend({**meta, **r, **label_meta} for r in reps)
        all_kp.setdefault(row["exercise"], []).extend({**meta, **k} for k in kps)
        print(f"{video.name} : {len(reps)} répétitions, {n_partial} incomplètes ({row['label']})")

    written = {}
    for ex, rows in all_reps.items():
        p = out_dir / f"{ex}_reps.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        pd.DataFrame(all_kp[ex]).to_csv(out_dir / f"{ex}_keypoints.csv", index=False)
        written[ex] = p
        print(f"→ {p} ({len(rows)} répétitions)")
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT_DIR / "data" / "processed")
    ap.add_argument("--lite", action="store_true")
    args = ap.parse_args(argv)
    build_dataset(args.manifest, args.out, args.lite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
