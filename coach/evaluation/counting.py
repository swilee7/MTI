"""Recette du comptage (O2 / ENF-03) : comparaison avec un comptage manuel.

Manifeste CSV : ``video,exercise,expected_reps`` (10 séries test par exercice).
Précision = 1 − Σ|compté − attendu| / Σ attendu ; objectif ≥ 95 %.

Usage :
    python -m coach.evaluation.counting --manifest data/counting_test.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from coach.acquisition.sources import VideoFileSource
from coach.config import load_exercise
from coach.pipeline import CoachPipeline
from coach.pose.estimator import PoseEstimator
from coach.session import SessionManager


def count_video(path: Path, exercise_name: str, lite: bool = False) -> tuple[int, int]:
    ex = load_exercise(exercise_name)
    src = VideoFileSource(path)
    with PoseEstimator(model_complexity=0 if lite else 1) as est:
        pipe = CoachPipeline(ex, SessionManager(ex.name), est, draw=False)
        for frame, t in src:
            pipe.process(frame, t)
    src.release()
    return pipe.session.total_reps, len(pipe.session.partials)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--out", type=Path, help="CSV de résultats détaillés")
    args = ap.parse_args(argv)

    df = pd.read_csv(args.manifest)
    rows = []
    for _, r in df.iterrows():
        video = Path(r["video"])
        if not video.is_absolute():
            video = args.manifest.parent / video
        counted, partial = count_video(video, r["exercise"], args.lite)
        rows.append({"video": r["video"], "exercise": r["exercise"], "expected": int(r["expected_reps"]), "counted": counted, "partial": partial})
        print(f"{video.name:40s} attendu {int(r['expected_reps']):3d}   compté {counted:3d}")
    res = pd.DataFrame(rows)
    res["abs_error"] = (res["counted"] - res["expected"]).abs()
    print()
    ok = True
    for ex, g in res.groupby("exercise"):
        acc = 1 - g["abs_error"].sum() / max(1, g["expected"].sum())
        ok &= acc >= 0.95
        print(f"{ex:10s} précision du comptage = {acc * 100:.1f} %  ({'OK' if acc >= 0.95 else 'objectif ≥ 95 % non atteint'})  sur {len(g)} séries")
    if args.out:
        res.to_csv(args.out, index=False)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
