"""Recette temps réel (O1, O4, ENF-01, ENF-02) : FPS et latence sur CPU.

Mesure le débit de traitement complet (posture + angles + règles + affichage)
en 640×480, et estime la latence d'alerte :
    temps de traitement d'une image
    + retard du lissage ((fenêtre − 1) / 2 images)
    + anti-rebond des règles (min_frames − 1 images).

Usage :
    python -m coach.evaluation.benchmark --video data/raw/squat.mp4
    python -m coach.evaluation.benchmark --camera 0 --frames 300
"""
from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np

from coach.acquisition.sources import CameraSource, VideoFileSource, resize_max_width
from coach.config import load_exercise
from coach.pipeline import CoachPipeline
from coach.pose.estimator import PoseEstimator
from coach.session import SessionManager


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--video", type=Path)
    g.add_argument("--camera", type=int)
    ap.add_argument("--exercise", default="squat")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--lite", action="store_true")
    ap.add_argument("--fps-source", type=float, default=30.0, help="cadence de la caméra pour convertir images → ms")
    args = ap.parse_args(argv)

    ex = load_exercise(args.exercise)
    src = VideoFileSource(args.video, max_width=640) if args.video else CameraSource(args.camera)
    est = PoseEstimator(model_complexity=0 if args.lite else 1)
    pipe = CoachPipeline(ex, SessionManager(ex.name), est, draw=True)
    times = []
    for i, (frame, t) in enumerate(src):
        if i >= args.frames:
            break
        frame = resize_max_width(frame, 640)
        t0 = time.perf_counter()
        pipe.process(frame, t)
        times.append(time.perf_counter() - t0)
    src.release()
    est.close()
    if len(times) < 10:
        print("Pas assez d'images pour mesurer.")
        return 1

    times = np.array(times[5:])  # on ignore le préchauffage
    fps = 1 / times.mean()
    frame_ms = 1000 / args.fps_source
    min_frames = max((r.min_frames for r in ex.rules if r.scope == "frame"), default=1)
    latency = 1000 * np.percentile(times, 95) + frame_ms * ((5 - 1) / 2 + (min_frames - 1))
    print(f"Machine : {platform.processor() or platform.machine()} | {platform.system()} | backend MediaPipe : {est.backend}")
    print(f"Images mesurées : {len(times)}   résolution max : 640 px")
    print(f"Traitement : {times.mean() * 1000:.1f} ms/image en moyenne (p95 {np.percentile(times, 95) * 1000:.1f} ms)")
    print(f"Débit : {fps:.1f} FPS  -> {'OK' if fps >= 20 else 'objectif ≥ 20 FPS non atteint'}")
    print(f"Latence d'alerte estimée : {latency:.0f} ms  -> {'OK' if latency <= 500 else 'objectif ≤ 500 ms non atteint'}")
    return 0 if fps >= 20 and latency <= 500 else 1


if __name__ == "__main__":
    sys.exit(main())
