"""Application de bureau (fenêtre OpenCV) : démonstration directe et sur vidéo (L5).

Exemples :
    python -m coach.cli --mode direct --exercise squat --sets 3 --reps 12
    python -m coach.cli --mode video --video data/raw/squat.mp4 --exercise squat

Touches (fenêtre) : q / Échap = terminer la séance, espace = démarrer sans
attendre le cadrage, p = pause (mode vidéo).
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

from coach.acquisition.sources import CameraSource, VideoFileSource
from coach.acquisition.writer import AnnotatedVideoWriter
from coach.config import ROOT_DIR, list_exercises, load_exercise
from coach.ml.classifier import load_for_exercise
from coach.pipeline import CoachPipeline
from coach.pose.estimator import PoseEstimator
from coach.report import DISCLAIMER, write_report
from coach.session import SessionManager, fmt_score

WINDOW = "Coach sportif virtuel"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Coach sportif virtuel par estimation de posture")
    p.add_argument("--mode", choices=["direct", "video"], required=True, help="caméra en direct ou vidéo importée")
    p.add_argument("--exercise", default="squat", help=f"exercice ({', '.join(list_exercises())}) ou chemin YAML")
    p.add_argument("--sets", type=int, default=3, help="nombre de séries")
    p.add_argument("--reps", type=int, default=12, help="répétitions par série")
    p.add_argument("--camera", type=int, default=0, help="index de la caméra")
    p.add_argument("--video", type=Path, help="fichier vidéo (MP4, AVI)")
    p.add_argument("--output", type=Path, default=ROOT_DIR / "outputs", help="dossier des résultats")
    p.add_argument("--lite", action="store_true", help="modèle MediaPipe « lite » (plus rapide)")
    p.add_argument("--no-ml", action="store_true", help="n'utiliser que les règles")
    p.add_argument("--no-display", action="store_true", help="sans fenêtre (traitement par lot d'une vidéo)")
    p.add_argument("--no-video-export", action="store_true", help="ne pas enregistrer la vidéo annotée")
    p.add_argument("--audio", action="store_true", help="alertes sonores / vocales")
    p.add_argument("--no-mirror", action="store_true", help="ne pas afficher la caméra en miroir")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "video" and not args.video:
        print("--video est obligatoire en mode vidéo", file=sys.stderr)
        return 2
    if args.no_display and args.mode == "direct":
        print("--no-display n'est possible qu'en mode vidéo", file=sys.stderr)
        return 2

    exercise = load_exercise(args.exercise)
    classifier = None if args.no_ml else load_for_exercise(exercise.name)
    print(f"Exercice : {exercise.display_name} | objectif {args.sets} x {args.reps}")
    print(f"Correction : règles{' + ML (' + classifier.info.get('model_name', 'modèle') + ')' if classifier else ' uniquement (aucun modèle entraîné)'}")
    print(f"Avertissement : {DISCLAIMER}\n")

    source = CameraSource(args.camera, mirror=not args.no_mirror) if args.mode == "direct" else VideoFileSource(args.video)
    session = SessionManager(exercise.name, args.sets, args.reps)
    audio = None
    if args.audio:
        from coach.ui.audio import AudioAlert

        audio = AudioAlert()

    out_dir = args.output / f"{datetime.now():%Y%m%d_%H%M%S}_{exercise.name}"
    writer = None if args.no_video_export else AnnotatedVideoWriter(out_dir / "annotated.mp4", source.fps)

    estimator = PoseEstimator(model_complexity=0 if args.lite else 1)
    pipeline = CoachPipeline(
        exercise, session, estimator, classifier,
        require_framing=(args.mode == "direct"),
        draw=not args.no_display or writer is not None,
    )
    paused = False
    try:
        n = 0
        for frame, t in source:
            res = pipeline.process(frame, t)
            if writer is not None and res.image is not None and pipeline.started:
                writer.write(res.image)
            if audio is not None:
                for msg in res.new_alerts:
                    audio.say(msg)
            n += 1
            if args.no_display:
                if n % 100 == 0 and getattr(source, "frame_count", 0):
                    print(f"\r{n}/{source.frame_count} images", end="", flush=True)
                continue
            cv2.imshow(WINDOW, res.image)
            key = cv2.waitKey(0 if paused else 1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                pipeline.start()
            if key == ord("p") and not source.live:
                paused = not paused
            if source.live and session.objective_reached:
                print("Objectif atteint !")
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        source.release()
        estimator.close()
        if writer is not None:
            writer.close()
        cv2.destroyAllWindows()

    summary = write_report(session, out_dir, exercise.display_name, exercise.primary_metric, use_target=source.live)
    print("\n=== Bilan ===")
    print(f"Répétitions : {summary['total_reps']} (correctes : {summary['good_reps']}, incomplètes : {summary['partial_reps']})")
    print(f"Taux de bonne exécution : {summary['good_rate'] * 100:.0f} %   Score : {fmt_score(summary)}")
    for label, count in summary["frequent_errors"]:
        print(f"  - {label} : {count}")
    if summary.get("mean_fps"):
        print(f"Performance : {summary['mean_fps']} images/s de traitement")
    print(f"Résultats enregistrés dans {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
