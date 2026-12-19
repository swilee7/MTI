"""Tâches par lots (image ``mti-trainer``).

    docker compose run --rm trainer <tâche> [options]

Tâches :
    dataset    extraction du jeu de données annoté     (coach.ml.dataset)
    train      entraînement / comparaison des modèles  (coach.ml.train)
    analyze    analyse d'une vidéo sans interface       (coach.cli --mode video --no-display)
    counting   recette du comptage                     (coach.evaluation.counting)
    benchmark  recette FPS / latence                   (coach.evaluation.benchmark)
    test       tests unitaires                         (pytest)
"""
from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    task, args = argv[0], argv[1:]
    if task == "dataset":
        from coach.ml.dataset import main as run
    elif task == "train":
        from coach.ml.train import main as run
    elif task == "counting":
        from coach.evaluation.counting import main as run
    elif task == "benchmark":
        from coach.evaluation.benchmark import main as run
    elif task == "analyze":
        from coach.cli import main as cli_main

        return cli_main(["--mode", "video", "--no-display", *args])
    elif task == "test":
        import pytest

        return pytest.main(args)
    else:
        print(f"Tâche inconnue : {task}\n{__doc__}", file=sys.stderr)
        return 2
    return run(args) or 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
