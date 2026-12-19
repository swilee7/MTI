"""Chargement et utilisation d'un classifieur entraîné (EF-11, EF-12)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from coach.config import ROOT_DIR

MODELS_DIR = ROOT_DIR / "models"


@dataclass
class Prediction:
    prob_bad: float
    is_bad: bool
    error_type: str | None = None


class RepClassifier:
    """Enveloppe d'un modèle sauvegardé par ``coach.ml.train``.

    Le fichier ``.pkl`` contient : ``model`` (pipeline scikit-learn),
    ``feature_names``, ``threshold`` et, éventuellement, ``error_model``.
    """

    def __init__(self, bundle: dict):
        self.model = bundle["model"]
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.threshold: float = float(bundle.get("threshold", 0.5))
        self.error_model = bundle.get("error_model")
        self.info = bundle.get("info", {})

    @classmethod
    def load(cls, path: str | Path) -> "RepClassifier":
        return cls(joblib.load(path))

    def _frame(self, features: dict[str, float]) -> pd.DataFrame:
        row = [features.get(n, np.nan) for n in self.feature_names]
        return pd.DataFrame([row], columns=self.feature_names)

    def predict(self, features: dict[str, float]) -> Prediction:
        x = self._frame(features)
        prob_bad = float(self.model.predict_proba(x)[0, 1])
        error_type = None
        if self.error_model is not None and prob_bad >= self.threshold:
            error_type = str(self.error_model.predict(x)[0])
        return Prediction(prob_bad, prob_bad >= self.threshold, error_type)


def load_for_exercise(name: str, models_dir: Path = MODELS_DIR) -> RepClassifier | None:
    path = models_dir / f"{name}.pkl"
    return RepClassifier.load(path) if path.exists() else None
