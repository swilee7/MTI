"""Prétraitement : lissage des points et des angles (EF-05, section 9.2)."""
from __future__ import annotations

from collections import deque

import numpy as np


class LandmarkSmoother:
    """Moyenne mobile exponentielle sur les coordonnées (x, y, z)."""

    def __init__(self, alpha: float = 0.6):
        if not 0 < alpha <= 1:
            raise ValueError("alpha doit être dans ]0, 1]")
        self.alpha = alpha
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        self._state = None

    def __call__(self, lm: np.ndarray) -> np.ndarray:
        lm = np.asarray(lm, dtype=float)
        if self._state is None:
            self._state = lm.copy()
        else:
            self._state[:, :3] = self.alpha * lm[:, :3] + (1 - self.alpha) * self._state[:, :3]
            self._state[:, 3] = lm[:, 3]
        return self._state.copy()


class MetricSmoother:
    """Moyenne glissante sur une fenêtre de N images, métrique par métrique.

    Les valeurs ``nan`` sont ignorées ; si toute la fenêtre est ``nan`` la
    sortie est ``nan``.
    """

    def __init__(self, window: int = 5):
        if window < 1:
            raise ValueError("window doit être >= 1")
        self.window = window
        self._buffers: dict[str, deque] = {}

    def reset(self) -> None:
        self._buffers.clear()

    def __call__(self, metrics: dict[str, float]) -> dict[str, float]:
        out = {}
        for key, value in metrics.items():
            buf = self._buffers.setdefault(key, deque(maxlen=self.window))
            buf.append(value)
            vals = [v for v in buf if not np.isnan(v)]
            out[key] = float(np.mean(vals)) if vals else float("nan")
        return out
