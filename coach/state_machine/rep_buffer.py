"""Mémoire des images d'une répétition en cours (unité d'analyse du ML)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RepBuffer:
    times: list[float] = field(default_factory=list)
    states: list[str] = field(default_factory=list)
    metrics: list[dict[str, float]] = field(default_factory=list)
    landmarks: list[np.ndarray] = field(default_factory=list)
    rule_hits: dict[str, int] = field(default_factory=dict)  # règles « frame » déclenchées

    def clear(self) -> None:
        self.times.clear()
        self.states.clear()
        self.metrics.clear()
        self.landmarks.clear()
        self.rule_hits.clear()

    def append(self, t: float, state: str, metrics: dict[str, float], lm: np.ndarray) -> None:
        self.times.append(t)
        self.states.append(state)
        self.metrics.append(metrics)
        self.landmarks.append(lm)

    def __len__(self) -> int:
        return len(self.times)

    def series(self, name: str, states: tuple[str, ...] | None = None) -> np.ndarray:
        """Valeurs d'une métrique sur la répétition, éventuellement filtrées par état."""
        vals = [
            m.get(name, np.nan)
            for m, s in zip(self.metrics, self.states)
            if states is None or s in states
        ]
        return np.asarray(vals, dtype=float)

    @property
    def duration(self) -> float:
        return self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
