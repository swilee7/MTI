"""Comptage des répétitions par machine à états (EF-08, EF-09, section 9.3).

États : HAUT → DESCENTE → BAS → REMONTEE → HAUT (+1 répétition).
L'angle principal diminue pendant la phase de descente (genou au squat,
coude à la pompe, genou avant à la fente).

* Une répétition n'est comptée que si l'état BAS a été atteint.
* Un retour en HAUT sans passer par BAS produit un événement « partial »
  (demi-répétition, non comptée) si la descente a été significative.
* Une répétition plus courte que ``min_rep_duration`` est rejetée (bruit).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from coach.config import StateMachineConfig


class RepState(str, Enum):
    HAUT = "HAUT"
    DESCENTE = "DESCENTE"
    BAS = "BAS"
    REMONTEE = "REMONTEE"


@dataclass(frozen=True)
class RepEvent:
    kind: str  # "start", "rep", "partial", "rejected"
    t_start: float
    t_end: float
    min_angle: float

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


class RepStateMachine:
    def __init__(self, cfg: StateMachineConfig, max_gap: float = 2.0):
        self.cfg = cfg
        self.max_gap = max_gap  # s sans mesure valide avant abandon de la répétition
        self.reset()

    def reset(self) -> None:
        self.state = RepState.HAUT
        self.count = 0
        self._t_start = 0.0
        self._min_angle = math.inf
        self._last_valid_t: float | None = None

    def update(self, angle: float, t: float) -> RepEvent | None:
        """Met à jour l'état avec l'angle lissé à l'instant ``t`` (s)."""
        c = self.cfg
        if angle is None or math.isnan(angle):
            if (
                self.state != RepState.HAUT
                and self._last_valid_t is not None
                and t - self._last_valid_t > self.max_gap
            ):
                self.state = RepState.HAUT  # personne perdue : on abandonne la répétition
            return None
        self._last_valid_t = t

        if self.state == RepState.HAUT:
            if angle < c.up - c.hysteresis:
                self.state = RepState.DESCENTE
                self._t_start = t
                self._min_angle = angle
                return RepEvent("start", t, t, angle)
            return None

        self._min_angle = min(self._min_angle, angle)

        if self.state == RepState.DESCENTE:
            if angle < c.down:
                self.state = RepState.BAS
            elif angle > c.up:
                self.state = RepState.HAUT
                if c.up - self._min_angle >= c.min_partial_drop:
                    return RepEvent("partial", self._t_start, t, self._min_angle)
        elif self.state == RepState.BAS:
            if angle > c.rise:
                self.state = RepState.REMONTEE
        elif self.state == RepState.REMONTEE:
            if angle < c.down:
                self.state = RepState.BAS
            elif angle > c.up:
                self.state = RepState.HAUT
                ev_kind = "rep" if t - self._t_start >= c.min_rep_duration else "rejected"
                if ev_kind == "rep":
                    self.count += 1
                return RepEvent(ev_kind, self._t_start, t, self._min_angle)
        return None
