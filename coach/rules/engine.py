"""Détection des erreurs par règles biomécaniques (EF-10, section 9.4).

* Règles ``frame`` : évaluées à chaque image, avec anti-rebond de
  ``min_frames`` images consécutives, pour un retour immédiat (EF-14).
* Règles ``rep`` : évaluées une fois la répétition terminée, sur un agrégat
  (min, max, moyenne, médiane) de la métrique.
"""
from __future__ import annotations

import operator
from dataclasses import dataclass

import numpy as np

from coach.angles.metrics import view_of
from coach.config import Condition, RuleConfig
from coach.state_machine.rep_buffer import RepBuffer

_OPS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_AGG = {"min": np.nanmin, "max": np.nanmax, "mean": np.nanmean, "median": np.nanmedian}


def _check(cond: Condition, value: float) -> bool | None:
    """True = violée, False = respectée, None = indéterminée (valeur absente)."""
    if value is None or np.isnan(value):
        return None
    return bool(_OPS[cond.op](value, cond.value))


def _view_matches(rule: RuleConfig, frontal_ratio: float) -> bool:
    if rule.view == "any":
        return True
    return view_of(frontal_ratio) == rule.view


@dataclass
class Activation:
    rule: RuleConfig
    latency: float  # s entre la première image en défaut et l'alerte


class RuleEngine:
    def __init__(self, rules: tuple[RuleConfig, ...] | list[RuleConfig]):
        self.frame_rules = [r for r in rules if r.scope == "frame"]
        self.rep_rules = [r for r in rules if r.scope == "rep"]
        self._streak: dict[str, int] = {}
        self._first_t: dict[str, float] = {}
        self._active: set[str] = set()

    def reset(self) -> None:
        self._streak.clear()
        self._first_t.clear()
        self._active.clear()

    def evaluate_frame(self, metrics: dict[str, float], state: str, t: float) -> tuple[list[RuleConfig], list[Activation]]:
        """Renvoie (règles actives, nouvelles activations de cette image)."""
        active, new = [], []
        fr = metrics.get("frontal_ratio", np.nan)
        for rule in self.frame_rules:
            violated = False
            if state in rule.states and _view_matches(rule, fr):
                results = [_check(c, metrics.get(c.metric, np.nan)) for c in rule.conditions]
                violated = all(r is True for r in results)
            if violated:
                n = self._streak.get(rule.id, 0) + 1
                self._streak[rule.id] = n
                if n == 1:
                    self._first_t[rule.id] = t
                if n >= rule.min_frames:
                    active.append(rule)
                    if rule.id not in self._active:
                        self._active.add(rule.id)
                        new.append(Activation(rule, t - self._first_t[rule.id]))
            else:
                self._streak[rule.id] = 0
                self._active.discard(rule.id)
        return active, new

    def evaluate_rep(self, buf: RepBuffer) -> list[RuleConfig]:
        violated = []
        fr = float(np.nanmedian(buf.series("frontal_ratio"))) if len(buf) and not np.all(np.isnan(buf.series("frontal_ratio"))) else np.nan
        for rule in self.rep_rules:
            if not _view_matches(rule, fr):
                continue
            results = []
            for c in rule.conditions:
                vals = buf.series(c.metric, rule.states)
                if vals.size == 0 or np.all(np.isnan(vals)):
                    results.append(None)
                    continue
                results.append(_check(c, float(_AGG[c.agg](vals))))
            if results and all(r is True for r in results):
                violated.append(rule)
        return violated
