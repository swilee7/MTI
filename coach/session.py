"""Gestionnaire de séance : historique, séries, bilan (EF-16, EF-17, EF-18)."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


@dataclass
class RepRecord:
    index: int
    set_index: int
    rep_in_set: int
    t_start: float
    t_end: float
    min_angle: float
    is_good: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ml_prob_bad: float | None = None
    ml_error_type: str | None = None

    @property
    def duration(self) -> float:
        return self.t_end - self.t_start


@dataclass
class PartialRecord:
    t_start: float
    t_end: float
    set_index: int
    min_angle: float
    label: str


class SessionManager:
    def __init__(self, exercise_name: str, target_sets: int = 3, target_reps: int = 12):
        self.exercise_name = exercise_name
        self.target_sets = max(1, int(target_sets))
        self.target_reps = max(1, int(target_reps))
        self.reps: list[RepRecord] = []
        self.partials: list[PartialRecord] = []
        self.frames: list[dict] = []
        self.alert_latencies: list[float] = []
        self.processing_times: list[float] = []
        self.current_set = 1
        self.rep_in_set = 0
        self.t_first: float | None = None
        self.t_last: float | None = None

    # --- enregistrement ---------------------------------------------------
    def log_frame(self, t: float, state: str, metrics: dict[str, float]) -> None:
        if self.t_first is None:
            self.t_first = t
        self.t_last = t
        self.frames.append({"t": t, "state": state, **metrics})

    def record_rep(self, t_start, t_end, min_angle, verdict) -> RepRecord:
        self.rep_in_set += 1
        rec = RepRecord(
            index=len(self.reps) + 1,
            set_index=self.current_set,
            rep_in_set=self.rep_in_set,
            t_start=t_start,
            t_end=t_end,
            min_angle=min_angle,
            is_good=verdict.is_good,
            errors=list(verdict.errors),
            warnings=list(verdict.warnings),
            ml_prob_bad=verdict.ml_prob_bad,
            ml_error_type=verdict.ml_error_type,
        )
        self.reps.append(rec)
        if self.rep_in_set >= self.target_reps and self.current_set < self.target_sets:
            self.current_set += 1
            self.rep_in_set = 0
        return rec

    def record_partial(self, t_start, t_end, min_angle, label) -> PartialRecord:
        rec = PartialRecord(t_start, t_end, self.current_set, min_angle, label)
        self.partials.append(rec)
        return rec

    # --- état -------------------------------------------------------------
    @property
    def total_reps(self) -> int:
        return len(self.reps)

    @property
    def good_reps(self) -> int:
        return sum(r.is_good for r in self.reps)

    @property
    def objective_reached(self) -> bool:
        return self.total_reps >= self.target_sets * self.target_reps

    # --- bilan --------------------------------------------------------------
    def summary(self, use_target: bool = True) -> dict:
        total, good = self.total_reps, self.good_reps
        attempts = total + len(self.partials)
        quality = good / attempts if attempts else 0.0
        target = self.target_sets * self.target_reps
        completion = min(1.0, total / target) if use_target else (1.0 if total else 0.0)
        score = round(100 * (0.7 * quality + 0.3 * completion)) if attempts else 0

        errors = Counter()
        for r in self.reps:
            errors.update(r.errors)
        for p in self.partials:
            errors[p.label] += 1
        warn = Counter()
        for r in self.reps:
            warn.update(r.warnings)

        durations = [r.duration for r in self.reps]
        proc = np.array(self.processing_times) if self.processing_times else None
        return {
            "exercise": self.exercise_name,
            "target": f"{self.target_sets} x {self.target_reps}" if use_target else None,
            "total_reps": total,
            "good_reps": good,
            "bad_reps": total - good,
            "partial_reps": len(self.partials),
            "good_rate": round(quality, 3),
            "score": score,
            "frequent_errors": errors.most_common(),
            "warnings": warn.most_common(),
            "sets_completed": (total // self.target_reps),
            "duration_s": round((self.t_last or 0) - (self.t_first or 0), 1),
            "mean_rep_duration_s": round(float(np.mean(durations)), 2) if durations else None,
            "mean_fps": round(float(1.0 / proc.mean()), 1) if proc is not None and proc.mean() > 0 else None,
            "mean_alert_latency_ms": round(1000 * float(np.mean(self.alert_latencies)), 0) if self.alert_latencies else None,
        }

    def reps_dataframe(self) -> pd.DataFrame:
        rows = []
        for r in self.reps:
            d = asdict(r)
            d["duration"] = round(r.duration, 3)
            d["errors"] = "; ".join(r.errors)
            d["warnings"] = "; ".join(r.warnings)
            d["status"] = "correcte" if r.is_good else "incorrecte"
            rows.append(d)
        for p in self.partials:
            rows.append({
                "index": None, "set_index": p.set_index, "rep_in_set": None,
                "t_start": p.t_start, "t_end": p.t_end, "min_angle": p.min_angle,
                "is_good": False, "errors": p.label, "warnings": "",
                "ml_prob_bad": None, "ml_error_type": None,
                "duration": round(p.t_end - p.t_start, 3), "status": "incomplète (non comptée)",
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("t_start").reset_index(drop=True)
            df.insert(0, "exercise", self.exercise_name)
        return df

    def frames_dataframe(self) -> pd.DataFrame:
        df = pd.DataFrame(self.frames)
        if not df.empty:
            df = df.dropna(axis=1, how="all")
        return df


def fmt_score(summary: dict) -> str:
    s = summary.get("score")
    return "–" if s is None or (isinstance(s, float) and math.isnan(s)) else f"{s}/100"
