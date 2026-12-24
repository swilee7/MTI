"""Caractéristiques d'une répétition pour le classifieur (section 9.5).

* min / max / moyenne / écart-type des métriques listées dans ``ml_features`` ;
* amplitude et durée, part du temps passée en descente ;
* symétrie gauche / droite (genou, hanche, coude) ;
* coordonnées normalisées au point bas : centrées sur le bassin, mises à
  l'échelle par la longueur du torse, orientées vers la droite.
"""
from __future__ import annotations

import warnings

import numpy as np

from coach.config import ExerciseConfig
from coach.pose import landmarks as L
from coach.state_machine.rep_buffer import RepBuffer


def _stats(x: np.ndarray) -> tuple[float, float, float, float]:
    if x.size == 0 or np.all(np.isnan(x)):
        return (np.nan,) * 4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmin(x)), float(np.nanmax(x)), float(np.nanmean(x)), float(np.nanstd(x))


def normalized_keypoints(lm: np.ndarray, aspect: float) -> dict[str, float]:
    xy = np.column_stack([lm[:, 0] * aspect, lm[:, 1]])
    hip = (xy[L.L_HIP] + xy[L.R_HIP]) / 2
    sh = (xy[L.L_SHOULDER] + xy[L.R_SHOULDER]) / 2
    torso = float(np.linalg.norm(sh - hip))
    out = {}
    if torso < 1e-6:
        for i in L.FEATURE_POINTS:
            out[f"kp{i}_x"] = out[f"kp{i}_y"] = np.nan
        return out
    # Orientation : la personne « regarde » vers +x (le nez devant les épaules).
    sign = -1.0 if xy[L.NOSE, 0] < sh[0] else 1.0
    for i in L.FEATURE_POINTS:
        rel = (xy[i] - hip) / torso
        out[f"kp{i}_x"] = float(rel[0] * sign)
        out[f"kp{i}_y"] = float(rel[1])
    return out


def extract_rep_features(buf: RepBuffer, exercise: ExerciseConfig, aspect: float = 4 / 3) -> dict[str, float]:
    feats: dict[str, float] = {}
    for name in exercise.ml_features:
        mn, mx, mean, std = _stats(buf.series(name))
        feats[f"{name}_min"], feats[f"{name}_max"] = mn, mx
        feats[f"{name}_mean"], feats[f"{name}_std"] = mean, std

    primary = buf.series(exercise.primary_metric)
    mn, mx, _, _ = _stats(primary)
    feats["amplitude"] = mx - mn if not np.isnan(mn) else np.nan
    feats["duration"] = buf.duration
    if primary.size and not np.all(np.isnan(primary)) and buf.duration > 0:
        i_min = int(np.nanargmin(exercise.state_machine.sign * primary))  # point d'effort maximal
        feats["descent_ratio"] = (buf.times[i_min] - buf.times[0]) / buf.duration
    else:
        i_min = None
        feats["descent_ratio"] = np.nan

    for joint in ("knee", "hip", "elbow"):
        diff = np.abs(buf.series(f"{joint}_left") - buf.series(f"{joint}_right"))
        feats[f"sym_{joint}"] = _stats(diff)[2]

    if not exercise.ml_keypoints:
        return feats
    if i_min is not None and buf.landmarks:
        feats.update(normalized_keypoints(buf.landmarks[i_min], aspect))
    else:
        feats.update({f"kp{i}_{c}": np.nan for i in L.FEATURE_POINTS for c in "xy"})
    return feats


def feature_names(exercise: ExerciseConfig) -> list[str]:
    """Ordre de référence des colonnes (identique à extract_rep_features)."""
    names = [f"{m}_{s}" for m in exercise.ml_features for s in ("min", "max", "mean", "std")]
    names += ["amplitude", "duration", "descent_ratio", "sym_knee", "sym_hip", "sym_elbow"]
    if exercise.ml_keypoints:
        names += [f"kp{i}_{c}" for i in L.FEATURE_POINTS for c in "xy"]
    return names
