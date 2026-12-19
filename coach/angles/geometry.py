"""Fonctions géométriques 2D (section 9.2 du cahier des charges).

Toutes les fonctions renvoient ``nan`` si un point est absent (``nan``)
ou si un vecteur est de longueur nulle.
"""
from __future__ import annotations

import math

import numpy as np

NAN = float("nan")


def _valid(*pts: np.ndarray) -> bool:
    return all(p is not None and not np.any(np.isnan(p)) for p in pts)


def angle_3pts(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle ABC en degrés : arccos(BA·BC / (|BA| |BC|))."""
    if not _valid(a, b, c):
        return NAN
    ba, bc = a - b, c - b
    na, nc = np.linalg.norm(ba), np.linalg.norm(bc)
    if na < 1e-9 or nc < 1e-9:
        return NAN
    cos = float(np.dot(ba, bc) / (na * nc))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def inclination_from_vertical(low: np.ndarray, high: np.ndarray) -> float:
    """Angle (°) entre le vecteur low→high et la verticale montante.

    Coordonnées image : y vers le bas, donc la verticale montante est (0, -1).
    0° = segment vertical, 90° = segment horizontal.
    """
    if not _valid(low, high):
        return NAN
    v = high - low
    n = np.linalg.norm(v)
    if n < 1e-9:
        return NAN
    cos = float(-v[1] / n)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def tilt_from_horizontal(a: np.ndarray, b: np.ndarray) -> float:
    """Inclinaison (°, 0–90) du segment AB par rapport à l'horizontale."""
    if not _valid(a, b):
        return NAN
    dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
    if dx < 1e-9 and dy < 1e-9:
        return NAN
    return math.degrees(math.atan2(dy, dx))


def signed_offset_from_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distance de P à la droite (AB), positive si P est AU-DESSUS de la droite.

    « Au-dessus » est pris au sens de l'image (y plus petit). Utilisé pour
    distinguer, à la pompe, le bassin affaissé (< 0) des fesses trop hautes (> 0).
    """
    if not _valid(p, a, b):
        return NAN
    ab = b - a
    n2 = float(np.dot(ab, ab))
    if n2 < 1e-12:
        return NAN
    t = float(np.dot(p - a, ab) / n2)
    proj = a + t * ab
    d = proj - p
    dist = float(np.linalg.norm(d))
    return dist if d[1] > 0 else -dist


def distance(a: np.ndarray, b: np.ndarray) -> float:
    if not _valid(a, b):
        return NAN
    return float(np.linalg.norm(a - b))
