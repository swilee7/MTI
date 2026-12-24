"""Squelettes synthétiques pour les tests (aucune vidéo nécessaire).

Les poses sont construites dans un repère isotrope (X = x · aspect, Y = y)
puis converties en coordonnées normalisées MediaPipe.
"""
from __future__ import annotations

import math

import numpy as np

from coach.pose import landmarks as L

ASPECT = 4 / 3


def _rot(v, deg):
    a = math.radians(deg)
    return np.array([v[0] * math.cos(a) - v[1] * math.sin(a), v[0] * math.sin(a) + v[1] * math.cos(a)])


def _to_lm(points: dict[int, np.ndarray], vis: float = 0.95) -> np.ndarray:
    lm = np.zeros((33, 4))
    lm[:, 3] = 0.0
    for i, p in points.items():
        lm[i] = [p[0] / ASPECT, p[1], 0.0, vis]
    return lm


def squat_side(knee_angle: float, trunk: float = 20.0, heel_lift: float = 0.0) -> np.ndarray:
    """Squat de profil (regard vers +x), genou à ``knee_angle`` degrés."""
    ankle = np.array([0.7, 0.9])
    lean = (180 - knee_angle) / 3  # inclinaison du tibia vers l'avant
    knee = ankle + 0.2 * np.array([math.sin(math.radians(lean)), -math.cos(math.radians(lean))])
    to_ankle = (ankle - knee) / np.linalg.norm(ankle - knee)
    cands = [knee + 0.2 * _rot(to_ankle, s * knee_angle) for s in (1, -1)]
    hip = min(cands, key=lambda p: p[0])  # la hanche part en arrière
    shoulder = hip + 0.25 * np.array([math.sin(math.radians(trunk)), -math.cos(math.radians(trunk))])
    elbow = shoulder + np.array([0.08, 0.06])
    wrist = elbow + np.array([0.1, 0.0])
    heel = ankle + np.array([-0.03, 0.01 - heel_lift])
    foot = ankle + np.array([0.06, 0.01])
    nose = shoulder + np.array([0.04, -0.07])
    pts = {L.NOSE: nose}
    for side in (0, 1):
        pts.update({
            (L.L_SHOULDER, L.R_SHOULDER)[side]: shoulder, (L.L_ELBOW, L.R_ELBOW)[side]: elbow,
            (L.L_WRIST, L.R_WRIST)[side]: wrist, (L.L_HIP, L.R_HIP)[side]: hip,
            (L.L_KNEE, L.R_KNEE)[side]: knee, (L.L_ANKLE, L.R_ANKLE)[side]: ankle,
            (L.L_HEEL, L.R_HEEL)[side]: heel, (L.L_FOOT, L.R_FOOT)[side]: foot,
        })
    return _to_lm(pts)


def squat_front(knee_y_drop: float = 0.05, valgus_ratio: float = 1.0) -> np.ndarray:
    """Squat de face : écart des genoux = ``valgus_ratio`` × écart des chevilles."""
    cx = 0.65
    pts = {L.NOSE: np.array([cx, 0.28])}
    for sign, (sh, el, wr, hp, kn, an, he, fo) in (
        (-1, (L.L_SHOULDER, L.L_ELBOW, L.L_WRIST, L.L_HIP, L.L_KNEE, L.L_ANKLE, L.L_HEEL, L.L_FOOT)),
        (1, (L.R_SHOULDER, L.R_ELBOW, L.R_WRIST, L.R_HIP, L.R_KNEE, L.R_ANKLE, L.R_HEEL, L.R_FOOT)),
    ):
        pts[sh] = np.array([cx + sign * 0.1, 0.35 + knee_y_drop])
        pts[el] = np.array([cx + sign * 0.13, 0.48 + knee_y_drop])
        pts[wr] = np.array([cx + sign * 0.13, 0.58 + knee_y_drop])
        pts[hp] = np.array([cx + sign * 0.07, 0.6 + knee_y_drop])
        pts[kn] = np.array([cx + sign * 0.09 * valgus_ratio, 0.75])
        pts[an] = np.array([cx + sign * 0.09, 0.9])
        pts[he] = np.array([cx + sign * 0.09, 0.92])
        pts[fo] = np.array([cx + sign * 0.1, 0.93])
    return _to_lm(pts)


def raise_front(arm: float = 20.0, leg: float = 5.0, bend: float = 175.0, side: str = "right") -> np.ndarray:
    """Debout de face : un bras écarté de ``arm``° et une jambe de ``leg``° (côté ``side``), coude à ``bend``°."""
    cx, s = 0.65, 1 if side == "left" else -1
    pts = {L.NOSE: np.array([cx, 0.15])}

    def out(sg, deg):
        return np.array([sg * math.sin(math.radians(deg)), math.cos(math.radians(deg))])

    for sg, (sh, el, wr, hp, kn, an, he, fo) in (
        (1, (L.L_SHOULDER, L.L_ELBOW, L.L_WRIST, L.L_HIP, L.L_KNEE, L.L_ANKLE, L.L_HEEL, L.L_FOOT)),
        (-1, (L.R_SHOULDER, L.R_ELBOW, L.R_WRIST, L.R_HIP, L.R_KNEE, L.R_ANKLE, L.R_HEEL, L.R_FOOT)),
    ):
        a, g, b = (arm, leg, bend) if sg == s else (15.0, 3.0, 175.0)
        pts[hp] = np.array([cx + sg * 0.08, 0.5])
        pts[sh] = np.array([cx + sg * 0.08, 0.25])
        pts[el] = pts[sh] + 0.12 * out(sg, a)
        pts[wr] = pts[el] + 0.11 * out(sg, a + 180 - b)
        pts[kn] = pts[hp] + 0.2 * out(sg, g)
        pts[an] = pts[hp] + 0.4 * out(sg, g)
        pts[he], pts[fo] = pts[an] + [0, 0.02], pts[an] + [sg * 0.01, 0.03]
    return _to_lm(pts)


def arm_back_side(ext: float = 0.0, trunk: float = 3.0, facing: int = 1) -> np.ndarray:
    """Debout de profil : bras reculé de ``ext``° par rapport au tronc."""
    lm = squat_side(178, trunk=trunk)
    xy = lm[:, :2] * [ASPECT, 1]
    sh, hip = xy[L.L_SHOULDER].copy(), xy[L.L_HIP].copy()
    arm = _rot((hip - sh) / np.linalg.norm(hip - sh), ext)  # regard vers +x : l'arrière est vers -x
    for el, wr in ((L.L_ELBOW, L.L_WRIST), (L.R_ELBOW, L.R_WRIST)):
        xy[el], xy[wr] = sh + 0.12 * arm, sh + 0.23 * arm
    if facing < 0:
        xy[:, 0] = ASPECT - xy[:, 0]
    lm[:, :2] = xy / [ASPECT, 1]
    return lm


def rep_angles(n_reps: int, top: float = 175, bottom: float = 80, fps: float = 30, rep_s: float = 2.0, pause_s: float = 0.5):
    """Série d'angles (t, angle) : ``n_reps`` cycles complets haut → bas → haut."""
    out, t = [], 0.0
    n_rep, n_pause = int(rep_s * fps), int(pause_s * fps)
    for _ in range(n_reps):
        for _ in range(n_pause):
            out.append((t, top)); t += 1 / fps
        for k in range(n_rep):
            phase = k / n_rep
            out.append((t, top - (top - bottom) * math.sin(math.pi * phase))); t += 1 / fps
    for _ in range(n_pause):
        out.append((t, top)); t += 1 / fps
    return out
