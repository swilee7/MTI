"""Calcul des métriques articulaires à partir des 33 points (EF-06, EF-07).

Entrée : tableau ``(33, 4)`` = (x, y, z, visibilité) en coordonnées normalisées
MediaPipe. Les abscisses sont multipliées par le rapport largeur/hauteur de
l'image pour que les angles soient calculés dans un repère isotrope.

Une métrique impossible à calculer (points peu visibles, vue inadaptée)
vaut ``nan`` : les règles et la machine à états l'ignorent.
"""
from __future__ import annotations

import numpy as np

from coach.angles.geometry import (
    NAN,
    angle_3pts,
    distance,
    inclination_from_vertical,
    signed_offset_from_line,
    tilt_from_horizontal,
)
from coach.pose import landmarks as L

VIS_THRESHOLD = 0.5
FRONT_VIEW_RATIO = 0.5  # largeur d'épaules / longueur du torse au-delà de laquelle on est de face

_SIDED = ("knee", "hip", "elbow", "shoulder", "alignment")

METRIC_NAMES = frozenset(
    [f"{m}_{s}" for m in _SIDED for s in ("left", "right")]
    + list(_SIDED)
    + [
        "trunk_inclination",
        "hip_offset",
        "knee_valgus_ratio",
        "heel_lift",
        "front_knee",
        "back_knee",
        "front_knee_over_toe",
        "lateral_tilt",
        "frontal_ratio",
        "arm_raise",
        "arm_elbow",
        "shoulder_hike",
        "arm_extension",
        "leg_raise",
        "leg_knee",
    ]
)


def view_of(frontal_ratio: float) -> str | None:
    """'front', 'side' ou None si la vue ne peut être déterminée."""
    if np.isnan(frontal_ratio):
        return None
    return "front" if frontal_ratio >= FRONT_VIEW_RATIO else "side"


class _Points:
    def __init__(self, lm: np.ndarray, aspect: float, vis_thr: float):
        self.lm = lm
        self.xy = np.column_stack([lm[:, 0] * aspect, lm[:, 1]])
        self.vis = lm[:, 3]
        self.thr = vis_thr

    def p(self, i: int, thr: float | None = None) -> np.ndarray:
        if self.vis[i] < (self.thr if thr is None else thr):
            return np.array([NAN, NAN])
        return self.xy[i]

    def min_vis(self, idx) -> float:
        return float(min(self.vis[i] for i in idx))

    def mid(self, i: int, j: int) -> np.ndarray:
        a, b = self.p(i), self.p(j)
        ok_a, ok_b = not np.isnan(a).any(), not np.isnan(b).any()
        if ok_a and ok_b:
            return (a + b) / 2
        return a if ok_a else b


def _limb_raises(pts: _Points, m: dict[str, float], view: str | None) -> None:
    """Élévations d'un membre : le membre actif est le plus écarté du corps.

    Indépendant du côté : les mêmes seuils servent à gauche et à droite.
    """
    # Bras écarté : angle hanche–épaule–coude le plus grand.
    raises = (m["shoulder_left"], m["shoulder_right"])
    if not np.all(np.isnan(raises)):
        side = int(np.nanargmax(raises))
        m["arm_raise"] = raises[side]
        m["arm_elbow"] = (m["elbow_left"], m["elbow_right"])[side]
        if view == "front":
            # Épaule active plus haute que l'autre (> 0), en degrés.
            act, oth = (L.L_SHOULDER, L.R_SHOULDER) if side == 0 else (L.R_SHOULDER, L.L_SHOULDER)
            a, o = pts.p(act), pts.p(oth)
            if not np.isnan(np.r_[a, o]).any():
                m["shoulder_hike"] = float(np.degrees(np.arctan2(o[1] - a[1], abs(a[0] - o[0]) + 1e-9)))

    # Jambe écartée : inclinaison hanche → cheville par rapport à la verticale.
    legs = []
    for hip_i, ank_i in ((L.L_HIP, L.L_ANKLE), (L.R_HIP, L.R_ANKLE)):
        legs.append(inclination_from_vertical(pts.p(ank_i), pts.p(hip_i)))
    if not np.all(np.isnan(legs)):
        side = int(np.nanargmax(legs))
        m["leg_raise"] = float(legs[side])
        m["leg_knee"] = (m["knee_left"], m["knee_right"])[side]

    # Bras tendu vers l'arrière, de profil : angle signé avec l'axe du tronc.
    if view == "side":
        facing = _facing(pts)
        if facing:
            exts = []
            for sh_i, el_i, hip_i in ((L.L_SHOULDER, L.L_ELBOW, L.L_HIP), (L.R_SHOULDER, L.R_ELBOW, L.R_HIP)):
                arm, trunk = pts.p(el_i) - pts.p(sh_i), pts.p(hip_i) - pts.p(sh_i)
                cross = trunk[0] * arm[1] - trunk[1] * arm[0]
                exts.append(float(np.degrees(np.arctan2(cross, float(np.dot(trunk, arm))))) * facing)
            if not np.all(np.isnan(exts)):
                m["arm_extension"] = float(np.nanmax(exts))


def _facing(pts: _Points) -> float:
    """+1 si la personne regarde vers la droite de l'image, -1 vers la gauche, 0 si inconnu."""
    votes = 0.0
    for heel_i, foot_i in ((L.L_HEEL, L.L_FOOT), (L.R_HEEL, L.R_FOOT)):
        d = pts.p(foot_i) - pts.p(heel_i)
        if not np.isnan(d).any():
            votes += d[0]
    return float(np.sign(votes))


def compute_metrics(lm: np.ndarray, aspect: float = 4 / 3, vis_thr: float = VIS_THRESHOLD) -> dict[str, float]:
    pts = _Points(np.asarray(lm, dtype=float), aspect, vis_thr)
    m: dict[str, float] = {name: NAN for name in METRIC_NAMES}

    # Vue de face / de profil (points bruts, seuil de visibilité bas).
    sh_w = distance(pts.p(L.L_SHOULDER, 0.2), pts.p(L.R_SHOULDER, 0.2))
    mid_sh_raw = (pts.xy[L.L_SHOULDER] + pts.xy[L.R_SHOULDER]) / 2
    mid_hip_raw = (pts.xy[L.L_HIP] + pts.xy[L.R_HIP]) / 2
    torso_raw = float(np.linalg.norm(mid_sh_raw - mid_hip_raw))
    if not np.isnan(sh_w) and torso_raw > 1e-6:
        m["frontal_ratio"] = sh_w / torso_raw
    view = view_of(m["frontal_ratio"])

    # Angles articulaires gauche / droite puis fusion.
    best_side: dict[str, int] = {}
    for name, (left, right) in L.ANGLE_TRIPLETS.items():
        al = angle_3pts(*(pts.p(i) for i in left))
        ar = angle_3pts(*(pts.p(i) for i in right))
        m[f"{name}_left"], m[f"{name}_right"] = al, ar
        vl, vr = pts.min_vis(left), pts.min_vis(right)
        if not np.isnan(al) and not np.isnan(ar) and view == "front":
            m[name] = (al + ar) / 2
        elif not np.isnan(al) and (np.isnan(ar) or vl >= vr):
            m[name] = al
        elif not np.isnan(ar):
            m[name] = ar
        best_side[name] = 0 if vl >= vr else 1

    # Inclinaison du tronc par rapport à la verticale.
    mid_hip = pts.mid(L.L_HIP, L.R_HIP)
    mid_sh = pts.mid(L.L_SHOULDER, L.R_SHOULDER)
    m["trunk_inclination"] = inclination_from_vertical(mid_hip, mid_sh)
    torso = distance(mid_hip, mid_sh)

    # Pompe : position du bassin par rapport à la ligne épaule–cheville.
    side = best_side["alignment"]
    sh, hip, ank = (L.ANGLE_TRIPLETS["alignment"][side])
    torso_side = distance(pts.p(sh), pts.p(hip))
    if torso_side and not np.isnan(torso_side) and torso_side > 1e-6:
        m["hip_offset"] = signed_offset_from_line(pts.p(hip), pts.p(sh), pts.p(ank)) / torso_side

    if view == "front":
        # Valgus : écart des genoux comparé à celui des chevilles.
        knee_w = distance(pts.p(L.L_KNEE), pts.p(L.R_KNEE))
        ank_w = distance(pts.p(L.L_ANKLE), pts.p(L.R_ANKLE))
        if not np.isnan(ank_w) and not np.isnan(torso) and ank_w > 0.1 * torso:
            m["knee_valgus_ratio"] = knee_w / ank_w
        # Déséquilibre latéral : inclinaison de la ligne des hanches ou des épaules.
        tilts = [
            tilt_from_horizontal(pts.p(L.L_HIP), pts.p(L.R_HIP)),
            tilt_from_horizontal(pts.p(L.L_SHOULDER), pts.p(L.R_SHOULDER)),
        ]
        tilts = [t for t in tilts if not np.isnan(t)]
        if tilts:
            m["lateral_tilt"] = max(tilts)

    if view == "side":
        # Talons décollés : talon plus haut que la pointe du pied.
        lifts = []
        for hip_i, ank_i, heel_i, foot_i in (
            (L.L_HIP, L.L_ANKLE, L.L_HEEL, L.L_FOOT),
            (L.R_HIP, L.R_ANKLE, L.R_HEEL, L.R_FOOT),
        ):
            leg = distance(pts.p(hip_i), pts.p(ank_i))
            heel, foot = pts.p(heel_i), pts.p(foot_i)
            if not np.isnan(leg) and leg > 1e-6 and not np.isnan(heel).any() and not np.isnan(foot).any():
                lifts.append((foot[1] - heel[1]) / leg)
        if lifts:
            m["heel_lift"] = max(lifts)

    # Fente : jambe avant = hanche la plus fléchie.
    hl, hr = m["hip_left"], m["hip_right"]
    kl, kr = m["knee_left"], m["knee_right"]
    if not np.isnan(hl) and not np.isnan(hr):
        front = 0 if hl <= hr else 1
    elif not np.isnan(kl) or not np.isnan(kr):
        front = 0 if not np.isnan(kl) else 1
    else:
        front = None
    if front is not None:
        knees = (kl, kr)
        m["front_knee"] = knees[front]
        m["back_knee"] = knees[1 - front]
        if view == "side":
            hip_i, knee_i, ank_i, heel_i, foot_i = (
                (L.L_HIP, L.L_KNEE, L.L_ANKLE, L.L_HEEL, L.L_FOOT),
                (L.R_HIP, L.R_KNEE, L.R_ANKLE, L.R_HEEL, L.R_FOOT),
            )[front]
            knee, heel, foot = pts.p(knee_i), pts.p(heel_i), pts.p(foot_i)
            leg = distance(pts.p(hip_i), pts.p(ank_i))
            if not np.isnan(leg) and leg > 1e-6 and not np.isnan(np.r_[knee, heel, foot]).any():
                direction = 1.0 if foot[0] >= heel[0] else -1.0
                m["front_knee_over_toe"] = (knee[0] - foot[0]) * direction / leg

    _limb_raises(pts, m, view)
    return m
