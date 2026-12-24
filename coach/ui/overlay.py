"""Retour visuel en surimpression : squelette, angles, compteur, messages (EF-13, EF-14).

Le texte est dessiné avec Pillow pour afficher correctement les accents
(les polices Hershey d'OpenCV ne gèrent que l'ASCII).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from coach.pose import landmarks as L

GREEN = (62, 243, 175)  # vert citron du thème de l'interface (#aff33e)
RED = (60, 60, 230)
YELLOW = (40, 200, 240)
WHITE = (255, 255, 255)
GREY = (180, 180, 180)
DARK = (30, 30, 30)

ANGLE_LABELS = {
    "knee": "Genou", "hip": "Hanche", "elbow": "Coude", "shoulder": "Épaule",
    "alignment": "Alignement", "trunk_inclination": "Tronc", "arm_raise": "Bras", "arm_elbow": "Coude", "shoulder_hike": "Épaule",
    "arm_extension": "Extension", "leg_raise": "Jambe", "leg_knee": "Genou", "front_knee": "Genou avant",
    "back_knee": "Genou arrière", "lateral_tilt": "Bascule", "hip_offset": "Bassin",
    "knee_valgus_ratio": "Écart genoux", "heel_lift": "Talons", "front_knee_over_toe": "Genou/pied",
}
STATE_LABELS = {"HAUT": "Haut", "DESCENTE": "Descente", "BAS": "Bas", "REMONTEE": "Remontée", "CADRAGE": "Cadrage"}
_JOINT_POINTS = {
    "knee": (L.L_KNEE, L.R_KNEE), "hip": (L.L_HIP, L.R_HIP), "elbow": (L.L_ELBOW, L.R_ELBOW),
    "shoulder": (L.L_SHOULDER, L.R_SHOULDER),
}
_FONT_CANDIDATES = ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "segoeui.ttf", "Helvetica.ttc", "LiberationSans-Regular.ttf")


@lru_cache(maxsize=16)
def _font(size: int, bold: bool = False):
    names = (("arialbd.ttf", "DejaVuSans-Bold.ttf", "segoeuib.ttf") if bold else ()) + _FONT_CANDIDATES
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def fmt_metric(name: str, value: float) -> str:
    if value is None or np.isnan(value):
        return "–"
    if name in ("hip_offset", "knee_valgus_ratio", "heel_lift", "front_knee_over_toe"):
        return f"{value:.2f}"
    return f"{value:.0f}°"


@dataclass
class OverlayData:
    exercise: str
    state: str
    set_index: int
    target_sets: int
    rep_in_set: int
    target_reps: int
    total_reps: int
    good_reps: int
    metrics: dict[str, float] = field(default_factory=dict)
    display_angles: tuple[str, ...] = ()
    messages: list[str] = field(default_factory=list)       # erreurs actives (rouge)
    banner: str | None = None                                # retour après répétition
    banner_good: bool = True
    framing: list[str] = field(default_factory=list)        # consignes de cadrage
    fps: float | None = None
    hud: bool = True  # False : squelette et angles seulement (les textes sont affichés par l'interface web)


def draw_skeleton(img: np.ndarray, lm: np.ndarray, color, vis_thr: float = 0.5) -> None:
    h, w = img.shape[:2]
    pts = {i: (int(lm[i, 0] * w), int(lm[i, 1] * h)) for i in L.BODY_POINTS if lm[i, 3] >= vis_thr}
    for a, b in L.BODY_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], color, 3, cv2.LINE_AA)
    for p in pts.values():
        cv2.circle(img, p, 5, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, p, 5, color, 1, cv2.LINE_AA)


def _panel(img, x0, y0, x1, y1, alpha=0.55):
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(img.shape[1], x1), min(img.shape[0], y1)
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha) + np.array(DARK) * alpha).astype(np.uint8)


def render(frame: np.ndarray, lm: np.ndarray | None, d: OverlayData) -> np.ndarray:
    img = frame.copy()
    h, w = img.shape[:2]
    s = max(0.6, min(1.6, h / 480))  # échelle des textes
    texts: list[tuple] = []  # (x, y, texte, couleur BGR, taille, gras)

    if lm is not None:
        draw_skeleton(img, lm, RED if d.messages else GREEN)
        for name, (li, ri) in _JOINT_POINTS.items():
            if name in d.display_angles and not np.isnan(d.metrics.get(name, np.nan)):
                i = li if lm[li, 3] >= lm[ri, 3] else ri
                if lm[i, 3] >= 0.5:
                    texts.append((int(lm[i, 0] * w) + 8, int(lm[i, 1] * h) - 10, fmt_metric(name, d.metrics[name]), YELLOW, int(18 * s), True))

    if not d.hud:
        return _draw_texts(img, texts)

    # Panneau compteur
    lines = [
        (d.exercise, WHITE, int(22 * s), True),
        (f"Série {d.set_index}/{d.target_sets}   Rép. {d.rep_in_set}/{d.target_reps}", WHITE, int(18 * s), False),
        (f"Correctes : {d.good_reps}/{d.total_reps}", GREEN if d.good_reps == d.total_reps else YELLOW, int(18 * s), False),
        (f"État : {STATE_LABELS.get(d.state, d.state)}", GREY, int(16 * s), False),
    ]
    for name in d.display_angles:
        lines.append((f"{ANGLE_LABELS.get(name, name)} : {fmt_metric(name, d.metrics.get(name, np.nan))}", GREY, int(16 * s), False))
    if d.fps:
        lines.append((f"{d.fps:.0f} FPS", GREY, int(14 * s), False))
    line_h = [int(sz * 1.35) for _, _, sz, _ in lines]
    panel_h = sum(line_h) + int(16 * s)
    _panel(img, 8, 8, 8 + int(300 * s), 8 + panel_h)
    y = 8 + int(8 * s)
    for (txt, col, sz, bold), lh in zip(lines, line_h):
        texts.append((8 + int(10 * s), y, txt, col, sz, bold))
        y += lh

    # Messages de correction / retour de répétition
    banner_lines = [(m, RED) for m in d.messages[:3]]
    if not banner_lines and d.banner:
        banner_lines = [(d.banner, GREEN if d.banner_good else RED)]
    if banner_lines:
        size = int(26 * s)
        bh = len(banner_lines) * int(size * 1.4) + int(14 * s)
        _panel(img, 0, h - bh, w, h, alpha=0.65)
        yy = h - bh + int(7 * s)
        for txt, col in banner_lines:
            texts.append((int(14 * s), yy, txt, col, size, True))
            yy += int(size * 1.4)

    # Consignes de cadrage
    if d.framing:
        size = int(24 * s)
        fh = len(d.framing) * int(size * 1.4) + int(14 * s)
        top = h // 2 - fh // 2
        _panel(img, 0, top, w, top + fh, alpha=0.7)
        yy = top + int(7 * s)
        for txt in d.framing:
            texts.append((int(14 * s), yy, txt, YELLOW, size, True))
            yy += int(size * 1.4)

    return _draw_texts(img, texts)


def _draw_texts(img: np.ndarray, texts) -> np.ndarray:
    if not texts:
        return img
    pil = Image.fromarray(img)  # tableau BGR : on inverse les couleurs ci-dessous
    draw = ImageDraw.Draw(pil)
    for x, y, txt, (b, g, r), size, bold in texts:
        font = _font(size, bold)
        draw.text((x + 1, y + 1), txt, font=font, fill=(0, 0, 0))
        draw.text((x, y), txt, font=font, fill=(b, g, r))
    return np.asarray(pil).copy()
