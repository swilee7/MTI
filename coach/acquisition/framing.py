"""Vérification du cadrage avant la séance (EF-03)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

MIN_BRIGHTNESS = 50       # niveau de gris moyen minimal (0–255)
MIN_BODY_HEIGHT = 0.35    # part minimale de la hauteur d'image occupée par le corps
MAX_BODY_EXTENT = 0.98    # le corps ne doit pas toucher les bords


@dataclass
class FramingStatus:
    ok: bool
    messages: list[str] = field(default_factory=list)


def check_framing(frame: np.ndarray, lm: np.ndarray | None, required: tuple[int, ...], vis_thr: float = 0.5) -> FramingStatus:
    msgs = []
    small = cv2.resize(frame, (64, 48))
    if float(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).mean()) < MIN_BRIGHTNESS:
        msgs.append("Éclairage insuffisant")
    if lm is None:
        msgs.append("Aucune personne détectée")
        return FramingStatus(False, msgs)

    missing = [i for i in required if lm[i, 3] < vis_thr]
    if missing:
        msgs.append("Corps entier non visible : recule-toi ou ajuste la caméra")
    else:
        pts = lm[list(required), :2]
        x0, y0 = pts.min(axis=0)
        x1, y1 = pts.max(axis=0)
        extent = max(y1 - y0, x1 - x0)
        if extent < MIN_BODY_HEIGHT:
            msgs.append("Rapproche-toi de la caméra")
        if x0 < 1 - MAX_BODY_EXTENT or y0 < 1 - MAX_BODY_EXTENT or x1 > MAX_BODY_EXTENT or y1 > MAX_BODY_EXTENT:
            msgs.append("Place-toi au centre de l'image")
    return FramingStatus(not msgs, msgs)
