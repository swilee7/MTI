"""Sources d'images : caméra en direct ou vidéo importée (EF-00, EF-01, EF-02)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def resize_max_width(frame: np.ndarray, max_width: int | None) -> np.ndarray:
    if max_width and frame.shape[1] > max_width:
        scale = max_width / frame.shape[1]
        frame = cv2.resize(frame, (max_width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    return frame


class CameraSource:
    """Webcam ou caméra USB. L'horodatage est l'horloge réelle."""

    live = True

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, mirror: bool = True):
        backend = cv2.CAP_DSHOW if hasattr(cv2, "CAP_DSHOW") and _is_windows() else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la caméra n° {index}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.mirror = mirror
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._t0 = time.monotonic()

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            if self.mirror:
                frame = cv2.flip(frame, 1)
            yield frame, time.monotonic() - self._t0

    def release(self) -> None:
        self.cap.release()


class VideoFileSource:
    """Fichier vidéo analysé image par image. L'horodatage suit la vidéo."""

    live = False

    def __init__(self, path: str | Path, max_width: int | None = 640):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Vidéo introuvable : {path}")
        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Format non pris en charge : {path.suffix} (attendu : {', '.join(VIDEO_EXTENSIONS)})")
        self.path = path
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Impossible de lire la vidéo : {path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 1 else 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.max_width = max_width

    def __iter__(self) -> Iterator[tuple[np.ndarray, float]]:
        idx = 0
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield resize_max_width(frame, self.max_width), idx / self.fps
            idx += 1

    def release(self) -> None:
        self.cap.release()


def _is_windows() -> bool:
    import sys

    return sys.platform.startswith("win")
