"""Export de la vidéo annotée (EF-18).

Encode en H.264 avec PyAV si disponible (lisible dans un navigateur),
sinon en MPEG-4 avec OpenCV.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np


class AnnotatedVideoWriter:
    def __init__(self, path: str | Path, fps: float):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps and fps > 1 else 30.0
        self._container = self._stream = self._cv = None
        self._size = None

    def _open(self, w: int, h: int) -> None:
        self._size = (w, h)
        try:
            import av

            self._container = av.open(str(self.path), mode="w")
            self._stream = self._container.add_stream("libx264", rate=Fraction(self.fps).limit_denominator(1000))
            self._stream.width, self._stream.height = w - w % 2, h - h % 2
            self._stream.pix_fmt = "yuv420p"
        except Exception:
            self._container = self._stream = None
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if self._size is None:
            self._open(w, h)
        if (w, h) != self._size:
            frame = cv2.resize(frame, self._size)
        if self._stream is not None:
            import av

            f = frame[: self._stream.height, : self._stream.width]
            vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="bgr24")
            for packet in self._stream.encode(vf):
                self._container.mux(packet)
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._stream is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
            self._container.close()
            self._stream = self._container = None
        if self._cv is not None:
            self._cv.release()
            self._cv = None
