"""Estimation de posture avec MediaPipe Pose (EF-04).

Utilise l'API historique ``mp.solutions.pose`` si elle est disponible, sinon
l'API « Tasks » (``PoseLandmarker``), qui demande un fichier modèle ``.task``.
Tout le traitement est local (ENF-07).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from coach.config import ROOT_DIR

TASK_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task"
)


class PoseEstimator:
    """Renvoie, pour une image BGR, un tableau (33, 4) : x, y, z, visibilité."""

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
    ):
        import mediapipe as mp

        self._backend = None
        solutions = getattr(mp, "solutions", None)
        if solutions is not None and hasattr(solutions, "pose"):
            self._pose = solutions.pose.Pose(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                smooth_landmarks=True,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._backend = "solutions"
        else:
            self._init_tasks(mp, model_complexity, min_detection_confidence, min_tracking_confidence)
        self._last_ts_ms = -1

    def _init_tasks(self, mp, complexity, det_conf, track_conf) -> None:
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision

        variant = {0: "lite", 1: "full", 2: "heavy"}.get(complexity, "full")
        model_path = ROOT_DIR / "models" / f"pose_landmarker_{variant}.task"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modèle MediaPipe introuvable : {model_path}\n"
                f"Téléchargez-le depuis {TASK_MODEL_URL.format(variant=variant)}"
            )
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=det_conf,
            min_tracking_confidence=track_conf,
        )
        self._mp = mp
        self._pose = vision.PoseLandmarker.create_from_options(options)
        self._backend = "tasks"

    @property
    def backend(self) -> str:
        return self._backend

    def detect(self, frame_bgr: np.ndarray, timestamp_s: float | None = None) -> np.ndarray | None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self._backend == "solutions":
            rgb.flags.writeable = False
            res = self._pose.process(rgb)
            if res.pose_landmarks is None:
                return None
            pts = res.pose_landmarks.landmark
        else:
            ts = int((timestamp_s or 0) * 1000)
            ts = max(ts, self._last_ts_ms + 1)  # horodatage strictement croissant
            self._last_ts_ms = ts
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            res = self._pose.detect_for_video(image, ts)
            if not res.pose_landmarks:
                return None
            pts = res.pose_landmarks[0]
        return np.array([[p.x, p.y, p.z, getattr(p, "visibility", 1.0) or 0.0] for p in pts], dtype=float)

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
            self._pose = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def model_path_hint() -> Path:
    return ROOT_DIR / "models"
