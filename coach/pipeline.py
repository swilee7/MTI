"""Pipeline image par image (figure 1, diagramme de séquence figure 3).

acquisition → estimation de posture → lissage → angles → machine à états
→ correction (règles + ML) → retour utilisateur → enregistrement.

Le même pipeline sert pour la caméra en direct, la vidéo importée,
l'interface web et l'extraction du jeu de données.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from coach.acquisition.framing import FramingStatus, check_framing
from coach.angles.metrics import compute_metrics
from coach.config import ExerciseConfig
from coach.correction import CorrectionEngine, RepVerdict
from coach.ml.classifier import RepClassifier
from coach.pose.estimator import PoseEstimator
from coach.pose.smoothing import LandmarkSmoother, MetricSmoother
from coach.session import SessionManager
from coach.state_machine.machine import RepEvent, RepState, RepStateMachine
from coach.state_machine.rep_buffer import RepBuffer
from coach.ui.overlay import OverlayData, render

BANNER_DURATION = 1.5  # s d'affichage du retour après une répétition
FRAMING_HOLD = 1.0     # s de cadrage correct avant de démarrer (mode direct)
LOGGED_METRICS = ("knee", "hip", "elbow", "trunk_inclination", "alignment", "front_knee", "frontal_ratio",
                  "arm_raise", "arm_extension", "leg_raise")


@dataclass
class FrameResult:
    image: np.ndarray | None
    landmarks: np.ndarray | None
    metrics: dict[str, float]
    state: str
    event: RepEvent | None = None
    verdict: RepVerdict | None = None
    messages: list[str] = field(default_factory=list)
    new_alerts: list[str] = field(default_factory=list)
    framing: FramingStatus | None = None
    notice: tuple[str, bool] | None = None  # (retour après répétition, positif ?)


class CoachPipeline:
    def __init__(
        self,
        exercise: ExerciseConfig,
        session: SessionManager | None = None,
        estimator: PoseEstimator | None = None,
        classifier: RepClassifier | None = None,
        require_framing: bool = False,
        smoothing_window: int = 5,
        vis_threshold: float = 0.5,
        draw: bool = True,
        hud: bool = True,
        on_rep: Callable[[RepBuffer, RepEvent, RepVerdict], None] | None = None,
    ):
        self.exercise = exercise
        self.session = session or SessionManager(exercise.name)
        self.estimator = estimator
        self.correction = CorrectionEngine(exercise, classifier)
        self.machine = RepStateMachine(exercise.state_machine)
        self.lm_smoother = LandmarkSmoother()
        self.metric_smoother = MetricSmoother(smoothing_window)
        self.buffer = RepBuffer()
        self.vis_threshold = vis_threshold
        self.draw = draw
        self.hud = hud
        self.on_rep = on_rep
        self.started = not require_framing
        self._framing_ok_since: float | None = None
        self._banner: tuple[str, bool, float] | None = None
        self._last_wall: float | None = None
        self._fps: float | None = None

    def start(self) -> None:
        """Démarre la séance sans attendre la validation du cadrage."""
        self.started = True

    def process(self, frame: np.ndarray, t: float) -> FrameResult:
        wall0 = time.perf_counter()
        h, w = frame.shape[:2]
        aspect = w / h

        # 5. Estimation de posture
        lm = self.estimator.detect(frame, t) if self.estimator is not None else None
        result = self.process_landmarks(lm, t, aspect, frame)

        elapsed = time.perf_counter() - wall0
        self.session.processing_times.append(elapsed)
        if self._last_wall is not None:
            dt = wall0 - self._last_wall
            if dt > 0:
                self._fps = 1 / dt if self._fps is None else 0.9 * self._fps + 0.1 / dt
        self._last_wall = wall0
        return result

    def process_landmarks(self, lm_raw: np.ndarray | None, t: float, aspect: float, frame: np.ndarray | None = None) -> FrameResult:
        """Traitement à partir des points déjà détectés (utilisé aussi par les tests)."""
        lm = self.lm_smoother(lm_raw) if lm_raw is not None else None
        if lm is None:
            self.lm_smoother.reset()

        # Vérification du cadrage (mode direct uniquement)
        framing = None
        if not self.started:
            framing = check_framing(frame, lm, self.exercise.required_landmarks, self.vis_threshold) if frame is not None else FramingStatus(lm is not None)
            if framing.ok:
                self._framing_ok_since = self._framing_ok_since if self._framing_ok_since is not None else t
                if t - self._framing_ok_since >= FRAMING_HOLD:
                    self.started = True
            else:
                self._framing_ok_since = None

        # 6–7. Angles, lissage, machine à états
        raw = compute_metrics(lm, aspect, self.vis_threshold) if lm is not None else {}
        metrics = self.metric_smoother(raw) if raw else {}
        state = self.machine.state.value
        event = verdict = None
        messages: list[str] = []
        new_alerts: list[str] = []

        if self.started and metrics:
            prev_state = self.machine.state
            event = self.machine.update(metrics.get(self.exercise.primary_metric, np.nan), t)
            state = self.machine.state.value

            if event is not None and event.kind == "start":
                self.buffer.clear()
                self.correction.reset()
            in_rep = self.machine.state != RepState.HAUT or prev_state != RepState.HAUT
            if in_rep:
                self.buffer.append(t, state, metrics, lm)

            # 8. Évaluation immédiate par les règles (erreurs mémorisées pendant la répétition)
            active, new = self.correction.on_frame(metrics, state, t, self.buffer if in_rep else None)
            messages = [r.message for r in active]
            new_alerts = [a.rule.message for a in new]
            self.session.alert_latencies.extend(a.latency for a in new)

            # Fin de répétition
            if event is not None and event.kind == "rep":
                verdict = self.correction.evaluate_rep(self.buffer, aspect)
                self.session.record_rep(event.t_start, event.t_end, event.min_angle, verdict)
                if verdict.is_good:
                    self._banner = ("Bonne répétition !", True, t)
                else:
                    self._banner = (verdict.messages[0] if verdict.messages else "Répétition incorrecte", False, t)
                if self.on_rep is not None:
                    self.on_rep(self.buffer, event, verdict)
                self.buffer.clear()
            elif event is not None and event.kind == "partial":
                sm = self.exercise.state_machine
                self.session.record_partial(event.t_start, event.t_end, event.min_angle, sm.partial_label)
                self._banner = (sm.partial_message, False, t)
                new_alerts.append(sm.partial_message)
                self.buffer.clear()
            elif event is not None and event.kind == "rejected":
                self.buffer.clear()

        # 9. Enregistrement de l'historique d'angles
        if self.started:
            self.session.log_frame(t, state, {k: metrics.get(k, np.nan) for k in LOGGED_METRICS})

        # 10. Affichage
        image = None
        notice = None
        if self._banner and t - self._banner[2] <= BANNER_DURATION:
            notice = self._banner[:2]
        if self.draw and frame is not None:
            banner = None
            if self._banner and t - self._banner[2] <= BANNER_DURATION:
                banner = self._banner
            framing_msgs = []
            if not self.started:
                framing_msgs = list(framing.messages) if framing and framing.messages else ["Cadrage correct : ne bouge pas..."]
                if self.exercise.camera_view:
                    framing_msgs.append(f"Caméra conseillée : {self.exercise.camera_view}")
            elif lm is None:
                framing_msgs = ["Aucune personne détectée"]
            s = self.session
            image = render(frame, lm, OverlayData(
                exercise=self.exercise.display_name,
                state=state if self.started else "CADRAGE",
                set_index=s.current_set, target_sets=s.target_sets,
                rep_in_set=s.rep_in_set, target_reps=s.target_reps,
                total_reps=s.total_reps, good_reps=s.good_reps,
                metrics=metrics, display_angles=self.exercise.display_angles,
                messages=messages,
                banner=banner[0] if banner else None, banner_good=banner[1] if banner else True,
                framing=framing_msgs, fps=self._fps, hud=self.hud,
            ))

        return FrameResult(image, lm, metrics, state, event, verdict, messages, new_alerts, framing, notice)
