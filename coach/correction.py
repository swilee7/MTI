"""Moteur de correction : règles + classifieur (section 9.5, « Décision »).

Une répétition est jugée mauvaise si une règle critique est violée ou si le
classifieur la classe mauvaise. Sans modèle entraîné, seules les règles
décident.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from coach.config import ExerciseConfig, RuleConfig
from coach.ml.classifier import RepClassifier
from coach.ml.features import extract_rep_features
from coach.rules.engine import Activation, RuleEngine
from coach.state_machine.rep_buffer import RepBuffer


@dataclass
class RepVerdict:
    is_good: bool
    errors: list[str] = field(default_factory=list)      # libellés des erreurs critiques
    warnings: list[str] = field(default_factory=list)    # règles non critiques
    messages: list[str] = field(default_factory=list)    # conseils à afficher
    ml_prob_bad: float | None = None
    ml_error_type: str | None = None
    features: dict[str, float] = field(default_factory=dict)


class CorrectionEngine:
    def __init__(self, exercise: ExerciseConfig, classifier: RepClassifier | None = None):
        self.exercise = exercise
        self.rules = RuleEngine(exercise.rules)
        self.classifier = classifier
        self._by_id = {r.id: r for r in exercise.rules}

    def reset(self) -> None:
        self.rules.reset()

    def on_frame(self, metrics: dict[str, float], state: str, t: float, buf: RepBuffer | None = None) -> tuple[list[RuleConfig], list[Activation]]:
        active, new = self.rules.evaluate_frame(metrics, state, t)
        if buf is not None:
            for r in active:
                buf.rule_hits[r.id] = buf.rule_hits.get(r.id, 0) + 1
        return active, new

    def evaluate_rep(self, buf: RepBuffer, aspect: float = 4 / 3) -> RepVerdict:
        violated = [self._by_id[rid] for rid in buf.rule_hits] + self.rules.evaluate_rep(buf)
        critical = [r for r in violated if r.critical]
        minor = [r for r in violated if not r.critical]
        feats = extract_rep_features(buf, self.exercise, aspect)

        prob, err_type, ml_bad = None, None, False
        if self.classifier is not None:
            pred = self.classifier.predict(feats)
            prob, err_type, ml_bad = pred.prob_bad, pred.error_type, pred.is_bad

        errors = [r.label for r in critical]
        messages = [r.message for r in critical + minor]
        if ml_bad and not critical:
            errors.append(f"Exécution jugée incorrecte (ML{' : ' + err_type if err_type else ''})")
            messages.append("Exécution à améliorer : ralentis et contrôle le mouvement")
        return RepVerdict(
            is_good=not critical and not ml_bad,
            errors=errors,
            warnings=[r.label for r in minor],
            messages=messages,
            ml_prob_bad=prob,
            ml_error_type=err_type,
            features=feats,
        )
