"""Exercices où l'angle augmente pendant l'effort (abductions, extension de l'épaule)."""
import math

import numpy as np
import pytest

from coach.angles.metrics import compute_metrics
from coach.config import load_exercise, parse_exercise
from coach.ml.features import feature_names
from coach.pipeline import CoachPipeline
from coach.session import SessionManager
from synthetic import ASPECT, arm_back_side, raise_front


def play(name, pose, rest, peak, n=3, fps=30):
    ex, reps = load_exercise(name), []
    s = SessionManager(name)
    pipe = CoachPipeline(ex, s, draw=False, on_rep=lambda b, e, v: reps.append((e, v)))
    for i in range(int(n * 3 * fps)):
        phase = (i / fps) % 3
        k = max(0.0, math.sin(math.pi * (phase - 0.5) / 2)) if 0.5 <= phase <= 2.5 else 0.0
        pipe.process_landmarks(pose(rest + (peak - rest) * k), i / fps, ASPECT)
    return s, reps


@pytest.mark.parametrize("side", ["left", "right"])
def test_arm_abduction_counts_both_sides(side):
    s, reps = play("arm_abduction", lambda a: raise_front(arm=a, side=side), 20, 150)
    assert (s.total_reps, s.good_reps, len(s.partials)) == (3, 3, 0)
    assert reps[0][0].min_angle > 140  # angle réel au point haut, pas l'angle de repos


def test_arm_abduction_errors():
    s, _ = play("arm_abduction", lambda a: raise_front(arm=a, bend=100), 20, 150)
    assert s.good_reps == 0 and "Bras plié" in s.reps[0].errors
    s, _ = play("arm_abduction", lambda a: raise_front(arm=a), 20, 80)
    assert s.total_reps == 0 and len(s.partials) == 3


@pytest.mark.parametrize("side", ["left", "right"])
def test_leg_abduction_counts_both_sides(side):
    s, _ = play("leg_abduction", lambda a: raise_front(leg=a, side=side), 4, 42)
    assert (s.total_reps, s.good_reps) == (3, 3)


@pytest.mark.parametrize("facing", [1, -1])
def test_shoulder_extension(facing):
    m = compute_metrics(arm_back_side(40, facing=facing), ASPECT)
    assert m["arm_extension"] == pytest.approx(40, abs=1)
    assert compute_metrics(arm_back_side(-30, facing=facing), ASPECT)["arm_extension"] == pytest.approx(-30, abs=1)
    s, _ = play("shoulder_extension", lambda a: arm_back_side(a, facing=facing), 0, 50)
    assert (s.total_reps, s.good_reps) == (3, 3)
    s, _ = play("shoulder_extension", lambda a: arm_back_side(a, trunk=35, facing=facing), 0, 50)
    assert s.good_reps == 0 and "Buste penché" in s.reps[0].errors


def test_side_independent_features():
    ex, feats = load_exercise("arm_abduction"), []
    for side in ("left", "right"):
        pipe = CoachPipeline(ex, draw=False, on_rep=lambda b, e, v: feats.append(v.features))
        for i in range(90):
            pipe.process_landmarks(raise_front(arm=20 + 130 * math.sin(math.pi * i / 89), side=side), i / 30, ASPECT)
    assert list(feats[0]) == feature_names(ex)
    np.testing.assert_allclose(list(feats[0].values()), list(feats[1].values()), atol=1e-6)


def test_direction_is_validated():
    base = {"name": "x", "primary_metric": "arm_raise"}
    with pytest.raises(ValueError, match="up < rise < down"):
        parse_exercise({**base, "state_machine": {"direction": "increase", "up": 160, "down": 90, "rise": 100}})
    with pytest.raises(ValueError, match="direction"):
        parse_exercise({**base, "state_machine": {"direction": "haut", "up": 160, "down": 90, "rise": 100}})
