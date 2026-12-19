import math

import numpy as np

from coach.config import StateMachineConfig
from coach.state_machine.machine import RepState, RepStateMachine
from synthetic import rep_angles

CFG = StateMachineConfig(up=160, down=90, rise=100, hysteresis=5, min_rep_duration=0.6, min_partial_drop=25)


def run(seq, cfg=CFG):
    sm = RepStateMachine(cfg)
    events = [e for t, a in seq if (e := sm.update(a, t)) is not None]
    return sm, events


def test_counts_full_reps():
    sm, events = run(rep_angles(5))
    assert sm.count == 5
    assert [e.kind for e in events if e.kind != "start"] == ["rep"] * 5
    assert sm.state == RepState.HAUT


def test_half_rep_not_counted():
    sm, events = run(rep_angles(1, bottom=120) + [(t + 10, a) for t, a in rep_angles(1)])
    assert sm.count == 1
    assert [e.kind for e in events if e.kind != "start"] == ["partial", "rep"]


def test_small_wobble_ignored():
    seq = [(i / 30, 162 + 4 * math.sin(i)) for i in range(300)]
    sm, events = run(seq)
    assert sm.count == 0
    assert not [e for e in events if e.kind == "partial"]


def test_noise_does_not_double_count():
    rng = np.random.default_rng(0)
    seq = [(t, a + rng.normal(0, 3)) for t, a in rep_angles(10)]
    # bruit appliqué puis lissage comme dans le pipeline
    from coach.pose.smoothing import MetricSmoother

    sm_f = MetricSmoother(5)
    seq = [(t, sm_f({"a": a})["a"]) for t, a in seq]
    sm, _ = run(seq)
    assert sm.count == 10


def test_too_fast_rep_rejected():
    sm, events = run(rep_angles(1, rep_s=0.3))
    assert sm.count == 0
    assert any(e.kind == "rejected" for e in events)


def test_nan_gap_resets_after_timeout():
    sm = RepStateMachine(CFG)
    sm.update(170, 0.0)
    sm.update(120, 0.5)
    assert sm.state == RepState.DESCENTE
    sm.update(float("nan"), 1.0)
    assert sm.state == RepState.DESCENTE
    sm.update(float("nan"), 3.0)
    assert sm.state == RepState.HAUT


def test_rebound_at_bottom_counts_once():
    seq = [(0, 170), (0.3, 150), (0.6, 85), (0.9, 105), (1.0, 85), (1.3, 110), (1.6, 170)]
    sm, _ = run(seq)
    assert sm.count == 1
