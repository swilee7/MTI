import numpy as np
import pytest

from coach.config import list_exercises, load_exercise, parse_exercise
from coach.rules.engine import RuleEngine
from coach.state_machine.rep_buffer import RepBuffer

BASE = {
    "name": "test",
    "primary_metric": "knee",
    "state_machine": {"up": 160, "down": 90, "rise": 100},
}


def test_v1_covers_three_exercises():
    names = list_exercises()
    assert {"squat", "pushup", "lunge"} <= set(names)
    for n in names:
        ex = load_exercise(n)
        assert ex.rules, n


def test_unknown_metric_rejected():
    with pytest.raises(ValueError, match="métrique inconnue"):
        parse_exercise({**BASE, "primary_metric": "nope"})


def test_thresholds_order_checked():
    with pytest.raises(ValueError, match="down < rise < up"):
        parse_exercise({**BASE, "state_machine": {"up": 90, "down": 160, "rise": 100}})


def test_agg_only_for_rep_scope():
    rule = {"id": "r", "message": "m", "when": [{"metric": "knee", "op": "<", "value": 1, "agg": "min"}]}
    with pytest.raises(ValueError, match="agg"):
        parse_exercise({**BASE, "rules": [rule]})


def _engine(**rule_kw):
    rule = {"id": "r", "label": "L", "message": "M", "when": [{"metric": "trunk_inclination", "op": ">", "value": 45}], **rule_kw}
    return RuleEngine(parse_exercise({**BASE, "rules": [rule]}).rules)


def test_frame_rule_debounce():
    eng = _engine(min_frames=3)
    bad = {"trunk_inclination": 60.0, "frontal_ratio": 0.1}
    results = [eng.evaluate_frame(bad, "BAS", i / 30) for i in range(4)]
    assert [len(a) for a, _ in results] == [0, 0, 1, 1]
    assert [len(n) for _, n in results] == [0, 0, 1, 0]  # une seule nouvelle alerte
    assert results[2][1][0].latency == pytest.approx(2 / 30)


def test_frame_rule_respects_state_and_view():
    eng = _engine(min_frames=1, states=["BAS"], view="side")
    assert eng.evaluate_frame({"trunk_inclination": 60.0, "frontal_ratio": 0.1}, "HAUT", 0)[0] == []
    assert eng.evaluate_frame({"trunk_inclination": 60.0, "frontal_ratio": 0.9}, "BAS", 0)[0] == []
    assert len(eng.evaluate_frame({"trunk_inclination": 60.0, "frontal_ratio": 0.1}, "BAS", 0)[0]) == 1


def test_nan_metric_never_violates():
    eng = _engine(min_frames=1)
    assert eng.evaluate_frame({"trunk_inclination": float("nan")}, "BAS", 0)[0] == []


def test_rep_rule_aggregate():
    rule = {"id": "deep", "message": "M", "scope": "rep", "states": ["BAS"],
            "when": [{"metric": "knee", "agg": "min", "op": "<", "value": 70}]}
    eng = RuleEngine(parse_exercise({**BASE, "rules": [rule]}).rules)
    buf = RepBuffer()
    for t, (s, k) in enumerate([("DESCENTE", 50), ("BAS", 85), ("BAS", 80), ("REMONTEE", 95)]):
        buf.append(t, s, {"knee": k}, np.zeros((33, 4)))
    assert eng.evaluate_rep(buf) == []  # 50° hors de l'état BAS : ignoré
    buf.append(5, "BAS", {"knee": 65}, np.zeros((33, 4)))
    assert [r.id for r in eng.evaluate_rep(buf)] == ["deep"]
