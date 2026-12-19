"""Tests du pipeline ML sur données synthétiques (ne mesurent pas la performance réelle)."""
import numpy as np
import pandas as pd
import pytest

from coach.config import load_exercise
from coach.correction import CorrectionEngine
from coach.ml.classifier import RepClassifier
from coach.ml.features import extract_rep_features, feature_names
from coach.ml.train import split_by_person, train
from coach.state_machine.rep_buffer import RepBuffer
from synthetic import ASPECT, squat_side
from coach.angles.metrics import compute_metrics


def _buffer(trunk):
    buf = RepBuffer()
    for i, knee in enumerate(np.r_[np.linspace(170, 80, 20), np.linspace(80, 170, 20)]):
        lm = squat_side(knee, trunk=trunk)
        buf.append(i / 30, "BAS", compute_metrics(lm, ASPECT), lm)
    return buf


def test_features_have_reference_order():
    ex = load_exercise("squat")
    f = extract_rep_features(_buffer(20), ex, ASPECT)
    assert set(feature_names(ex)) == set(f)
    assert f["knee_min"] == pytest.approx(80, abs=0.5)
    assert f["amplitude"] == pytest.approx(90, abs=1)
    assert f["descent_ratio"] == pytest.approx(0.5, abs=0.05)


def synthetic_dataset(n_persons=10, reps=30, seed=0):
    ex = load_exercise("squat")
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_persons):
        for r in range(reps):
            bad = r % 2
            trunk = rng.normal(50 if bad else 25, 6)
            f = extract_rep_features(_buffer(trunk), ex, ASPECT)
            rows.append({"person_id": f"P{p}", "exercise": "squat", "label": "bad" if bad else "good",
                         "error_type": "trunk_forward" if bad else "", **f})
    return pd.DataFrame(rows)


def test_split_is_by_person():
    groups = np.repeat([f"P{i}" for i in range(10)], 5)
    tr, va, te = split_by_person(groups, np.zeros(len(groups)))
    sets = [set(groups[i]) for i in (tr, va, te)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(tr) + len(va) + len(te) == len(groups)


def test_train_and_predict(tmp_path):
    df = synthetic_dataset()
    info = train(df, "squat", out_dir=tmp_path, report_dir=tmp_path)
    assert info["model_name"] in info["cv"]
    clf = RepClassifier.load(tmp_path / "squat.pkl")
    ex = load_exercise("squat")
    eng = CorrectionEngine(ex, clf)
    assert eng.evaluate_rep(_buffer(55), ASPECT).ml_prob_bad > 0.5
    assert eng.evaluate_rep(_buffer(20), ASPECT).ml_prob_bad < 0.5


def test_train_requires_enough_persons(tmp_path):
    with pytest.raises(ValueError, match="personnes"):
        train(synthetic_dataset(n_persons=3, reps=6), "squat", out_dir=tmp_path, report_dir=tmp_path)
