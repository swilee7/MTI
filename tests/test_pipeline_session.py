import numpy as np
import pytest

from coach.config import load_exercise
from coach.correction import RepVerdict
from coach.pipeline import CoachPipeline
from coach.report import write_report
from coach.session import SessionManager
from coach.ui.overlay import OverlayData, render
from synthetic import ASPECT, rep_angles, squat_side


def run_squats(n, trunk=20.0, bottom=80.0, sets=3, reps=12):
    ex = load_exercise("squat")
    session = SessionManager(ex.name, sets, reps)
    pipe = CoachPipeline(ex, session, draw=False)
    for t, knee in rep_angles(n, bottom=bottom):
        pipe.process_landmarks(squat_side(knee, trunk=trunk if knee < 150 else 10), t, ASPECT)
    return session


def test_pipeline_counts_good_squats():
    s = run_squats(3)
    assert s.total_reps == 3
    assert s.good_reps == 3
    assert s.summary()["frequent_errors"] == []


def test_pipeline_flags_forward_lean():
    s = run_squats(2, trunk=60)
    assert s.total_reps == 2
    assert s.good_reps == 0
    assert s.reps[0].errors == ["Buste trop penché"]
    assert s.alert_latencies and max(s.alert_latencies) <= 0.5


def test_pipeline_partial_squat():
    s = run_squats(2, bottom=120)
    assert s.total_reps == 0
    assert len(s.partials) == 2
    assert s.summary()["frequent_errors"] == [("Descente insuffisante", 2)]


def test_no_person_does_not_crash():
    ex = load_exercise("squat")
    pipe = CoachPipeline(ex, draw=True)
    frame = np.zeros((480, 640, 3), np.uint8)
    res = pipe.process_landmarks(None, 0.0, ASPECT, frame)
    assert res.image.shape == frame.shape


def test_framing_gate_in_live_mode():
    ex = load_exercise("squat")
    pipe = CoachPipeline(ex, require_framing=True, draw=False)
    frame = np.full((480, 640, 3), 128, np.uint8)
    for i in range(40):
        pipe.process_landmarks(squat_side(175), i / 30, ASPECT, frame)
    assert pipe.started


def test_session_sets_and_score():
    s = SessionManager("squat", target_sets=2, target_reps=2)
    good, bad = RepVerdict(True), RepVerdict(False, errors=["X"])
    for i, v in enumerate([good, bad, good, good]):
        s.record_rep(i, i + 1, 85, v)
    assert [r.set_index for r in s.reps] == [1, 1, 2, 2]
    assert s.objective_reached
    summ = s.summary()
    assert summ["good_rate"] == 0.75
    assert summ["score"] == round(100 * (0.7 * 0.75 + 0.3))
    assert summ["frequent_errors"] == [("X", 1)]


def test_report_files(tmp_path):
    s = run_squats(2)
    write_report(s, tmp_path, "Squat", "knee")
    for name in ("reps.csv", "frames.csv", "summary.json", "report.md", "angles.png"):
        assert (tmp_path / name).exists(), name
    assert "avis médical" in (tmp_path / "report.md").read_text(encoding="utf-8")


def test_overlay_renders_accents():
    img = np.zeros((480, 640, 3), np.uint8)
    out = render(img, squat_side(90), OverlayData(
        exercise="Squat", state="DESCENTE", set_index=1, target_sets=3, rep_in_set=2, target_reps=12,
        total_reps=2, good_reps=1, metrics={"knee": 90.0}, display_angles=("knee",),
        messages=["Pousse les genoux vers l'extérieur"],
    ))
    assert out.shape == img.shape and out.any()
