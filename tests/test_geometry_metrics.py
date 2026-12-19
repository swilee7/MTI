import math

import numpy as np
import pytest

from coach.angles.geometry import angle_3pts, inclination_from_vertical, signed_offset_from_line, tilt_from_horizontal
from coach.angles.metrics import compute_metrics, view_of
from synthetic import ASPECT, squat_front, squat_side

nan = np.array([np.nan, np.nan])


def test_angle_right_and_straight():
    assert angle_3pts(np.array([1, 0]), np.array([0, 0]), np.array([0, 1])) == pytest.approx(90)
    assert angle_3pts(np.array([-1, 0]), np.array([0, 0]), np.array([1, 0])) == pytest.approx(180)


def test_angle_nan_and_degenerate():
    assert math.isnan(angle_3pts(nan, np.array([0, 0]), np.array([1, 0])))
    assert math.isnan(angle_3pts(np.array([0, 0]), np.array([0, 0]), np.array([1, 0])))


def test_inclination_and_tilt():
    assert inclination_from_vertical(np.array([0, 1]), np.array([0, 0])) == pytest.approx(0)
    assert inclination_from_vertical(np.array([0, 0]), np.array([1, 0])) == pytest.approx(90)
    assert tilt_from_horizontal(np.array([0, 0]), np.array([1, 1])) == pytest.approx(45)


def test_signed_offset_sign():
    a, b = np.array([0, 0.5]), np.array([1, 0.5])
    assert signed_offset_from_line(np.array([0.5, 0.4]), a, b) == pytest.approx(0.1)   # au-dessus
    assert signed_offset_from_line(np.array([0.5, 0.6]), a, b) == pytest.approx(-0.1)  # en dessous


@pytest.mark.parametrize("knee", [170, 120, 90, 70])
def test_side_squat_knee_angle(knee):
    m = compute_metrics(squat_side(knee, trunk=30), ASPECT)
    assert m["knee"] == pytest.approx(knee, abs=0.5)
    assert m["trunk_inclination"] == pytest.approx(30, abs=0.5)
    assert view_of(m["frontal_ratio"]) == "side"
    assert math.isnan(m["knee_valgus_ratio"])  # non calculé de profil


def test_aspect_ratio_matters():
    lm = squat_side(90)
    assert compute_metrics(lm, ASPECT)["knee"] == pytest.approx(90, abs=0.5)
    assert abs(compute_metrics(lm, 1.0)["knee"] - 90) > 2


def test_front_view_valgus():
    m = compute_metrics(squat_front(valgus_ratio=0.6), ASPECT)
    assert view_of(m["frontal_ratio"]) == "front"
    assert m["knee_valgus_ratio"] == pytest.approx(0.6, abs=0.01)
    assert compute_metrics(squat_front(valgus_ratio=1.0), ASPECT)["knee_valgus_ratio"] == pytest.approx(1.0, abs=0.01)


def test_heel_lift_detected():
    assert compute_metrics(squat_side(100, heel_lift=0.04), ASPECT)["heel_lift"] > 0.05
    assert compute_metrics(squat_side(100), ASPECT)["heel_lift"] < 0.01


def test_low_visibility_gives_nan():
    lm = squat_side(90)
    lm[:, 3] = 0.1
    m = compute_metrics(lm, ASPECT)
    assert math.isnan(m["knee"]) and math.isnan(m["hip"])
