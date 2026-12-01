import math

import pytest

from gymform.exercises import EXERCISES, BicepCurl, PushUp, form_score
from gymform.geometry import angle_from_vertical, joint_angle
from gymform.pose import Keypoint, Pose


def kp(x, y, s=1.0):
    return Keypoint(x, y, s)


# ---------------- geometry ----------------

def test_right_angle():
    assert joint_angle(kp(0, 0), kp(0, 10), kp(10, 10)) == pytest.approx(90)


def test_straight_line():
    assert joint_angle(kp(0, 0), kp(0, 10), kp(0, 20)) == pytest.approx(180)


def test_vertical_lean():
    assert angle_from_vertical(kp(0, 0), kp(0, 10)) == pytest.approx(0)
    assert angle_from_vertical(kp(10, 0), kp(0, 10)) == pytest.approx(45)


# ---------------- rep state machine ----------------

def run(ex, angles):
    for a in angles:
        ex.step(a, [])
    return ex


def full_rep(top=175, bottom=80, n=10):
    down = [top - (top - bottom) * i / n for i in range(n + 1)]
    return down + down[::-1]


def test_counts_full_reps():
    ex = run(PushUp(), full_rep() * 3)
    assert ex.reps == 3 and ex.good_reps == 3


def test_half_rep_not_counted():
    ex = run(PushUp(), full_rep(bottom=120))  # never below 90 deg
    assert ex.reps == 0
    assert ex.last_rep_faults == ["not full range"]


def test_jitter_does_not_count():
    jitter = [90 + 3 * math.sin(i) for i in range(200)]  # hovering near down threshold
    ex = run(PushUp(), [175] + jitter)
    assert ex.reps == 0


def test_faults_mark_rep_bad():
    ex = PushUp()
    for i, a in enumerate(full_rep()):
        ex.step(a, ["hips sagging"] if i == 10 else [])
    assert ex.reps == 1 and ex.good_reps == 0
    assert ex.last_rep_faults == ["hips sagging"]


# ---------------- form rules through update() ----------------

def side_pose(**pts):
    return Pose({f"left_{k}": kp(*v) for k, v in pts.items()})


def test_pushup_sagging_hips():
    pose = side_pose(shoulder=(100, 100), elbow=(100, 150), wrist=(100, 200),
                     hip=(250, 160), knee=(325, 130), ankle=(400, 110))
    r = PushUp().update(pose)
    assert "hips sagging" in r.faults


def test_pushup_straight_body_ok():
    pose = side_pose(shoulder=(100, 100), elbow=(100, 150), wrist=(100, 200),
                     hip=(250, 105), knee=(325, 108), ankle=(400, 110))
    assert PushUp().update(pose).faults == []


def test_curl_elbow_drift():
    pose = side_pose(shoulder=(100, 100), elbow=(160, 150), wrist=(200, 100),
                     hip=(100, 250), knee=(100, 350), ankle=(100, 450))
    assert "elbow drifting" in BicepCurl().update(pose).faults


def test_untracked_when_joints_missing():
    r = PushUp().update(Pose({}))
    assert r.tracking is False


def test_squat_removed():
    assert list(EXERCISES) == ["pushup", "curl"]


# ---------------- form percentage ----------------

@pytest.mark.parametrize("angle, percent", [(180, 100), (170, 100), (155, 50), (140, 0), (100, 0)])
def test_form_score_maps_body_angle_to_percent(angle, percent):
    assert form_score(angle) == pytest.approx(percent)


def plank(hip_y=100, **extra):
    pts = dict(shoulder=(100, 100), elbow=(100, 150), wrist=(100, 200), hip=(250, hip_y))
    pts.update(extra)
    return side_pose(**pts)


def test_pushup_result_has_score():
    r = PushUp().update(plank(knee=(325, 100), ankle=(400, 100)))
    assert r.score == pytest.approx(100)


def test_knee_used_when_ankle_missing():
    r = PushUp().update(plank(hip_y=160, knee=(400, 100)))
    assert r.score == 0 and "hips sagging" in r.faults


def test_knee_used_when_ankle_outside_frame():
    pose = plank(knee=(325, 100), ankle=(700, 300))
    pose.size = (500, 400)
    assert PushUp().update(pose).score == pytest.approx(100)


def test_no_score_without_leg_joints():
    r = PushUp().update(plank())
    assert r.score is None and r.faults == []


def test_upright_torso_is_not_scored_or_counted():
    ex = PushUp()
    kneeling = side_pose(shoulder=(100, 100), elbow=(100, 150), wrist=(150, 150),
                         hip=(110, 250), knee=(200, 300), ankle=(100, 320))
    r = ex.update(kneeling)
    assert r.in_position is False and r.score is None and r.faults == []


def test_leaving_position_abandons_rep():
    ex = PushUp()
    ex.step(175, [])
    ex.step(70, [])  # at the bottom
    ex.update(side_pose(shoulder=(100, 100), elbow=(100, 150), wrist=(100, 200), hip=(100, 250)))
    ex.step(175, [])
    assert ex.reps == 0


def test_offscreen_legs_scored_but_flagged_as_estimate():
    pose = plank(knee=(600, 100), ankle=(700, 100))
    pose.size = (500, 400)
    r = PushUp().update(pose)
    assert r.score == pytest.approx(100) and r.estimated is True


def test_visible_legs_not_flagged_as_estimate():
    pose = plank(knee=(325, 100), ankle=(400, 100))
    pose.size = (500, 400)
    assert PushUp().update(pose).estimated is False
