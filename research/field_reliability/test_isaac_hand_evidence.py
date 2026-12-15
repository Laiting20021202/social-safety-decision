"""Regression cases for a green hand lamp while arm targets are held."""

import numpy as np
import pytest

from isaac_hand_evidence import (
    arm_progress, green_motion_at, motion_at, motion_events, stopped_at, video_status,
)
from run_isaac_hand_trials import demo_ready


T = 1_000_000_000


def stream(distance, joint=9):
    stamps = np.arange(T - 200_000_000, T + 1, 10_000_000)
    q = np.zeros((len(stamps), 14))
    q[:, joint] = np.linspace(0., distance, len(q))
    return stamps, q


def green(target, measured, state="issued", stop=False):
    return green_motion_at([T], [(T, .03146)], [(T - 30, stop)], [(T - 10, True)],
                           streams=(target, measured), events=([T - 20], [state]))


def test_one_velocity_spike_does_not_certify_progress():
    assert not green(stream(0.), stream(.000051))
    assert not green(stream(0.), stream(.01))
    assert not green(stream(.01), stream(-.01))
    assert not green(stream(.01), stream(.01, joint=10))
    assert not green(stream(.01, joint=3), stream(.01, joint=3))
    assert not green(stream(.01), stream(.01), stop=True)
    assert green(stream(.01), stream(.009)) == {T: .03146}


def test_missing_or_gapped_feedback_is_not_a_pose_hold():
    stamps, poses = stream(.01)
    for selection in (slice(0), slice(0, -5), slice(6, None), slice(None, None, 5)):
        assert arm_progress((stream(.01), (stamps[selection], poses[selection])), T) is None
    assert video_status("carry_to_shelf", False, False, "issued", None, False)[0] == "NO MOTION DATA"
    assert stopped_at([(T, .0), (T + 40_000_000, np.nan), (T + 80_000_000, .0),
                       (T + 110_000_000, .0)], T, T*2) is None


@pytest.mark.parametrize("state,label", [
    ("tracking_hold", "TRACKING HOLD"), ("rgb_hold", "RGB HOLD"),
    ("rechecking", "ROUTE RECHECK"), ("planning", "MOVEIT PLANNING"),
])
def test_waits_override_residual_motion_but_not_a_hand_stop(state, label):
    assert not green(stream(.01), stream(.009), state=state)
    assert video_status("carry_to_shelf", False, False, state, True, False)[0] == label
    assert video_status("carry_to_shelf", True, False, state, True, False)[0] == "HAND STOP / BRAKING"
    assert video_status("carry_to_shelf", True, True, state, False, False)[0] == "HAND STOP / HELD"


def test_historical_hold_and_new_send_boundary():
    history = [dict(time=t, event=e) for t, e in (
        (54.437, "tracking_catch_up"), (54.721, "hand_image_gap_hold"),
        (68.815, "hand_route_recheck"), (69.988, "active_path"))]
    timeline = motion_events(history)
    assert motion_at(timeline, 58_400_000_000) == "rgb_hold"
    assert motion_at(timeline, 69*T) == "rechecking"
    assert motion_at(timeline, 70*T) == "issued"
    timeline = motion_events([dict(time=1., event="motion_state", state="rechecking"),
                              dict(time=2., event="active_path"),
                              dict(time=3., event="motion_state", state="issued")])
    assert motion_at(timeline, 2*T) == "rechecking"
    assert motion_at(timeline, 3*T) == "issued"


def test_demo_selection_requires_both_cases_and_rejects_an_interrupted_example(tmp_path):
    folder = tmp_path / "sample" / "evidence"
    folder.mkdir(parents=True)
    row = dict(id="sample", video=True, completed=True, endpoint_passed=True, condition="outside",
               localized_3d_green_with_motion=1, dual_rgb_positive_packets=1, hand_stop_assertions=0,
               interrupted_during_visit=False)
    (folder / "rviz.mp4").write_bytes(b"rviz")
    assert not demo_ready(row, tmp_path, "outside")
    for view in ("overview", "shoulder"):
        image = folder / "isaac-grasp-test" / view / "frame.jpg"
        image.parent.mkdir(parents=True)
        image.touch()
    assert demo_ready(row, tmp_path, "outside")
    assert not demo_ready(row, tmp_path, "inside")
    assert not demo_ready(dict(row, interrupted_during_visit=True), tmp_path, "outside")
    assert not demo_ready(dict(row, hand_stop_assertions=1), tmp_path, "outside")
    inside = dict(row, condition="inside", geometric_stop=True, settled_ns=T, hand_stop_assertions=1)
    assert demo_ready(inside, tmp_path, "inside")
    assert not demo_ready(dict(inside, geometric_stop=False), tmp_path, "inside")
    assert not demo_ready(dict(inside, contacts=[["hand", "pouch"]]), tmp_path, "inside")
