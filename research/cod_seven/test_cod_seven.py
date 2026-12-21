"""No ROS node. Exercise actual Humble action messages against synthetic feedback."""

import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
from builtin_interfaces.msg import Duration
from rclpy.serialization import serialize_message

import cod_motion
from plan import Robot
from prepare import PLAN_SHA, digest, stage


def duration(t):
    sec, nanosec = divmod(round(t * 1e9), 10**9)
    return Duration(sec=sec, nanosec=nanosec)


CYCLE = NS(
    RIGHT=[f"openarm_right_joint{i}" for i in range(1, 8)],
    GoalStatus=NS(STATUS_ABORTED=6),
    duration=duration,
    PATH_JOINT_ERROR=0.15,
    END_JOINT_ERROR=0.08,
    ARM_ACTION="arm",
    GRIP_ACTION="hand",
    OPEN=0.040,
    FINGER_INDEX=14,
    CLOSED=0.0,
    CLOSE_TOLERANCE=0.002,
    gripper_at=lambda w, target: (
        0.036 <= w <= 0.044 if target == 0.04 else abs(w - target) < 0.002
    ),
)
CONTACT = NS(status=6, result=NS(stalled=True, reached_goal=False))


@pytest.fixture(scope="module")
def profile():
    if "COD_PROFILE" not in os.environ:
        pytest.skip("Prepare a verified copy and set COD_PROFILE to run site checks")
    root = Path(os.environ["COD_PROFILE"])
    assert digest(root / "cod_plan.json") == PLAN_SHA
    spec = importlib.util.spec_from_file_location(
        "candidate", root / "robot/cod_motion.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert all(
        digest(root / key) == value
        for key, value in json.loads((root / "cod_manifest.json").read_text()).items()
    )
    return module, module.load_segments(), Robot(root)


def test_different_route_not_staged(tmp_path):
    data = tmp_path / "other.json"
    data.write_text("{}")
    with pytest.raises(ValueError, match="validated"):
        stage(tmp_path / "source", data, tmp_path / "copy")
    assert not (tmp_path / "copy").exists()


@pytest.mark.parametrize("finger", [0.00057, 0.002, 0.008, 0.040, np.nan])
def test_empty_or_unexpected_grip(finger):
    with pytest.raises(RuntimeError):
        cod_motion.confirm_grip(CYCLE, CONTACT, 0.04, finger)


def test_success_without_contact():
    reply = NS(status=4, result=NS(stalled=False, reached_goal=True))
    with pytest.raises(RuntimeError):
        cod_motion.confirm_grip(CYCLE, reply, 0.04, 0.004)


def test_joint_splice(profile):
    adapter, parts, _ = profile
    for _, k in parts:
        measured = k[0, 1:8]
        assert len(adapter.join_knots(k, measured)) == len(k)
        joined = adapter.join_knots(k, measured + 0.003)
        assert len(joined) == len(k) + 1 and 0.15 <= joined[1, 0] < 0.3
        with pytest.raises(RuntimeError):
            adapter.join_knots(k, measured + 0.07)


def test_sag_prevents_release(profile):
    adapter, parts, robot = profile
    target = dict(parts)["SEAT"][-1, 1:8]
    point, rot = robot.pose(target)
    node = NS(pose=lambda q: (point, rot))
    for sag in (0.0045, 0.015):
        with (
            patch.object(
                node, "pose", side_effect=[(point - [0.0, 0.0, sag], rot), (point, rot)]
            ),
            pytest.raises(RuntimeError),
        ):
            adapter.endpoint(node, "RELEASE", target, target)


@pytest.mark.parametrize(
    "fault", [None, "empty", "witness", "collision", "drift", "stuck"]
)
def test_action_sequence(profile, fault):
    adapter, parts, robot = profile
    state = np.r_[parts[0][1][0, 1:8], np.zeros(7), 0.039, 0.0]
    phases = []

    def check(rows):
        checked = list(rows)
        assert len(checked) >= 100
        if fault == "collision":
            raise RuntimeError("collision")
        if fault == "drift":
            state[1] += 0.008

    node = NS(
        arm=object(),
        hand=object(),
        pose=robot.pose,
        joints=[state],
        bounds=np.stack([robot.lo, robot.hi], axis=1),
        still=lambda **kw: state.copy(),
        check_collisions=check,
        sweep_gripper=lambda q: None,
    )

    def dispatch(client, goal, action, timeout, *, phase, grip, **kwargs):
        assert serialize_message(goal)
        if fault == "witness" and phase == "RISE":
            raise RuntimeError("No witnessed lift")
        phases.append(phase)
        if client is node.arm:
            path = goal.trajectory
            assert path.joint_names == CYCLE.RIGHT
            stamps = [
                p.time_from_start.sec * 10**9 + p.time_from_start.nanosec
                for p in path.points
            ]
            assert stamps[0] == 0 and np.all(np.diff(stamps) > 0)
            assert np.allclose(path.points[0].positions, state[:7])
            state[:7] = path.points[-1].positions
        elif phase == "CLOSE":
            assert goal.command.position == 0.0
            state[14] = 0.00057 if fault == "empty" else 0.004
            return CONTACT
        else:
            assert phase == "RELEASE" and goal.command.position == 0.040
            if fault != "stuck":
                state[14] = 0.039

    def run():
        adapter.execute(CYCLE, node, parts, dispatch, lambda **kw: None)

    if not fault:
        run()
        assert phases == [
            "APPROACH",
            "CLOSE",
            "TEST_LIFT",
            "RISE",
            "OUT",
            "SEAT",
            "RELEASE",
            "RETURN",
        ]
        assert np.allclose(state[:7], parts[0][1][0, 1:8])
    else:
        with pytest.raises(RuntimeError):
            run()
        assert (phases[-1] if phases else None) == {
            "empty": "CLOSE",
            "witness": "TEST_LIFT",
            "stuck": "RELEASE",
            "collision": None,
            "drift": None,
        }[fault]
