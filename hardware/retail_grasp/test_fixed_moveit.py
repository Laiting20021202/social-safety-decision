"""Offline contracts for full MoveIt goals, controller ownership and cancellation."""

from collections import deque
import socket
from types import SimpleNamespace as NS
from unittest.mock import Mock

from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory as Follow
import numpy as np
import pytest
from rclpy.action import GoalResponse
from scipy.interpolate import BPoly

from fixed_empty import CLOSED, OPEN, PICK, SHELF, transit
from fixed_moveit import RIGHT, MoveItExecution, check_feedback, execution_parameters, whole_trajectory
from fixed_moveit_guard import Guard, LEASE, fingerprint, send
from native import Native
from route import ARM, CONTROLLER
from tracking import MAX_LEAD, PAUSE_LEAD, TrackingProgress
from trajectory_profile import Profile


def path(returning):
    start = (*([0.] * 7), *(SHELF if returning else PICK), OPEN if returning else CLOSED)
    config = NS(limits=[(-3., 3.)] * 15, right_park=(0.,) * 7)
    return transit(config, start, returning=returning, mode="flow")


@pytest.mark.parametrize("returning", [False, True])
def test_reconstruct_original_spline_from_one_goal(returning):
    leg = path(returning)
    msg = whole_trajectory(leg)
    assert list(msg.joint_names) == list(ARM["right"])
    assert msg.header.stamp.sec == msg.header.stamp.nanosec == 0
    assert len(msg.points) == len(leg.curve.x) > len(leg.knots)
    stamps = [p.time_from_start.sec + p.time_from_start.nanosec * 1.e-9 for p in msg.points]
    np.testing.assert_allclose(stamps, leg.curve.x, rtol=0., atol=5.1e-10)
    curve = BPoly.from_derivatives(stamps, [[p.positions, p.velocities, p.accelerations] for p in msg.points])
    grid = np.linspace(0., leg.duration, 2001)
    for order in range(3):
        np.testing.assert_allclose(curve(grid, nu=order), leg.curve(grid, nu=order)[:, 7:14], atol=1e-8)
    assert not any(msg.points[-1].velocities)


def test_moveit_execution_uses_only_scoped_controller(tmp_path):
    for name in ("native.urdf", "robot.srdf"):
        (tmp_path / name).write_text(name)
    params = execution_parameters(tmp_path)
    assert params["allow_trajectory_execution"] and not params["moveit_manage_controllers"]
    assert params["moveit_simple_controller_manager.controller_names"] == ["checked_right"]
    assert params["moveit_simple_controller_manager.checked_right.joints"] == list(ARM["right"])
    assert params["trajectory_execution.execution_velocity_scaling"] == 1.
    assert params["trajectory_execution.allowed_start_tolerance"] == PAUSE_LEAD


@pytest.fixture
def armed(monkeypatch):
    parent, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with parent, child:
        child.setblocking(False)
        monkeypatch.setattr("fixed_moveit_guard.ActionClient", Mock())
        monkeypatch.setattr("fixed_moveit_guard.ActionServer", Mock())
        clock = NS(now=1.)
        monkeypatch.setattr("fixed_moveit_guard.time.monotonic", lambda: clock.now)
        guard = Guard(None, child, "/scoped", "/right")
        goal = Follow.Goal(trajectory=whole_trajectory(path(False)))
        assert guard.accept(goal) == GoalResponse.REJECT
        send(parent, "arm", "ab"*16, fingerprint(goal.trajectory), clock.now)
        guard.service()
        yield guard, goal, parent, clock


def test_guard_rejects_retiming_tolerance_injection_or_duplicate(armed):
    guard, goal, _, _ = armed
    goal.trajectory.points[1].time_from_start.nanosec += 1
    assert guard.accept(goal) == GoalResponse.REJECT
    goal.trajectory.points[1].time_from_start.nanosec -= 1
    goal.goal_time_tolerance.sec = 1
    assert guard.accept(goal) == GoalResponse.REJECT
    goal.goal_time_tolerance.sec = 0
    assert guard.accept(goal) == GoalResponse.ACCEPT
    assert guard.accept(goal) == GoalResponse.REJECT


@pytest.mark.parametrize("fault", ["late", "pipe", "stop"])
def test_lease_loss_retries_cancel_until_terminal_and_blocks_late_acceptance(armed, fault):
    guard, goal, parent, clock = armed
    handle = guard.handle = Mock()
    if fault == "late":
        clock.now += LEASE + .001
        send(parent, "tick", guard.uid, clock.now)
    elif fault == "pipe":
        parent.close()
    else:
        send(parent, "stop")
    guard.service()
    guard.service()
    handle.cancel_goal_async.assert_called_once_with()
    assert guard.accept(goal) == GoalResponse.REJECT
    clock.now += .11
    guard.service()
    assert handle.cancel_goal_async.call_count == 2
    guard.handle = None
    clock.now += .11
    guard.service()
    assert handle.cancel_goal_async.call_count == 2


def test_owners_allows_only_current_right_arm_uuid():
    uid = bytes(range(16))
    entry = NS(status=GoalStatus.STATUS_EXECUTING, goal_info=NS(goal_id=NS(uuid=uid)))
    node = NS(check_driver=None, ros_only=True, flow_goal=uid, get_name=lambda: "me",
              get_node_names_and_namespaces=lambda: [("me", "/")], get_publishers_info_by_topic=lambda _: [],
              goals={RIGHT: NS(status_list=[entry])})
    Native.owners(node)
    for own, side, status in ((None, RIGHT, 2), (uid[::-1], RIGHT, 2), (uid, CONTROLLER["left"], 2), (uid, RIGHT, 3)):
        node.flow_goal, node.goals, entry.status = own, {side: NS(status_list=[entry])}, status
        with pytest.raises(RuntimeError, match="existing trajectory action"):
            Native.owners(node)


def test_tracking_gate_rejects_missing_samples_and_hard_lead():
    state = NS(joint_names=ARM["right"], header=NS(stamp=NS(sec=1, nanosec=0)),
               feedback=NS(positions=[0.]*7), reference=NS(positions=[0.]*7))
    node = NS(controller_states={RIGHT: deque([(None, state)])}, stage="carry",
              get_clock=lambda: NS(now=lambda: NS(nanoseconds=10**9)))
    check_feedback(node, TrackingProgress())
    state.reference.positions[1] = MAX_LEAD
    with pytest.raises(RuntimeError, match="lag"):
        check_feedback(node, TrackingProgress())
    state.reference.positions[1] = float("nan")
    with pytest.raises(RuntimeError, match="invalid"):
        check_feedback(node, TrackingProgress())


def test_interrupt_requests_stop_before_clearing_the_command_identity():
    node = NS(ready=Mock(), direct_endpoint=Mock(), get_publishers_info_by_topic=Mock())
    executor = MoveItExecution(node, ".")
    executor.run_goal = Mock(side_effect=KeyboardInterrupt)
    stopped = []
    executor.stop = lambda: stopped.append((node.flow_goal, bytes.fromhex(executor.uid)))
    with pytest.raises(KeyboardInterrupt):
        executor.execute(Mock(), Profile([0.]*15, [[.01]*15]), transit=True)
    assert len(stopped) == 1 and stopped[0][0] == stopped[0][1]
    assert executor.uid is None and node.flow_goal is None
