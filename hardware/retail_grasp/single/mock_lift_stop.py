"""Network-isolated left JTC test. Inject a known box, never a live camera verdict."""

import json
import time
from types import SimpleNamespace

import numpy as np

from active.sweep import RouteSweep
from active.vision import Projection
from kinematics import Model
from route import JOINTS


def challenge(node, controller, msg, initial, xml, req, latest, duration):
    import rclpy
    from action_msgs.msg import GoalStatus
    from control_msgs.action import FollowJointTrajectory
    from rclpy.action import ActionClient

    model = Model(xml)
    project = Projection(SimpleNamespace(xml=xml, model=model), req)
    rest = np.array([initial[n] for n in JOINTS])
    goal = np.array(msg.points[-1].positions)
    samples = max(2, int(np.ceil(np.linalg.norm(goal - rest[:7], 1) / 0.01)) + 1)
    points = np.tile(rest, (samples, 1))
    points[:, :7] = np.linspace(rest[:7], goal, samples)
    sweep = RouteSweep(project, req["chest"], points, False)
    start_only = RouteSweep(project, req["chest"], [rest], False)
    outside = [[950, 950, 950, 990, 990, 990]]
    frames = model.frames({**initial, **dict(zip(JOINTS, points[-1]))})
    hand = np.linalg.solve(frames["openarm_body_link0"], frames["openarm_left_hand"])
    center = np.rint(1000 * hand[:3, 3]).astype(int)
    obstacle = [np.r_[center - 20, center + 20].tolist()]
    if sweep.metric_hit(outside, rest) or start_only.metric_hit(obstacle, rest):
        raise ValueError("Challenge needs a distinct obstacle ahead of the arm")
    client = ActionClient(
        node, FollowJointTrajectory, "/" + controller + "/follow_joint_trajectory"
    )

    def result(future):
        rclpy.spin_until_future_complete(node, future, timeout_sec=3.0)
        if not future.done():
            raise RuntimeError("Mock controller timeout")
        return future.result()

    def measured():
        return np.array([latest.get(name, initial[name]) for name in JOINTS])

    if not client.wait_for_server(timeout_sec=4.0):
        raise RuntimeError("Missing isolated JTC action")
    handle = result(client.send_goal_async(FollowJointTrajectory.Goal(trajectory=msg)))
    if not handle.accepted:
        raise RuntimeError("Mock JTC refused lift")
    begin = time.monotonic()
    while np.max(np.abs(measured() - rest)) < 0.03:
        rclpy.spin_once(node, timeout_sec=0.02)
        if time.monotonic() - begin > duration:
            raise RuntimeError("No measured motion before injection")
    q = measured()
    if start_only.metric_hit(obstacle, q) or sweep.metric_hit(outside, q):
        raise ValueError("Expected an unobstructed current pose and outside control")
    hit = sweep.metric_hit(obstacle, q)
    if not hit or hit["measured"]:
        raise ValueError("Future obstruction missed")
    cancel = result(handle.cancel_goal_async())
    if (
        not cancel.goals_canceling
        or result(handle.get_result_async()).status != GoalStatus.STATUS_CANCELED
    ):
        raise RuntimeError("Cancellation not confirmed")
    after = []
    stamps = set()
    end = time.monotonic() + 1.0
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.025)
        if end - time.monotonic() < 0.65:
            after.append(measured())
            stamps.add(latest["stamp_ns"])
    if len(stamps) < 10 or not np.isfinite(after).all():
        raise RuntimeError("No fresh stationary evidence")
    span = float(np.ptp(after, axis=0).max())
    remaining = float(np.max(np.abs(goal - after[-1][:7])))
    if span > 1e-4 or remaining < 0.03:
        raise RuntimeError("Mock did not hold before the goal")
    print(
        "LEFT_MOCK_STOP",
        json.dumps(
            {
                "motion_authority": False,
                "synthetic_obstacle_mm": obstacle,
                "hit": hit,
                "outside_clear": True,
                "action": "CANCELED",
                "feedback_samples": len(stamps),
                "max_hold_span_rad": span,
                "remaining_rad": remaining,
            }
        ),
        flush=True,
    )
