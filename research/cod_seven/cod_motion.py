"""Single-pouch adapter for the seven-step node. No driver, publisher or automatic retry."""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicHermiteSpline


def need(ok, message):
    if not ok:
        raise RuntimeError("COD " + message)


def load_segments():
    raw = Path(__file__).with_name("cod_segments.json").read_bytes()
    need(hashlib.sha256(raw).hexdigest() == "SEGMENT_DIGEST", "route revision changed")
    return split_segments(json.loads(raw))


def split_segments(segments):
    approach, out, back = segments
    need(
        [x["phase"] for x in (approach, out, back)] == ["APPROACH", "OUT", "RETURN"],
        "phase order",
    )
    k = np.array(out["knots"])
    first, high, lower = [
        int(np.flatnonzero(k[:, 0] == out["spans"][phase])[0])
        for phase in ("rise", "carry", "lower")
    ]
    return [
        ("APPROACH", np.array(approach["knots"])),
        ("TEST_LIFT", k[: first + 1]),
        ("RISE", k[first : high + 1]),
        ("OUT", k[high : lower + 1]),
        ("SEAT", k[lower:]),
        ("RETURN", np.array(back["knots"])),
    ]


def confirm_grip(cycle, reply, before, width):
    result = reply.result
    need(
        reply.status == cycle.GoalStatus.STATUS_ABORTED
        and result.stalled
        and not result.reached_goal,
        "no obstruction reported, no lift",
    )
    need(
        cycle.gripper_at(before, cycle.OPEN)
        and cycle.CLOSE_TOLERANCE < width <= 0.007
        and before - width >= 0.003,
        "empty, out-of-range or unchanged finger, no lift",
    )
    return float(width)


def endpoint(node, phase, actual, target):
    """Limit drift at each fixture and check the estimated lowest corner before release."""
    p, r = node.pose(actual)
    expected, rotation = node.pose(target)
    diff = p - expected
    rad = (r * rotation.inv()).magnitude()
    print(
        f"COD {phase} measured TCP {p.round(5)}, delta mm {(diff * 1000).round(2)}, "
        f"deg {np.degrees(rad):.2f}",
        flush=True,
    )
    need(
        np.isfinite([*p, rad]).all() and np.max(abs(actual - target)) <= 0.08,
        phase + " joints",
    )
    if phase == "RETURN":
        need(np.linalg.norm(diff) <= 0.025 and rad <= 0.12, "park error")
        return
    need(np.max(abs(diff)) <= 0.008 and rad <= 0.035, phase + " pose outside fixture")
    if phase in ("APPROACH", "CLOSE"):
        need(np.max(abs(diff)) <= 0.005, "recheck right seam alignment")
    if phase in ("RISE", "OUT", "SEAT", "RELEASE"):
        # TCP X points up. The 34 mm side seam turns toward the aisle by 55 degrees.
        axis = np.array(
            [
                [0.0, 0.0, 1.0],
                [0.57357643635, -0.81915204429, 0.0],
                [0.81915204429, 0.57357643635, 0.0],
            ]
        )
        center = p + r.apply(axis @ [0.012, 0.068, 0.0] + [0.0, 0.0, 0.024])
        extent = abs(r.as_matrix() @ axis) @ [0.012, 0.068, 0.130]
        seam = p + r.apply([0.0, 0.0, 0.007])
        edge = abs(r.as_matrix()) @ [0.130, 0.002, 0.017]
        bottom = min(center[2] - extent[2], seam[2] - edge[2]) - 0.339
        top = max(center[2] + extent[2], seam[2] + edge[2])
        need(top <= 0.635 and seam[1] + edge[1] < -0.120, "roof or side clearance")
        if phase in ("RISE", "OUT"):
            need(0.022 <= bottom <= 0.034, "insufficient crossing margin")
        if phase != "RISE":
            need(
                center[0] - extent[0] >= 0.461 and center[0] + extent[0] <= 0.501,
                "insufficient guide clearance",
            )
        if phase in ("SEAT", "RELEASE"):
            need(0.001 <= bottom <= 0.008, "unverified release height")


def join_knots(k, measured):
    """Join at rest. Bound cubic acceleration and the summed joint rate of the correction."""
    k = k.copy()
    k[:, 0] -= k[0, 0]
    delta = abs(k[0, 1:8] - measured)
    need(delta.max() < 0.060, "departure off branch")
    need(np.max(abs(k[[0, -1], 8:])) < 1e-7, "nonzero endpoint speed")
    if delta.max() <= 1e-10:
        return k
    k[:, 0] += max(0.15, np.sqrt(6 * delta.max() / 0.60), 1.5 * delta.sum() / 0.29)
    return np.vstack([np.r_[0.0, measured, np.zeros(7)], k])


def checked_goal(cycle, node, k, measured, width):
    """Use measured rest as the first point, then a bounded rest-to-rest join."""
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTolerance
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    k = join_knots(k, measured)
    t, q, v = k[:, 0], k[:, 1:8], k[:, 8:]
    dt = np.diff(t)[:, None]
    mid = 3 * np.diff(q, axis=0) / dt - v[:-1] - v[1:]
    need(
        (abs(np.vstack([v, mid])).max(axis=0) <= [*([0.40] * 6), 0.32]).all(),
        "velocity",
    )
    need(
        abs(2 * np.vstack([(mid - v[:-1]) / dt, (v[1:] - mid) / dt])).max() <= 0.65,
        "acceleration",
    )
    samples = np.unique(
        np.r_[t, np.linspace(0.0, t[-1], int(np.ceil(t[-1] * 100)) + 1)]
    )
    states = CubicHermiteSpline(t, q, v)(samples)
    lo, hi = node.bounds[:7].T
    need(np.all((lo <= states) & (states <= hi)), "joint range")
    # The nominal route was checked for extreme apertures before enabling.
    # Revalidate this spline (including the measured splice) at the actual aperture.
    node.check_collisions((s, width) for s in states)
    path = JointTrajectory(joint_names=cycle.RIGHT)
    path.points = [
        JointTrajectoryPoint(
            positions=p.tolist(),
            velocities=s.tolist(),
            time_from_start=cycle.duration(float(stamp)),
        )
        for stamp, p, s in zip(t, q, v)
    ]
    goal = FollowJointTrajectory.Goal(trajectory=path)
    goal.path_tolerance = [
        JointTolerance(name=n, position=cycle.PATH_JOINT_ERROR) for n in cycle.RIGHT
    ]
    goal.goal_tolerance = [
        JointTolerance(name=n, position=cycle.END_JOINT_ERROR) for n in cycle.RIGHT
    ]
    goal.goal_time_tolerance.sec = 3
    return goal, t[-1]


def execute(cycle, node, parts, dispatch, watch):
    from control_msgs.action import GripperCommand

    finger = cycle.FINGER_INDEX
    width = cycle.OPEN

    def settled():
        state = node.still(grip=width)
        watch(grip=width)
        return state

    initial = settled()
    for phase, knots in parts:
        print(f"COD {phase} checking measured departure", flush=True)
        node.planning_left = initial[7:14].copy()
        goal, duration = checked_goal(cycle, node, knots, initial[:7], initial[finger])
        now = node.joints[0].copy()
        watch(grip=width)
        need(np.max(abs(initial[:14] - now[:14])) < 0.005, "drift during MoveIt check")
        dispatch(
            node.arm, goal, cycle.ARM_ACTION, duration + 8.0, phase=phase, grip=width
        )
        actual = settled()
        target = knots[-1, 1:8]
        endpoint(node, phase, actual[:7], target)
        if phase not in ("APPROACH", "SEAT"):
            initial = actual
            continue
        closing = phase == "APPROACH"
        label = "CLOSE" if closing else "RELEASE"
        node.sweep_gripper(actual[:7])
        command = GripperCommand.Goal()
        command.command.max_effort = 0.0
        command.command.position = cycle.CLOSED if closing else cycle.OPEN
        reply = dispatch(
            node.hand,
            command,
            cycle.GRIP_ACTION,
            10.0,
            phase=label,
            grip=width,
            hold=actual[:7],
            cod_target=target,
        )
        current = node.still()
        initial = current
        watch(hold=actual[:7])
        if closing:
            width = confirm_grip(cycle, reply, actual[finger], current[finger])
            print(
                f"COD stable single finger {width * 1000:.2f} mm. Lift witness required.",
                flush=True,
            )
        else:
            need(cycle.gripper_at(current[finger], cycle.OPEN), "release not confirmed")
            width = cycle.OPEN
    need(width == cycle.OPEN and max(abs(initial[:7])) <= 0.08, "park incomplete")
