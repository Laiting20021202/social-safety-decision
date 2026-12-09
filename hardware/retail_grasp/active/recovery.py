"""Attended, inward-only recovery before the first active lift."""

import time
from itertools import product

import numpy as np

from active.hand_stop import LiftHold
from route import (
    ACTIVE_CORRECTION_TRAVEL,
    ARM,
    ENCODER_TICK,
    FEEDBACK_GUARD,
    JOINTS,
    REST_ENCODER_BAND,
    REST_LIMIT_MARGIN,
    RIGHT_ELBOW,
    active_rest_target,
    require_recovery_evidence,
    require_shelf_elbow,
    small_elbow_offset,
)


def _support_points(raw, target):
    raw, target = np.asarray(raw), np.asarray(target)
    steps = [
        int(np.ceil(max(abs(target[s:s + 7] - raw[s:s + 7])) / .002))
        for s in (0, 7)
    ]
    for a, b in product(*(np.linspace(0., 1., n + 1) for n in steps)):
        yield raw + (target - raw) * np.repeat([a, b, 0.], [7, 7, 1])


def check_sweep(task, measured, goal):
    """Check actual geometry, including asynchronous progress of the two arms.

    Measured positions here are collision queries only. Build the planning
    state from the independently validated legal endpoint, and never submit
    a measured overrun as a motion planning start or a controller target.
    """
    from planner import NAMES

    raw, target = (np.asarray(values, dtype=float) for values in (measured, goal))
    if any(x.shape != (15,) or not np.isfinite(x).all() for x in (raw, target)):
        raise ValueError("invalid supported recovery vector")
    limits = [task.limits[NAMES.index(k)] for k in JOINTS[:-1]]
    try:
        expected = active_rest_target(raw[:-1], limits)
        require_recovery_evidence(raw[:-1], limits, task.req)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    if (
        not np.allclose(expected, target[:-1], rtol=0, atol=1e-12)
        or raw[-1] != target[-1]
    ):
        raise ValueError("correction is not the checked inward endpoint")
    saved = task.q.copy()
    task.update(task.req["scene"], lift_buffer=0.020)
    checked = 0
    try:
        task.q.update(zip(JOINTS, target))
        state = task.state("right", target[7:14])
        names = state.joint_state.name
        for positions in _support_points(raw, target):
            geometry = {**saved, **dict(zip(JOINTS, positions))}
            state.joint_state.position = [float(geometry[k]) for k in names]
            if not task.check_state(state):
                raise ValueError("支撐起姿校正路徑碰撞 " + task.failure)
            checked += 1
    finally:
        task.q = saved
        task.update(task.req["scene"])
    return {"checked": checked, "motion_authority": False}


def _sample(player):
    q, velocity = player.monitor()
    player.startup_interlock()
    if player.lease.lamp == b"RED" or (player.lease.lamp != b"GREEN" and not vars(player.node).get("direct_start")):
        raise RuntimeError("missing operator confirmation for active recovery")
    if not np.isfinite([q, velocity]).all() or max(map(abs, velocity[:-1])) > 0.12:
        raise RuntimeError("invalid or moving supported feedback")
    if max(abs(a - b) for a, b in zip(q[:-1], player.node.startup_pose[:-1])) > 0.03:
        raise RuntimeError("arms left the measured support pose")
    if any(
        abs(q[side + i]) > bound
        for side in (0, 7)
        for i, bound in ((0, 0.20), (1, 0.20), (3, 0.28))
    ):
        raise RuntimeError("arms left the supported hanging region")
    return tuple(q), max(map(abs, velocity[:-1]))


def _stamps(player):
    ros_only = getattr(player.node, "ros_only", False) is True
    stamps = (player.last_stamp,) if ros_only else (player.last_stamp, *player.node.start_wire_stamps)
    if len(stamps) != (1 if ros_only else 17) or not np.isfinite(stamps).all() or min(stamps) <= 0:
        raise RuntimeError("missing supported joint feedback timestamps")
    return stamps


def _advanced(first, last):
    if any(b < a for a, b in zip(first, last)):
        raise RuntimeError("supported feedback went backward")
    return all(b > a for a, b in zip(first, last))


def align(player, planner, req, axes):
    """Before lift, validate and execute one finite inward correction at support."""
    guard = getattr(player.node, "hand_guard", None)
    local = guard is not None and guard.workstation is True
    issued = {}
    while True:
        if local and player.scene_resumes and time.time_ns() - req["stamp_ns"] >= 180e9:
            req = player.node.refresh_grasp_support()
        try:
            return _align(player, planner, req, axes, issued, guard if local else None)
        except LiftHold:
            if not local:
                raise
            player.monitor()
            remaining = max(issued.values(), default=0.) - time.monotonic()
            if remaining > 0:
                # Let an already accepted two-second correction finish before remeasuring.
                player.wait(remaining)


def _align(player, planner, req, axes, issued, guard):
    from native import report

    node = player.node
    limits = node.limits[:-1]
    first, _ = _sample(player)
    prior = _stamps(player)
    original = node.startup_pose
    pending = set(axes)
    for sample in (original, first):
        pending.update(
            k for k, x, (lo, hi) in zip(JOINTS, sample, limits) if not lo <= x <= hi
        )
    if not pending:
        return ()
    # A resumed scene or support drift invalidates a pending check. Only
    # remeasure here, before any endpoint was sent to either controller.
    for _ in range(3):
        node.pump(0.05)
        raw, speed = _sample(player)
        stamps = _stamps(player)
        if not _advanced(prior, stamps) or speed > 0.045:
            first, prior = raw, stamps
            continue
        target = active_rest_target(raw[:-1], limits, previous=first[:-1])
        require_recovery_evidence(raw[:-1], limits, req)
        changed = [i for i, x in enumerate(target) if x != raw[i]]
        pending.update(JOINTS[i] for i in changed)
        if not changed:
            player.command = (*target, player.command[-1])
            return pending
        epoch = player.scene_resumes

        def poll(epoch=epoch):
            node.pump(0.003)
            _sample(player)
            return epoch != player.scene_resumes

        result = planner.request(
            {"op": "support_sweep", "q": raw, "goal": (*target, raw[-1])}, poll
        )
        if result.get("motion_authority") is not False or result["checked"] < 2:
            raise RuntimeError("missing correction collision checks")
        if guard is not None:
            points = list(_support_points(raw, (*target, raw[-1])))
            guard.route = player.active.vision.prepare_sweep(points).result()
        node.pump(0.025)
        live, speed = _sample(player)
        if guard is not None and epoch != player.scene_resumes:
            raise LiftHold("Recheck supported correction from measured rest")
        require_shelf_elbow(live, limits, req, swept_from=raw)
        updated = _stamps(player)
        if (
            epoch == player.scene_resumes
            and _advanced(stamps, updated)
            and speed <= 0.045
            and max(abs(a - b) for a, b in zip(live, raw)) <= ENCODER_TICK + 1e-10
            and all(
                abs(live[i] - target[i])
                <= ACTIVE_CORRECTION_TRAVEL + ENCODER_TICK + 1e-12
                for i in changed
            )
            and all((live[i] - target[i]) * (raw[i] - target[i]) > 0 for i in changed)
        ):
            break
        first, prior = live, updated
    else:
        raise RuntimeError("支撐位持續變動或回授未更新，尚未送出校正。")
    age = time.time_ns() - req["stamp_ns"]
    if guard is not None and player.scene_resumes and age >= 180e9:
        raise LiftHold("Refresh supported observation after hold")
    if not 0 < age < 180e9:
        raise RuntimeError("expired t0 before active correction")
    node.stage = "supported_rest_recovery"
    player.recovery_axes = tuple(JOINTS[i] for i in changed)
    report(
        "supported_rest_recovery",
        joints=list(player.recovery_axes),
        measured_rad=[raw[i] for i in changed],
        target_rad=[target[i] for i in changed],
        checks=result["checked"],
    )
    _send(player, target, changed, issued)
    grasp_test = req.get("grasp_test") is True and getattr(node, "ros_only", False) is True
    _settle(player, raw, target, changed, updated, grasp_test=grasp_test)
    return pending


def _send(player, target, changed, issued):
    from builtin_interfaces.msg import Duration
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    for side, s in (("left", 0), ("right", 7)):
        if side in issued or not any(s <= i < s + 7 for i in changed):
            continue
        player.startup_interlock()
        point = JointTrajectoryPoint(
            positions=list(target[s : s + 7]),
            velocities=[0.0] * 7,
            accelerations=[0.0] * 7,
            time_from_start=Duration(sec=2),
        )
        player.arm[side].publish(
            JointTrajectory(joint_names=list(ARM[side]), points=[point])
        )
        issued[side] = time.monotonic() + 2.
    player.command = (*target, player.command[-1])


def _settle(player, raw, target, changed, prior, *, grasp_test=False):
    from native import report

    start = time.monotonic()
    deadline = start + 5.
    since = None
    anchor = raw[:-1]
    node = player.node
    elbow = JOINTS.index(RIGHT_ELBOW)
    elbow_only = grasp_test and changed == [elbow]
    epoch = getattr(player, "scene_resumes", 0)
    while True:
        before = time.monotonic()
        node.pump(0.025)
        q, speed = _sample(player)
        now = time.monotonic()
        if grasp_test and epoch != getattr(player, "scene_resumes", 0):
            epoch = player.scene_resumes
            deadline += now - before
            since = None
        stamps = _stamps(player)
        if now >= deadline:
            detail = "、".join(
                f"{JOINTS[i]} 實測 {q[i]:.6f}，目標 {target[i]:.6f} rad"
                for i in changed
            )
            message = f"支撐起姿未在期限內回到範圍並停穩。{detail}。尚未抬臂。"
            if elbow in changed and q[elbow] < node.limits[elbow][0]:
                message += "右肘仍低於下限，不再送出校正。維持支撐，確認雙臂停用後再檢查右肘支架與線材。"
            raise RuntimeError(message)
        if not _advanced(prior, stamps):
            continue
        prior = stamps
        for i, x in enumerate(q[:-1]):
            lo, hi = sorted((raw[i], target[i]))
            if (
                abs(x - raw[i]) > FEEDBACK_GUARD + 1e-12
                or not lo - REST_ENCODER_BAND <= x <= hi + REST_ENCODER_BAND
            ):
                raise RuntimeError(f"{JOINTS[i]} 離開已檢查的支撐校正區間。")
        inside = all(
            lo <= x <= hi or (elbow_only and i == elbow and small_elbow_offset(x, lo))
            for i, (x, (lo, hi)) in enumerate(zip(q, node.limits[:-1]))
        )
        error = max(abs(q[i] - target[i]) for i in changed)
        if (
            now - start < 2.0
            or not inside
            or speed > 0.045
            or (not grasp_test and error > REST_LIMIT_MARGIN)
        ):
            since = None
            continue
        if (
            since is None
            or max(abs(a - b) for a, b in zip(q[:-1], anchor)) > REST_ENCODER_BAND
        ):
            since, anchor = now, q[:-1]
        elif now - since >= 0.30:
            report(
                "supported_rest_recovered",
                max_outside_rad=max(0.0, node.limits[elbow][0] - q[elbow]),
                measured_rad=[q[i] for i in changed],
            )
            return
