"""Offline carry checks with a virtual cube or a moving hand proxy."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import rclpy
from worker import TIP, Planning, dense, grasp_transform, route

from route import JOINTS


def hand_clear(task, folder, q, carry, bag):
    """Synthetic input to the real sweep and clearance logic, no brake dynamics."""
    from types import SimpleNamespace
    from active.client import curve_samples
    from active.hand_pause import Clearance
    from active.hand_stop import Guard
    from active.sweep import RouteSweep
    from active.vision import Projection
    from trajectory_profile import Profile, taught_arm_rate

    if len(carry) < 4:
        raise ValueError("Need an interior carry stop")
    i = len(carry) // 2
    q[7:14] = carry[i].tolist()
    arm = SimpleNamespace(model=task.model, xml=(folder / "native.urdf").read_text())
    targets = [[*q[:7], *p, q[-1]] for p in carry[i+1:]]
    profile = Profile(q, targets, arm_rate=taught_arm_rate("carry_to_shelf"), stop_at_knots=True)
    times = []
    points = curve_samples(profile, times=times)
    sweep = RouteSweep(Projection(arm, task.req), task.req["chest"], points, True)
    sweep.times = np.asarray(times)
    center = (task.fk("right", carry[i], TIP) @ bag)[:3, 3] - [0., .55, 0.]
    box = np.stack([center - .04, center + .04])

    def hit(v):
        hand = dict(box=box, velocity=np.array([0., v, 0.]))
        return sweep.temporal_intersection([hand], q, .15)

    away, approaching = hit(-.8), hit(.8)
    if away is not None or approaching is None or approaching[0] != "planned":
        raise ValueError(f"direction check failed: {away}, {approaching}")
    guard = Guard("/tmp/openarm-hand-rgb-offline0")
    guard.polling_transit = True
    guard.interrupt(approaching, "synthetic future conflict")
    if not guard.paused:
        raise ValueError("future conflict did not pause")
    window = Clearance()
    for step in range(1, 50):
        stamp = step * 100_000_000
        # Two distinct post-clear semantic exposures, every 1.3 seconds.
        ready = window.update(stamp, [stamp, stamp], stamp // 1_300_000_000 * 1_300_000_000,
                              blocked=step <= 10)
        if ready:
            break
    if not ready or step < 26:
        raise ValueError("unexpected clearance")
    result = route(task, dict(op="refine", q=q, path=carry[i:]))
    if not np.array_equal(result["path"], carry[i:]):
        raise ValueError("clear carry did not preserve the unissued suffix")
    checked = route(task, dict(op="validate", q=q, points=points, loaded=True,
                               raised=False, phase="carry_to_shelf"))
    print("HAND_REPLAY", json.dumps(dict(motion_authority=False, synthetic_hand=True,
          away=away, approaching=approaching, paused=guard.paused, clearance_step=step,
          join_knot=i, remaining=len(targets), **checked)), flush=True)


def hand_detour(task, folder, q, carry, *, near):
    """Geometric planner regression only. No camera veto or hardware clearance."""
    from types import SimpleNamespace
    from active.client import curve_samples
    from active.sweep import RouteSweep
    from active.vision import Projection
    from trajectory_profile import Profile, taught_arm_rate

    arm = SimpleNamespace(model=task.model, xml=(folder / "native.urdf").read_text())
    project = Projection(arm, task.req)

    def curve(path):
        targets = [[*q[:7], *p, q[-1]] for p in path]
        profile = Profile(q, targets, arm_rate=taught_arm_rate("carry_to_shelf"), stop_at_knots=True)
        times = []
        points = curve_samples(profile, times=times)
        sweep = RouteSweep(project, task.req["chest"], points, True)
        sweep.times = np.asarray(times)
        return points, sweep

    # Both fixtures were selected on final0 during development, not held out.
    # The second challenges the forecast near the end of the first time window.
    center = np.array([.320, -.334, .507] if near else [.738, -.313, .353])
    hand = dict(box=np.stack((center - .04, center + .04)), velocity=np.zeros(3))
    _, original = curve(carry[1:])
    hit = original.temporal_intersection([hand], q, .15)
    if hit is None or hit[0] != "planned" or (near and not original.stationary_intersection(hand)):
        raise ValueError(f"expected predicted conflict before rerouting, got {hit}")
    print("HAND_CONFLICT", center.tolist(), hit, flush=True)
    started = time.monotonic()
    answer = route(task, dict(op="hand_detour", phase="carry_to_shelf", loaded=True, q=q,
                              goal=carry[3], suffix=carry[4:], hand_bounds=hand["box"]))
    print("HAND_CANDIDATES", len(answer["candidates"]), answer.get("reason"),
          "elapsed", round(time.monotonic()-started, 3), flush=True)
    for candidate in answer["candidates"]:
        rejoin = 3 + answer["advance"]
        if not np.array_equal(candidate[-1], carry[rejoin]):
            raise ValueError("hand rejoin moved the target")
        points, sweep = curve([*candidate, *carry[rejoin+1:]])
        if sweep.stationary_intersection(hand) or sweep.temporal_intersection([hand], q, .15) is not None:
            continue
        if near:
            raise ValueError("unexpected clearance for near hand")
        if not np.allclose(points[-1][7:14], carry[-1]):
            raise ValueError("lost placement endpoint")
        checked = route(task, dict(op="validate", q=q, points=points, loaded=True,
                                   raised=False, phase="carry_to_shelf"))
        print("HAND_DETOUR", json.dumps(dict(motion_authority=False, synthetic_hand=True,
              projections_tested=False, timed_forecast_tested=True, rejoin=rejoin,
              suffix=len(carry)-1-rejoin, waypoint_count=len(candidate),
              elapsed_s=round(time.monotonic() - started, 3), **checked)), flush=True)
        return
    if not near:
        raise ValueError("no stationary-hand detour survived the sweep")
    print("HAND_HOLD no admissible path for near hand", flush=True)


def compare(node, folder):
    req = json.loads((folder / "request.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    digest = hashlib.sha256((folder / "data.npz").read_bytes()).hexdigest()
    if req["capture_sha256"] != digest or plan["capture_sha256"] != digest:
        raise ValueError("mismatched scan and plan")
    task = Planning(node, req)
    q = [req["joints"][k] for k in JOINTS]
    q[:7] = plan["left_view"]["path"][-1]
    carry = np.array(plan["right_transfer"]["carry"])
    q[7:14], q[-1] = carry[0].tolist(), 0.006
    task.q.update(zip(JOINTS, q))
    bag = grasp_transform(task.record())
    samples = list(dense(carry, 0.012))
    if not all(task.valid("right", p, bag, q[-1]) for p in samples):
        raise ValueError("nominal path already blocked")
    if os.getenv("REPLAY_MODE") == "--hand-detour":
        hand_detour(task, folder, q, carry, near=True)
        return hand_detour(task, folder, q, carry, near=False)
    if os.getenv("REPLAY_MODE") == "--hand-clear":
        return hand_clear(task, folder, q, carry, bag)
    centers = np.array([(task.fk("right", p, TIP) @ bag)[:3, 3] for p in samples])
    room = np.minimum(
        np.linalg.norm(centers - centers[0], axis=1),
        np.linalg.norm(centers - centers[-1], axis=1),
    )
    center = centers[room.argmax()]
    req["obstacles"].append([(center - 0.020).tolist(), (center + 0.020).tolist()])
    task.update(req["scene"])
    if all(task.valid("right", p, bag, q[-1]) for p in samples):
        raise ValueError("virtual obstacle missed the original carry")
    print(
        "BLOCKED", task.failure, "cube center (m)", center.round(4).tolist(), flush=True
    )
    started = time.monotonic()
    result = route(task, {"op": "refine", "q": q, "path": carry})
    revised = list(dense(np.array(result["path"]), 0.008))
    if not np.allclose(revised[-1], carry[-1]) or not all(
        task.valid("right", p, bag, q[-1]) for p in revised
    ):
        raise ValueError("detour validation failed")
    print(
        result["strategy"],
        "checks",
        len(revised),
        "elapsed (s)",
        round(time.monotonic() - started, 3),
    )


if __name__ == "__main__":
    if os.getenv("ROS_DOMAIN_ID") != "189" or os.getenv("ROS_LOCALHOST_ONLY") != "1":
        raise RuntimeError("use the networkless replay-obstacle entry point")
    rclpy.init()
    node = rclpy.create_node("pouch_carry_obstacle_check")
    try:
        compare(node, Path("/scan"))
    finally:
        node.destroy_node()
        rclpy.shutdown()
