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
