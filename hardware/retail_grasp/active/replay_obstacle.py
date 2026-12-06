"""Insert a virtual 40 mm cube into the nominal carry in an isolated planning graph."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import rclpy
from worker import TIP, Planning, dense, grasp_transform, route

from route import JOINTS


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
