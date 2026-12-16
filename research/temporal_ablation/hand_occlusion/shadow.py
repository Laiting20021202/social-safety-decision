"""Offline E to F geometric test on the archived, feedback-supported trigger route."""

import hashlib
from types import SimpleNamespace

import numpy as np
from active.hand_stop import FRESH_NS
from active.hand_voxel_gate import metric_boxes, occupied_centers
from active.sweep import JOINTS, LEFT_FINGER, SHELF, RouteSweep
from isaac_hand_sweep_ground_truth import native_progress_log, progress_reference
from kinematics import Model
from sim3d.hand_voxels import ORIGIN, VOXEL_M
from sim3d.temporal_pair import JOINT_NAMES


class Shadow:
    def __init__(self, folder, route_id, lf):
        assert JOINT_NAMES == (*JOINTS, LEFT_FINGER)
        model = Model((folder / "native.urdf").read_text())
        self.tracking = native_progress_log(folder / "tracking.jsonl")
        route = RouteSweep.__new__(RouteSweep)
        self.route = route
        with np.load(folder / f"sweep-{route_id}.npz") as x:
            q = x["joints"]
            assert hashlib.sha256(q.tobytes()).hexdigest() == route_id
            route.samples = len(q)
            route.joints = q[:, :14]
            route.parts = (x["centers"], x["rotations"])
            route.half = x["half"]
            route.optical = x["optical"]
            route.voxel_half = x["voxel_half"]
            route.voxel_rotation = x["voxel_rotation"]
            route.voxel_margins = x["voxel_margin_m"]
            route.components = x["components"].tolist()
            route.times = x["seconds"]
        route.project = SimpleNamespace(model=model, lf=lf)
        names = {"carried_pouch": SHELF["tip_link"], "wrist_camera": "openarm_left_hand"}
        route.names = [names.get(k, k) for k in route.components]
        frames = model.frames(dict(zip(JOINT_NAMES, [*q[0], lf])))
        poses = (
            route.optical
            @ np.linalg.inv(frames["openarm_body_link0"])
            @ np.stack([frames[k] for k in route.names])
        )
        route.center = np.einsum(
            "pji,pj->pi", poses[:, :3, :3], route.parts[0][0] - poses[:, :3, 3]
        )
        for j in np.linspace(0, len(q) - 1, 7, dtype=int):
            c, r = route.optical_parts(q[j])
            assert np.max(abs(c - route.parts[0][j])) < 1.0e-6
            assert np.max(abs(r - route.parts[1][j])) < 1.0e-6
        route.part_bounds = np.array([route.limits(*part) for part in zip(*route.parts)])
        route.sent_time = 0.0
        self.offset = 0

    def progress(self, f):
        route = self.route
        # Use the earliest compatible feedback location only with corroborating
        # JTC reference. Never infer a dispatch time from the wall clock.
        proof = progress_reference(self.tracking, f["t"], route.joints, route.times)
        self.offset = (
            proof["start_sample"] if proof and proof["earlier_controller_reference"] else None
        )
        route.project.lf = f["q"][-1]

    def score(self, f, row, finished):
        if not f["logged"]:
            return "unlogged"
        if not any(f["boxes"]):
            return "no_proposal"
        if not row["boxes"]:
            return "no_box"
        if any(row["unresolved"]):
            return "unresolved"
        t = f["t"]
        packet = dict(
            boxes_m=row["boxes"],
            stamps=[t, t],
            unresolved=row["unresolved"],
            voxel_centers_m=(ORIGIN + (np.array(row["cells"]).reshape(-1, 3) + 0.5) * VOXEL_M)
            .round(6)
            .tolist(),
        )
        boxes = metric_boxes(packet, t, [t, t])
        points = occupied_centers(packet)
        if boxes is None or points is None:
            return "invalid"
        if self.offset is None:
            return "unconfirmed_progress"
        route = self.route
        full = route.parts
        route.parts = tuple(x[self.offset :] for x in full)
        try:
            hit = route.occupied_voxel_hit(boxes, points, f["q"][:15])
        finally:
            route.parts = full
        status = "hit" if hit else "miss"
        if finished is None or not 0 <= finished - t <= FRESH_NS:
            status = "stale_" + status
        return status
