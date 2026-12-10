"""Same-exposure dual RGB hand tracks. A prediction can only add a veto."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from hand_observe import calibrated, exposure_pose
from geometry import at_exposure
from route import JOINTS, LEFT_FINGER
from sim3d.shared_semantics import feature_pixels
from active.hand_forecast import MAX_AGE_NS


def evidence(policy, views, geometry, masks):
    stamps = [v["stamp_ns"] for v in views]
    if geometry is None or not geometry["processed"] or masks is None:
        policy.hands, policy.stamp = [], None
        return dict(stamps=stamps, processed=False)
    if geometry["sequence"]["stamps_ns"] != stamps:
        raise ValueError("Temporal hand frame mismatch")
    labels = (feature_pixels(np.stack(masks), geometry["image_uv"]) == 1).astype("u1")
    unknown, _, _ = policy.update_tracks(geometry, labels, stamps[0] / 1e9, source=(masks, views))
    return dict(stamps=stamps, processed=True, unresolved=[any(m.any() for m in unknown[i::2]) for i in range(2)],
                hands=[dict(box=h["box"].tolist(), support=h["witnesses"],
                            velocity=None if h["velocity"] is None else h["velocity"].tolist())
                       for h in policy.hands])


def archive(folder, calibration):
    from rgb_start import color
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        views, joints = [], []
        for name, camera in (("camera1", "chest"), ("fixed_left", "wrist")):
            _, k = color(data, name)
            if np.any(data[name + "_D"]):
                raise ValueError("Benchmark requires rectified source JPEGs")
            jpeg = data[name + "_jpeg"].tobytes()
            stamp = int(data[name + "_stamps"][0])
            views.append(dict(camera_id=camera, jpeg=jpeg, K=k, stamp_ns=stamp,
                              rgb_sha256=hashlib.sha256(jpeg).hexdigest()))
            q = at_exposure(data["names"], data["before"], data["after"], stamp)
            joints.append([stamp, [q[n] for n in (*JOINTS, LEFT_FINGER)]])
    return views, exposure_pose(views, joints, calibration)


def qualify(pipeline, mount, folder, *, detect_pair=None):
    """Time a cold start and three distinct archived exposures before driver startup."""
    calibration = calibrated(mount, folder / "native.urdf")
    meta = json.loads(mount.read_text())
    if meta.get("method") != "rgb_fk_multiview_pnp" or len(set(meta["captures"])) < 6:
        raise ValueError("Missing verified survey for Temporal preflight")
    if detect_pair is not None:
        from hand_relation import Relations
        relations = Relations()
    for i, path in enumerate(meta["captures"][:4]):
        views, q = archive(Path(path), calibration)
        start = time.monotonic_ns()
        if detect_pair is None:
            geometry, _, masks, _ = pipeline.infer(views, q)
            packet = evidence(pipeline.policy, views, geometry, masks)
        else:
            packet = relations.update(views, detect_pair(views))
        duration = time.monotonic_ns() - start
        print("RELATION_BENCH" if detect_pair else "TEMPORAL_BENCH", i, duration / 1e6, packet["processed"], flush=True)
        if not packet["processed"] or (i and duration > MAX_AGE_NS):
            raise RuntimeError("Dual RGB geometry unavailable or over 450 ms before drive startup")
    if detect_pair is None:
        pipeline.temporal.reset("archive_to_live")
    pipeline.policy.hands, pipeline.policy.stamp = [], None
    return calibration
