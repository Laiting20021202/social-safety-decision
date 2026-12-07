"""One exposure joins Temporal geometry and two SAM3 concept masks in Isaac."""

import hashlib
import itertools
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "single"), str(ROOT)]

from active.metric import BASE, SelfFilter
from active.worker import grasp_transform
from sim3d.bridge import planner, wait
from sim3d.dual_bridge import frames
from sim3d.dual_world import project
from sim3d.hand_motion import HandPolicy, RobotSweep, cone_hit, forecast
from sim3d.pouch_rgb import ShelfPrint
from sim3d.semantic import POUCH_PROMPT, PROMPT, SemanticPair
from sim3d.shared_semantics import feature_pixels, pose_update
from sim3d.temporal_pair import TemporalPair
from taught import load_route
from trajectory_profile import Profile

HORIZON = 0.48


def short_route(path, seconds):
    n = min(len(seconds), max(2, np.searchsorted(seconds, HORIZON, side="right")))
    return path[:n], seconds[:n]


def masks_from(views, name):
    rows = [v["concept_masks"].get(name) for v in views]
    return np.stack(rows) if all(row is not None for row in rows) else None


def pouch_pose(observer, sample, frame_pair, pouch, hand):
    if "pouch_prior" not in sample:
        return None
    prior, outline = sample["pouch_prior"], sample["pouch_outline"]
    opts = []
    for index, frame in enumerate(frame_pair):
        printed_mask = (
            pouch[index] & ~hand[index]
            if pouch is not None and pouch[index].any()
            else ~hand[index]
        )
        estimate = observer.camera_estimate(
            sample["rgb" if index == 0 else "wrist_rgb"],
            frame["K"],
            frame["base_from_optical"],
            outline,
            prior[:3, 3],
            prior[:3, :3],
            mask=printed_mask,
        )
        if estimate is not None:
            opts.append(estimate)
    if not opts:
        return None
    if len(opts) == 2 and np.linalg.norm(opts[0][0] - opts[1][0]) > 0.020:
        return None
    found, rotation, count, rms = min(opts, key=lambda item: item[3])
    from scipy.spatial.transform import Rotation

    if Rotation.from_matrix(prior[:3, :3].T @ rotation).magnitude() > np.deg2rad(15):
        return None
    try:
        shift = pose_update(found, prior[:3, 3])
    except ValueError:
        return None
    return {
        "center_m": (prior[:3, 3] + shift).tolist(),
        "rotation": rotation.tolist(),
        "delta_m": shift.tolist(),
        "inliers": count,
        "reprojection_px": rms,
        "views": len(opts),
        "print_outline_m": (
            (outline - prior[:3, 3]) @ prior[:3, :3] @ rotation.T + prior[:3, 3] + shift
        ).tolist(),
    }


def detour(request, capture, stamp, q, path, policy, robot):
    """Validate a candidate against the near-term hand envelope and full fixture model."""
    if not policy.hands or any(h["velocity"] is None for h in policy.hands):
        return None
    boxes = []
    for hand in policy.hands:
        lo, hi = hand["box"]
        velocity = hand["velocity"] * HORIZON
        lower = np.floor((lo + np.minimum(0, velocity) - 0.055) * 1000).astype(int)
        upper = np.ceil((hi + np.maximum(0, velocity) + 0.055) * 1000).astype(int)
        # Exact union with narrower tiles preserves the conservative hand
        # envelope and stays below MoveIt's per-primitive size limit.
        for corner in itertools.product(
            *(range(a, b, 250) for a, b in zip(lower, upper, strict=True))
        ):
            boxes.append(
                [*corner, *np.minimum(upper, np.asarray(corner) + 250).tolist()]
            )
    scene = {
        "capture_sha256": capture,
        "stamp_ns": stamp,
        "frame": BASE,
        "boxes_mm": boxes,
        "covered": False,
        "clear_count": 0,
    }
    result = request(
        {
            "op": "refine",
            "q": q[:15].tolist(),
            "path": path[
                np.linspace(0, len(path) - 1, min(len(path), 9), dtype=int), :7
            ].tolist(),
            "temporal_scene": scene,
        }
    )
    knots = np.asarray(result["path"])
    if knots.ndim != 2 or knots.shape[1] != 7 or len(knots) < 2:
        return None
    if not np.allclose(knots[0], q[7:14]) or not np.allclose(knots[-1], path[-1, :7]):
        return None
    trial = Profile(
        [*knots[0], q[14]],
        [[*v, q[14]] for v in knots[1:]],
        stop_at_knots=True,
    )
    ts = np.linspace(0, min(trial.duration, HORIZON), 13)
    envelope = robot.envelope(q, trial.curve(ts), loaded=True)
    if forecast(envelope, ts, policy.hands) is not None:
        return None
    return result["path"]


def run(out):
    if not wait(out / "anchor.npz"):
        return
    model = out / "model"
    capture = hashlib.sha256((out / "anchor.npz").read_bytes()).hexdigest()
    req = json.loads((model / "request.json").read_text())
    req["capture_sha256"] = capture
    (model / "request.json").write_text(json.dumps(req))
    mesh = SelfFilter.load(
        (model / "native.urdf").read_text(), os.environ["OPENARM_DESCRIPTION_ROOT"]
    )
    robot = RobotSweep(mesh, grasp_transform(load_route()["packets"][0]))
    policy, blocked = HandPolicy(), 0
    print_observer = ShelfPrint()
    with (
        planner(model) as request,
        TemporalPair() as temporal,
        SemanticPair() as semantic,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        seq = 0
        while True:
            seq += 1
            stem = f"sample-{seq:03d}"
            if not wait(out / f"{stem}.npz"):
                return
            start = time.monotonic()
            with np.load(out / f"{stem}.npz") as data:
                sample = dict(data)
            views = frames(sample)
            q = sample["q"]
            v = pool.submit(temporal.infer, views, q, features="rgbd")
            s = pool.submit(semantic.infer, views, hand_pouch=True)
            reconstruction, segmentation = v.result(), s.result()
            hand = masks_from(segmentation["views"], PROMPT)
            pouch = masks_from(segmentation["views"], POUCH_PROMPT)
            pose = (
                None
                if hand is None
                else pouch_pose(print_observer, sample, views, pouch, hand)
            )
            if pose is not None and (pouch is None or not pouch.any()):
                import cv2

                outline = np.asarray(pose.pop("print_outline_m"))
                pouch = np.zeros_like(hand)
                for index, view in enumerate(views):
                    xy, z = project(outline, view)
                    if z.min() > 0.12:
                        hull = cv2.convexHull(np.rint(xy).astype("i4"))
                        mask = np.zeros(hand.shape[1:], np.uint8)
                        cv2.fillConvexPoly(mask, hull, 1)
                        pouch[index] = mask.astype(bool) & ~hand[index]
            elif pose is not None:
                pose.pop("print_outline_m")
            path, seconds = short_route(sample["path"], sample["times_s"])
            path = path.copy()
            path[0] = q[7:15]
            timed = robot.envelope(q, path, loaded=bool(sample["loaded"]))
            stamp = views[0]["stamp_ns"] / 1e9
            if hand is None:
                policy.clear = 0
                policy.held = True
                result = {"action": "hold", "reason": "Hand mask unavailable"}
            elif reconstruction["processed"]:
                grid = reconstruction["image_uv"]
                semantic_grid = (feature_pixels(hand, grid) == 1).astype("u1")
                result = policy.step(
                    reconstruction, semantic_grid, stamp, timed, seconds
                )
                observed = {
                    k: reconstruction[k]
                    for k in ("pointmap_base", "point_confidence", "image_uv", "K", "T")
                }
                base, poses = observed["pointmap_base"], observed["T"]
                optical_z = np.stack(
                    [
                        (p - t[:3, 3]) @ t[:3, 2]
                        for p, t in zip(base, poses, strict=True)
                    ]
                )
                pouch_grid = (
                    (feature_pixels(pouch, grid) == 1)
                    if pouch is not None
                    else np.zeros_like(semantic_grid, bool)
                )
                np.savez_compressed(
                    out / f"{stem}-rgbd.npz",
                    **observed,
                    optical_depth_m=optical_z,
                    labels=np.where(semantic_grid > 0, 1, np.where(pouch_grid, 2, 0)),
                    hand=hand,
                    pouch=pouch if pouch is not None else np.zeros_like(hand),
                )
            else:
                # A view still gives a valid silhouette when metric scale fails.
                overlap = cone_hit(timed, hand, views)
                resumed = policy.update_hold(overlap)
                policy.hands, policy.stamp = [], None
                result = {
                    "action": "hold" if policy.held else "proceed",
                    "reason": "Hand with unresolved range"
                    if overlap
                    else reconstruction["failure"],
                    "unknown_in_route": overlap,
                    "resumed": resumed,
                }
            blocked = blocked + 1 if result["action"] == "hold" else 0
            if (
                blocked >= 2
                and result.get("conflict_s") is not None
                and not result.get("unknown_in_route")
                and bool(sample.get("settled", False))
                and bool(sample["loaded"])
                and "pouch_prior" not in sample
            ):
                try:
                    candidate = detour(
                        request,
                        capture,
                        views[0]["stamp_ns"],
                        q,
                        sample["path"],
                        policy,
                        robot,
                    )
                    if candidate is not None:
                        result.update(action="reroute", path=candidate)
                except ValueError as exc:
                    result["detour_rejection"] = str(exc)
            result.update(
                seq=seq,
                tick=int(sample["tick"]),
                loaded=bool(sample["loaded"]),
                temporal_processed=reconstruction["processed"],
                temporal_elapsed_ms=reconstruction["elapsed_ms"],
                semantic_elapsed_ms=segmentation["elapsed_ms"],
                elapsed_ms=(time.monotonic() - start) * 1000,
                hand_pixels=None if hand is None else hand.sum((1, 2)).tolist(),
                pouch_pixels=None if pouch is None else pouch.sum((1, 2)).tolist(),
                pose=pose,
            )
            print("HAND_ROUTE", json.dumps(result), flush=True)
            temp = out / f"{stem}.tmp"
            temp.write_text(json.dumps(result, allow_nan=False))
            temp.rename(temp.with_suffix(".json"))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    try:
        run(folder)
    except Exception:
        (folder / "error.txt").write_text(traceback.format_exc())
        raise
