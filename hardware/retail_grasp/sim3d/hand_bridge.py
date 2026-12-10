"""One exposure joins Temporal geometry and two SAM3 concept masks in Isaac."""

from contextlib import nullcontext, ExitStack
import hashlib
import itertools
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "single"), str(ROOT)]

from active.metric import BASE, SelfFilter
from active.worker import grasp_transform
from sim3d.bridge import observer_paths, planner, wait
from sim3d.dual_bridge import frames
from sim3d.dual_world import project
from sim3d.native_projection import NativeProjection
from sim3d.hand_landmarks import StableHand, landmarks
from sim3d.hand_motion import RobotSweep, forecast
from sim3d.hand_pipeline import HandPipeline, live_decision
from sim3d.pouch_rgb import ShelfPrint
from sim3d.semantic import POUCH_PROMPT
from sim3d.shared_semantics import feature_pixels, pose_update
from taught import load_route
from trajectory_profile import Profile

from active.hand_forecast import HORIZON


def short_route(path, seconds):
    n = min(len(seconds), max(2, np.searchsorted(seconds, HORIZON, side="right")))
    return path[:n], seconds[:n]


def pouch_pose(observer, sample, frame_pair, pouch, hand, *, search=None):
    if "pouch_prior" not in sample:
        return None
    prior, outline = sample["pouch_prior"], sample["pouch_outline"]
    opts = []
    search_views = []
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
        if estimate is None and search is not None and not np.array_equal(search[index], printed_mask):
            estimate = observer.camera_estimate(
                sample["rgb" if index == 0 else "wrist_rgb"], frame["K"],
                frame["base_from_optical"], outline, prior[:3, 3], prior[:3, :3],
                mask=search[index] & ~hand[index])
            if estimate is not None:
                search_views.append(index)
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
        "search_views": search_views,
        "print_outline_m": (
            (outline - prior[:3, 3]) @ prior[:3, :3] @ rotation.T + prior[:3, 3] + shift
        ).tolist(),
    }


def detour(request, capture, stamp, q, path, policy, robot, stereo=()):
    """Validate a candidate against the near-term hand envelope and full fixture model."""
    if not policy.hands or any(h["velocity"] is None for h in policy.hands):
        return None
    boxes = []
    hands = [*policy.hands, *stereo]
    for hand in hands:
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
    if forecast(envelope, ts, hands) is not None:
        return None
    return result["path"]


def run(out):
    if not wait(out / "anchor.npz"):
        return
    ros = None
    if os.environ.get("SIM_HAND_ROS") == "1":
        from sim3d.hand_ros import HandROS
        from sim3d.hand_controllers import controllers

        ros = HandROS(plant=False)
    model = out / "model"
    capture = hashlib.sha256((out / "anchor.npz").read_bytes()).hexdigest()
    req = json.loads((model / "request.json").read_text())
    req["capture_sha256"] = capture
    (model / "request.json").write_text(json.dumps(req))
    mesh = SelfFilter.load(
        (model / "native.urdf").read_text(), os.environ["OPENARM_DESCRIPTION_ROOT"]
    )
    bag = grasp_transform(load_route()["packets"][0])
    robot = RobotSweep(mesh, bag)
    projection = None
    stable = StableHand()
    blocked = 0
    print_observer = ShelfPrint()
    with (
        controllers(out) if ros else nullcontext(),
        planner(model) as request,
        HandPipeline() as pipeline,
        landmarks() as detect,
        ExitStack() as stack,
    ):
        observer_paths(out, request)
        strict = os.environ.get("SIM_HAND_REQUIRE_LIVE_TIMING") != "0"
        if strict:
            from sim3d.hand_async import AsyncGate, SceneMonitor
            # The local --stream backend supplies a chest map. Never launch
            # an implicit remote stereo archive when the operator selects local.
            monitor = None
            if os.environ.get("SIM_TEMPORAL_BACKEND", "thor") == "local":
                (out / "display-backend.txt").write_text("local chest only, stereo RGB guard active\n")
            else:
                monitor = stack.enter_context(SceneMonitor(out))
            gate = None
        seq = 0
        while True:
            seq += 1
            stem = f"sample-{seq:03d}"
            if not wait(out / f"{stem}.npz", timeout=300 if seq == 1 else 120):
                return
            start = time.monotonic()
            with np.load(out / f"{stem}.npz") as data:
                sample = dict(data)
            views, q = ros.sensors(sample) if ros else (frames(sample), sample["q"])
            if strict:
                if gate is None:
                    mount = json.loads((out / "wrist-mount.json").read_text())
                    projection = NativeProjection(mesh, bag, mount)
                    gate = stack.enter_context(AsyncGate(pipeline, detect, projection, out))
                path, seconds = short_route(sample["path"], sample["times_s"])
                path = path.copy()
                path[0] = q[7:15]
                timed = robot.envelope(q, path, loaded=bool(sample["loaded"]))
                def register(pouch, hand, packet=sample, pair=views, joints=q):
                    from sim3d.shared_semantics import print_search
                    memory = monitor.pouch_memory if monitor is not None else None
                    search = print_search(memory, int(pair[0]["stamp_ns"]), joints,
                                          packet["pouch_prior"], pair, pouch, hand)
                    pose = pouch_pose(print_observer, packet, pair, pouch, hand, search=search)
                    if pose is not None and pose["search_views"]:
                        pose["search_source_ns"] = memory[0]
                    if pose is not None:
                        pose.pop("print_outline_m", None)
                    return packet["pouch_prior"], joints, pose

                inspect = "pouch_prior" in sample
                result = gate.update(views, sample, q, timed, seconds, seq,
                                     register if inspect else None)
                if gate.accepted and monitor is not None:
                    monitor.submit(views, q, seq, gate.slot.pending)
                if inspect and result["action"] == "proceed":
                    cached = gate.pose
                    if (cached is None or not np.array_equal(sample["pouch_prior"], cached[0])
                            or np.max(abs(q - cached[1])) > 0.005):
                        result.update(action="hold", resumed=False, reason="Awaiting stationary pouch inspection")
                    else:
                        result["pose"] = cached[2]
                age = (time.monotonic_ns() - int(sample["exposure_monotonic_ns"])) / 1e6
                result = live_decision(result, age)
                if gate.veto.exists():
                    result.update(action="hold", resumed=False, semantic_veto=True)
                if result["action"] == "hold" and result.get("reason") != "Awaiting stationary pouch inspection":
                    gate.held = True
                    if result.get("clock_hold") or result.get("semantic_veto"):
                        gate.clear.reset()
                result.update(live_action=result["action"], exposure_age_ms=age,
                              elapsed_ms=(time.monotonic()-start)*1000, hands=[])
            else:
                reconstruction, segmentation, hand, pouch = pipeline.infer(views, q)
                hand = None if hand is None else np.stack(hand)
                pouch = None if pouch is None else np.stack(pouch)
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
                result, semantic_grid = pipeline.decide(
                    views, reconstruction, hand, timed, seconds
                )
                pair, groups = detect(views)
                if projection is None:
                    mount = json.loads((out / "wrist-mount.json").read_text())
                    projection = NativeProjection(mesh, bag, mount)
                status, latch = projection.assess(sample, views, q, groups)
                landmark_hit = status in ("pause", "latched")
                result.update(native_projection=status, native_stop=latch)
                stereo = [
                    {
                        "box": np.asarray(h["box"]),
                        "velocity": None
                        if h["velocity"] is None
                        else np.asarray(h["velocity"]),
                    }
                    for h in pair["hands"]
                ]
                stereo_conflict = forecast(timed, seconds, stereo)
                if landmark_hit or stereo_conflict is not None:
                    pipeline.policy.update_hold(True)
                    result.update(action="hold", resumed=False, clear_observations=0)
                ready = stable.update(
                    pair,
                    conflict=stereo_conflict is not None,
                    paused=blocked > 0 and bool(sample.get("settled", False)),
                )
                result.update(
                    stereo_landmarks=pair,
                    landmark_hit=landmark_hit,
                    stereo_conflict_s=stereo_conflict,
                    stable_hand=ready,
                )
                if semantic_grid is not None:
                    grid = reconstruction["image_uv"]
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
                elif hand is not None:
                    np.savez_compressed(
                        out / f"{stem}-rgbd.npz",
                        hand=hand,
                        pouch=pouch if pouch is not None else np.zeros_like(hand),
                    )
                blocked = blocked + 1 if result["action"] == "hold" else 0
                if (
                    ready
                    and not landmark_hit
                    and blocked >= 2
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
                            pipeline.policy,
                            robot,
                            stereo,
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
                    pouch_prompt=POUCH_PROMPT,
                    pouch_pixels=None if pouch is None else pouch.sum((1, 2)).tolist(),
                    pose=pose,
                )
                exposed = sample.get("exposure_monotonic_ns")
                age = (
                    None if exposed is None else (time.monotonic_ns() - int(exposed)) / 1e6
                )
                qualified = live_decision(result, age)
                result.update(
                    exposure_age_ms=age,
                    live_action=qualified["action"],
                    clock_hold=qualified.get("clock_hold"),
                )
            if ros:
                result["controller_steps"] = int(sample["controller_steps"])
                result["ros_stamp_ns"] = views[0]["stamp_ns"]
                ros.respond(result)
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
