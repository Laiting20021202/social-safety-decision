"""Read-only projection sensitivity on an archived carry. No motion or clearance signal."""

import argparse
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from hand_observe import RETAIL, next_rgb, source
from active.client import curve_samples
from active.sweep import RouteSweep
from active.hand_forecast import HORIZON
from active.vision import Projection
from geometry import rigid, wrist_pose
from hand_tracks import Tracks
from hand_watch import dual_detect
from kinematics import Model
from rgb_mount import record, station
from route import JOINTS, LEFT_FINGER
from trajectory_profile import Profile, taught_arm_rate
from wrist_map import measured_seed


def carry(folder, meshes, knot):
    req, plan = [json.loads((folder / name).read_text()) for name in ("request.json", "plan.json")]
    digest = station.digest(folder / "data.npz")
    if any(x["capture_sha256"] != digest for x in (req, plan)):
        raise ValueError("Archive and carry plan do not match")
    xml = (folder / "native.urdf").read_text()
    model = Model(xml)
    project = Projection(SimpleNamespace(model=model, xml=xml), req, mesh_root=meshes)
    # Compare only the moving arm and its payload. Observer contact is outside this experiment.
    project.links = [(name, xyz) for name, xyz in project.links if name.startswith("openarm_right_")]
    left = plan["left_view"]["path"][-1]
    path = [[*left, *right, .006] for right in plan["right_transfer"]["carry"]]
    profile = Profile(path[0], path[1:], stop_at_knots=True, arm_rate=taught_arm_rate("carry_to_shelf"))
    times = []
    points = curve_samples(profile, times=times)
    if knot is None:
        knot = min(len(path) // 2, len(path) - 2)
    if not 0 <= knot < len(path) - 1:
        raise ValueError("Select a non-terminal carry knot")
    begin = profile.knots[knot]
    end = min(begin + HORIZON, profile.duration)
    first, last = np.searchsorted(times, [begin, end])
    segment = [profile.curve(begin), *points[first:last], profile.curve(end)]
    sweep = RouteSweep(project, {"base_from_chest": np.eye(4)}, segment, True)
    fitted = rigid(req["chest"]["base_from_chest"]), rigid(req["wrist_rgb"]["hand_from_wrist"])
    return model, sweep, segment[0], fitted, knot


def variants(fitted):
    yield "measured", measured_seed()
    yield "fitted", fitted
    for mm in (-22, 22):
        chest = fitted[0].copy()
        chest[:3, 3] += chest[:3, 2] * mm / 1000
        yield f"chest_z_{mm:+}mm", (chest, fitted[1])


def compare(sweep, start, fitted, intrinsics, hand_pose, boxes):
    if not any(boxes):
        return "NO_HAND", {}
    outcomes = {}
    for name, (chest, wrist) in variants(fitted):
        poses = (chest, None if hand_pose is None else hand_pose @ wrist)
        hits = []
        for regions, k, pose in zip(boxes, intrinsics, poses, strict=True):
            if not regions:
                hits.append("absent")
            elif pose is None:
                hits.append("unknown")
            else:
                hit = sweep.hand_intersection(regions, start, view=dict(K=k, size=[360, 640]),
                                              transform=np.linalg.inv(pose))
                hits.append("overlap" if hit else "outside")
        outcomes[name] = hits
    return agreement(outcomes.values()), outcomes


def agreement(pairs):
    pairs = list(pairs)
    if any("unknown" in pair for pair in pairs):
        return "UNRESOLVED_WRIST"
    overlap = ["overlap" in pair for pair in pairs]
    if not overlap:
        return "NO_HAND"
    if all(overlap):
        return "OVERLAP"
    return "SENSITIVE" if any(overlap) else "OUTSIDE"


def corrected_band(votes):
    """Report agreement after fitting separately from the raw installation estimate."""
    return agreement([pair for name, pair in votes.items() if name != "measured"])


def replay(poses, urdf):
    # The same two image locations are evaluated under every mount hypothesis.
    for folder in sorted(poses.glob("pose-*")):
        row = record(folder)
        if row["digest"] != station.digest(urdf) or row["hw"] != (360, 640):
            raise ValueError("Incompatible survey")
        for index in np.linspace(0, len(row["a"]) - 1, 5, dtype=int):
            boxes = []
            for uv in (row["a"][index], row["b"][index]):
                x, y = np.clip(np.rint(uv / 2).astype(int) - 10, 0, [300, 160])
                boxes.append([[int(x), int(y), 20, 20]])
            yield row["stamp"], [row["k"], row["ks"]], row["h"], boxes


def live(model, pairs):
    import mediapipe as mp
    with ExitStack() as stack:
        detectors = [tuple(stack.enter_context(mp.solutions.hands.Hands(
            static_image_mode=True, max_num_hands=3-m, model_complexity=m,
            min_detection_confidence=.5)) for m in (1, 0)) for _ in range(2)]
        pool = stack.enter_context(ThreadPoolExecutor(6))
        feed = stack.enter_context(source())
        tracks, last = [Tracks(), Tracks()], (0, 0)
        for _ in range(pairs):
            raw, views, last, *_ = next_rgb(feed, last)
            groups, boxes = {}, []
            dual_detect(detectors, views, groups, pool)
            for i, track in enumerate(tracks):
                rects = [np.r_[np.min(p, 0), np.max(p, 0)] for p in groups.get(i, [])]
                boxes.append([v["rect"] for v in track.update(last[i], rects, horizon=1.15)])
            pose = None
            if raw["joints"] is not None:
                t, q = raw["joints"][1]
                if abs(t - last[1]) <= 25_000_000 and len(q) == 16 and np.isfinite(q).all():
                    pose = wrist_pose(model, dict(zip((*JOINTS, LEFT_FINGER), q)), np.eye(4))
            yield last, [v["K"] for v in views], pose, boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route-data", type=Path, required=True)
    parser.add_argument("--knot", type=int, help="Start of the forecast, default middle carry knot")
    parser.add_argument("--meshes", type=Path, default=RETAIL.parents[1]/".openarm-vendor/nuc-v10-description")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--poses", type=Path)
    mode.add_argument("--pairs", type=int)
    args = parser.parse_args()
    if args.pairs is not None and not 1 <= args.pairs <= 3000:
        parser.error("Supply 1 to 3000 pairs")
    cv2.setNumThreads(1)
    model, sweep, start, fitted, knot = carry(args.route_data, args.meshes, args.knot)
    digest = station.digest(args.route_data / "plan.json")
    frames = (replay(args.poses, args.route_data/"native.urdf") if args.poses
              else live(model, args.pairs))
    root = Path.home() / ".local/state/openarm-readiness"
    root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="hand-risk-", dir=root))/"events.jsonl"
    print("唯讀實驗，僅比較右臂帶袋路線投影，不控制馬達。", out)
    print("CARRY_KNOT", knot, "LOOKAHEAD_S", HORIZON)
    counts, band_counts = Counter(), Counter()
    with out.open("x") as log:
        for stamps, k, pose, boxes in frames:
            label, votes = compare(sweep, start, fitted, k, pose, boxes)
            band = corrected_band(votes)
            counts[label] += 1
            band_counts[band] += 1
            row = dict(motion_authority=False, synthetic_boxes=bool(args.poses),
                       plan_sha256=digest, knot=knot, horizon_s=HORIZON, stamps=stamps,
                       wrist_pose=pose is not None, boxes=boxes, projections=votes, result=label,
                       corrected_band=band)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if label != "NO_HAND" or sum(counts.values()) % 20 == 1:
                print(stamps, "FITTED_22MM", band, "ALL_MOUNTS", label, votes)
    if not counts:
        raise ValueError("No observations")
    print("HAND_RISK_FINISHED", "FITTED_22MM", dict(band_counts), "ALL_MOUNTS", dict(counts))


if __name__ == "__main__":
    main()
