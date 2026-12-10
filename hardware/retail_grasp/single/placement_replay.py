"""Offline sensitivity study on archived RGB. No mount export or motion client."""

import argparse
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.spatial import cKDTree

from active.prepare import check_plan, print_scale, station, supported_observation
from geometry import features
from rgb_mount import color, record, triangulate
from scene import shelf, stationary_print, support_map


def anchors(image, relative, rows, base, hand):
    """Experimental static-scene assumption: chest and shelf unchanged across runs."""
    refs = []
    for row in rows:
        tri = triangulate(row["a"], row["b"], row["k"], row["ks"], base,
                          row["h"] @ hand, image_hw=row["hw"])
        refs.append((cKDTree(row["a"][tri["keep"]]), tri["depth_m"][tri["keep"], 0]))
    points, depths = [], []
    for uv in features(image)[0]:
        samples = []
        for tree, depth in refs:
            distance, index = tree.query(uv)
            if distance < .75:
                samples.append(depth[index])
        if len(samples) < 3 or np.ptp(samples) > .010:
            continue
        if any(np.linalg.norm(uv - p) < 1 for p in points):
            continue
        points.append(uv)
        depths.append(np.median(samples))
    if len(points) < 64:
        raise ValueError("Insufficient shared anchors")
    pixels = np.array(points)
    x, y = np.rint(pixels).astype(int).T
    raw = relative[y, x]
    return pixels[raw > 0], np.array(depths)[raw > 0], raw[raw > 0]


def predict(pixels, depth, raw, target, values):
    scale = np.median(depth / raw)
    distance, idx = cKDTree(pixels).query(target, k=4)
    offsets = (depth - scale * raw)[idx]
    good = (distance[:, 0] <= 24) & (np.ptp(offsets, axis=1) <= .012)
    taper = np.clip(2 - distance[:, 0] / 12, 0, 1)
    return scale * values + np.where(good, np.median(offsets, axis=1) * taper, 0.)


def reconstruct(image, relative, rows, base, hand):
    p, z, raw = anchors(image, relative, rows, base, hand)
    blocks = (p[:, 0] // 24 + p[:, 1] // 24) % 2
    errors = []
    for block in (0, 1):
        train = blocks == block
        if min(train.sum(), (~train).sum()) < 32:
            raise ValueError("Insufficient independent spatial support")
        fit = predict(p[train], z[train], raw[train], p[~train], raw[~train])
        errors.append(np.percentile(abs(z[~train] - fit) * 1000, [50, 90, 100]).tolist())
    valid = relative > 0
    result = np.zeros_like(relative)
    result[valid] = predict(p, z, raw, np.argwhere(valid)[:, ::-1], relative[valid])
    return result, dict(anchors=len(p), folds_p50_p90_max_mm=errors)


def compare_deck(trial, plan, deck):
    """A shifted reconstruction can hide an overlap by moving the shelf too."""
    bottom = float(plan["right_transfer"]["placed"][0][2])
    gap = bottom - deck
    if not np.isfinite(gap):
        raise ValueError("Missing fixed shelf clearance")
    trial.update(fixed_deck_gap_mm=1000 * gap, fixed_deck_overlap=bool(gap < 0))


def replay(args):
    folder = args.capture
    audit = json.loads(args.audit.read_text())
    if audit["method"] != "relative_rgb_audit" or audit["motion_authority"] is not False:
        raise ValueError("Expected non-executable relative RGB audit")
    base, hand = [np.asarray(audit[k + "_candidate"]) for k in ("chest", "wrist")]
    rows = []
    for item in audit["fit"]:
        path = args.poses / item["pose"]
        if station.digest(path / "data.npz") != item["sha256"]:
            raise ValueError("Survey capture hash changed")
        rows.append(record(path))
    source = folder / "data.npz"
    digest = station.digest(source)
    with np.load(source, allow_pickle=False) as data, np.load(args.pointmap, allow_pickle=False) as m:
        image, k = color(data, "camera1")
        relative = m["relative_z"]
        stamp = int(data["camera1_stamps"][0])
        start = supported_observation(data, stamp, (folder / "native.urdf").read_text())
        poly, hits = stationary_print(image, data, folder / "reference.jpg")
        if (str(m["capture_sha256"]) != digest or not np.allclose(k, m["K"])
                or relative.shape != image.shape[:2] or not np.isfinite(relative).all()
                or len({r["stamp"] for r in rows}) != len(rows) or not rows
                or any(r["digest"] != station.digest(folder / "native.urdf")
                       or not np.allclose(r["k"], k) or r["hw"] != image.shape[:2]
                       or not np.allclose(r["ks"], rows[0]["ks"]) for r in rows)):
            raise ValueError("Incompatible model, capture or pointmap")
    corrected, stats = reconstruct(image, relative, rows, base, hand)
    report = dict(motion_authority=False, capture_sha256=digest, audit_sha256=station.digest(args.audit),
                  pointmap_sha256=station.digest(args.pointmap), **stats, trials=[])
    deck = shelf((image, corrected, k), base, poly)["deck_z_m"]
    report["nominal_deck_z_m"] = deck
    args.out.mkdir(exist_ok=False)
    for shift in (0, -22, 22):
        trial = dict(axial_shift_mm=shift, passed=False)
        report["trials"].append(trial)
        work = args.out / str(shift)
        work.mkdir()
        try:
            for name in ("native.urdf", "robot.srdf", "reference.jpg", "data.npz", "initial.jpg"):
                shutil.copyfile(folder / name, work / name)
            chest = image, np.where(corrected > 0, corrected + shift / 1000., 0), k
            scene = shelf(chest, base, poly)
            slots, cells = support_map(chest, base, scene)
            if not slots:
                raise ValueError("Unsupported placement")
            req = dict(motion_authority=False, planning_only=True, rgb_only=True, active=True,
                       **start, scene=scene, obstacles=scene["obstacles"], slots=slots,
                       deck_cells=cells, stamp_ns=stamp, print_inliers=hits, capture_sha256=digest,
                       wrist_rgb=dict(hand_from_wrist=hand.tolist(), K=rows[0]["ks"].tolist(),
                                      size=list(rows[0]["hw"])),
                       chest=dict(print_scale_m=print_scale(chest, poly, folder / "reference.jpg"),
                                  K=k.tolist(), size=list(relative.shape), base_from_chest=base.tolist()))
            plan = station.plan(work, req)
            (work / "preview.json").write_text(json.dumps(plan, allow_nan=False))
            check_plan(plan)
            compare_deck(trial, plan, deck)
            trial.update(passed=True, checks=plan["state_checks"], goal=plan["left_view"]["path"][-1])
        except ValueError as exc:
            trial["failure"] = str(exc)
        (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(trial, flush=True)
    return all(t["passed"] and not t["fixed_deck_overlap"] for t in report["trials"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture", "poses", "audit", "pointmap", "out"):
        parser.add_argument(arg, type=Path)
    cv2.setNumThreads(1)
    raise SystemExit(0 if replay(parser.parse_args()) else 1)
