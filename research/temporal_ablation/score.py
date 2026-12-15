"""Join simulated geometry only after the frozen OFF/ON predictions are saved."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree
import trimesh

import fish_geometry
from isaac_hand_evidence import hand_overlap
from prepare import visits
from volume import GRID, VOXEL

MODES = ("off", "on", "geometry", "features")


def ratio(a, b):
    return float(a / b) if b else None


@lru_cache(maxsize=8)
def reference(width, height, deck):
    """Recreate the three *stationary* printed meshes, independently of inference."""
    assert hashlib.sha256(Path(fish_geometry.__file__).read_bytes()).hexdigest() == (
        "5c1672c00a78d048ae50a3dc22cd5f8f1d0681c360b095e8fb1e6f5e71d007bc"
    )
    fish_geometry.SIZE[1:] = width, height
    xyz, faces, nfront, *_ = fish_geometry.shell()
    meshes = [
        trimesh.Trimesh(xyz + [x, -0.056, deck - xyz[:, 2].min()], faces, process=False)
        for x in (0.369, 0.406, 0.443)
    ]
    assert all(m.is_watertight for m in meshes)
    front = np.asarray(meshes[0].vertices)[np.unique(faces[:nfront])]
    lo = np.min([m.bounds[0] for m in meshes], axis=0) - 2 * VOXEL
    hi = np.max([m.bounds[1] for m in meshes], axis=0) + 2 * VOXEL
    region = ((GRID >= lo) & (GRID <= hi)).all(axis=1)
    points = GRID[region]
    is_stock = np.zeros(len(points), bool)
    for mesh in meshes:
        # Only test centers inside the known mesh bounds.
        inside = ((points >= mesh.bounds[0]) & (points <= mesh.bounds[1])).all(axis=1)
        is_stock[inside] |= mesh.contains(points[inside])
    assert is_stock.sum() > 0
    # Surface support and off-surface evidence are separate from solid occupancy.
    # Use exact point-to-triangle distance, not distance to the box.
    full = trimesh.util.concatenate(meshes)
    near = trimesh.proximity.closest_point(full, points)[1] <= VOXEL
    neighbours = (
        cKDTree(points)
        .sparse_distance_matrix(cKDTree(front), VOXEL, output_type="coo_matrix")
        .tocsr()
    )
    neighbours.data[:] = 1
    return region, is_stock, near, neighbours, front


def obstruction(front, points, transform, k):
    """Fraction behind a nearer moving-pouch silhouette in one camera projection."""

    def project(xyz):
        p = (xyz - transform[:3, 3]) @ transform[:3, :3]
        z = p[:, 2]
        uv = p[:, :2] / np.maximum(z[:, None], 1e-6) * k.diagonal()[:2] + k[:2, 2]
        return uv, z

    uv, depth = project(front)
    in_view = (depth > 0.025) & ((uv >= 0) & (uv < [640, 360])).all(axis=1)
    if not in_view.any():
        return None
    projected, z = project(points)
    valid = (z > 0.025) & (z < np.median(depth))
    if valid.sum() < 3:
        return 0.0
    hull = cv2.convexHull(projected[valid].astype("f4")).reshape(-1, 2)
    if len(hull) < 3:
        return 0.0
    # Test samples against the convex polygon without rounding image coordinates.
    edges = np.roll(hull, -1, axis=0) - hull
    delta = uv[in_view, None, :] - hull[None]
    cross = edges[:, 0] * delta[:, :, 1] - edges[:, 1] * delta[:, :, 0]
    return float(np.mean((cross >= 0).all(1) | (cross <= 0).all(1)))


def bounds_iou(box, lo, hi):
    a, b = np.asarray(box)
    inter = np.prod(np.maximum(0.0, np.minimum(b, hi) - np.maximum(a, lo)))
    return float(inter / (np.prod(b - a) + np.prod(hi - lo) - inter))


def hands_at_frame(t, record, truth, triangles):
    """Score one visitor. Keep all unmatched predicted boxes in the count."""
    if truth is None or not truth.get("hand_vertices_m"):
        return {}, None
    v = np.array(truth["hand_vertices_m"])
    low, high = v.min(0), v.max(0)
    boxes = [b for mode in MODES for b in record[mode]["boxes"]]
    packet = {"stamps": [t, t], "boxes_m": boxes}
    volume = hand_overlap([{"hand_voxels": packet}], {t: truth}, triangles) if boxes else []
    mesh = {r["box_index"]: r["volume_iou"] for r in volume}
    out = {}
    start = 0
    for mode in MODES:
        options = record[mode]["boxes"]
        ious = [bounds_iou(b, low, high) for b in options]
        if options:
            best = int(np.argmax(ious))
            a, b = np.asarray(options[best])
            center = float(500 * np.linalg.norm(a + b - low - high))
            mesh_iou = mesh.get(start + best)
        else:
            center, mesh_iou = None, 0.0
        out[mode] = dict(
            box_count=len(options),
            hand_iou=max(ious, default=0.0),
            hand_mesh_iou=mesh_iou,
            hand_center_mm=center,
            hand_hit=int(any(i > 0 for i in ious)),
            hand_iou25=int(any(i >= 0.25 for i in ious)),
        )
        start += len(options)
    return out, truth.get("visible_pixels")


def measure(job):
    base, (n, bag, _, _) = job
    pred = base / "predictions" / f"{n:03d}"
    if not (pred / "record.json").exists():
        return
    dest = base / "scores" / f"{n:03d}.csv"
    if dest.exists():
        return
    src = json.loads((base / "inputs" / f"{n:03d}" / "inputs.json").read_text())
    frames = src["frames"]
    records = json.loads((pred / "record.json").read_text())
    assert len(frames) == len(records)
    plant = next((bag.parent / "evidence").glob("isaac-grasp-*"))
    device = json.loads((plant / "device.json").read_text())
    assert src["trial"] == bag.parent.name
    times = {f["t"] for f in frames}
    hand_truth = {}
    with (plant / "preview-exposures.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["stamp_ns"] in times:
                hand_truth[row["stamp_ns"]] = row
    triangles = np.load(plant / "hand-triangles.npy")
    with (plant / "physics.jsonl").open() as stream:
        physics = [json.loads(line) for line in stream]
    p_times = np.array([r["stamp_ns"] for r in physics], dtype=np.int64)
    roi, target, near, neighbours, front = reference(
        *device["print_size_m"], physics[0]["deck_z_m"]
    )
    with np.load(pred / "outputs.npz") as z:
        data = {
            k: z[k].reshape(len(frames), -1)[:, roi] for k in z.files if not k.endswith("_pouch")
        }
    assert np.array_equal(data["surface"], data["off_mem"])
    assert np.array_equal(data["surface"], data["features_mem"])
    result = []
    prev = {}
    for i, (frame, row) in enumerate(zip(frames, records)):
        t = frame["t"]
        assert row["t"] == t
        j = int(np.argmin(abs(p_times - t)))
        lag = (int(p_times[j]) - t) / 1e6
        ph = physics[j]
        occ = [None, None]
        if abs(lag) <= 65 and ph["supplied"]:
            occ = [
                obstruction(
                    front, np.array(ph["pouch_surface_m"]), np.array(T), np.array(K).reshape(3, 3)
                )
                for T, K in zip(frame["T"], frame["K"])
            ]
        hand_metrics, pixels = hands_at_frame(t, row, hand_truth.get(t), triangles)
        for mode in MODES:
            stock = data[mode + "_class"][i] == 2
            surface = data[mode + "_mem"][i] > 76
            cover = (neighbours.T @ surface.astype(float)) > 0
            tp = int((stock & target).sum())
            support = int((surface & near).sum())
            last = prev.get(mode)
            rec = dict(
                attempt=n,
                trial=src["trial"],
                side=src["side"],
                condition=src["condition"],
                hand_speed=src["speed"],
                time_ns=t,
                warm=int(frame["warm"]),
                mode=mode,
                dt_s=round((t - frames[i - 1]["t"]) / 1e9, 6) if i else None,
                joint_dt_ms=(frame["jt"] - t) / 1e6,
                physics_dt_ms=lag,
                block_chest=occ[0],
                block_wrist=occ[1],
                visible_chest=pixels[0] if pixels else None,
                visible_wrist=pixels[1] if pixels else None,
                has_gt=int(bool(hand_metrics)),
                regions=int(any(frame["boxes"])),
                scene_current_points=int((data["surface"][i] > 76).sum()),
                surface_points=int(surface.sum()),
                front_covered=int(cover.sum()),
                front_samples=len(cover),
                front_recall=float(cover.mean()),
                support=support,
                off_surface=int(surface.sum()) - support,
                support_precision=ratio(support, int(surface.sum())),
                target_voxels=int(target.sum()),
                predicted_voxels=int(stock.sum()),
                true_voxels=tp,
                class_iou=ratio(tp, int((stock | target).sum())),
                class_precision=ratio(tp, int(stock.sum())),
                class_recall=ratio(tp, int(target.sum())),
                flicker=float((stock != last).mean()) if last is not None else None,
                hand_voxels=row[mode]["count"],
            )
            rec.update(hand_metrics.get(mode, {}))
            result.append(rec)
            prev[mode] = stock
    temp = dest.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in result for k in r)))
        w.writeheader()
        w.writerows(result)
    temp.replace(dest)
    print(n, len(frames), "pairs", len(hand_truth), "matched simulator frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    (a.base / "scores").mkdir(exist_ok=True)
    with Pool(a.workers) as pool:
        list(pool.imap_unordered(measure, [(a.base, v) for v in visits(a.root)]))
