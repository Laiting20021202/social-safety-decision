"""Reconstruct fixed chest RGB-D with the pinned thin-chest temporal MASt3R head.

Set PYTHONPATH to the upstream MASt3R checkout and its dust3r submodule. The
OpenArm temporal checkout supplies its original rectifier, backbone and head.
The training cache and simulator exchange are outside the source tree.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np
import torch


def image(path):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def write_npz(path, **arrays):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(stream.name, path)


def file_hash(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class Temporal:
    def __init__(self, temporal, backbone, scratch):
        scratch.mkdir(exist_ok=True, parents=True)
        head = (temporal/"weights/thin/chest.pt").resolve()
        link = scratch/"mast3r_joint_rgbd.pt"
        if not link.exists():
            link.symlink_to(head)
        if link.resolve() != head:
            raise ValueError("Unexpected temporal head in scratch directory")
        sys.path.insert(0, str(temporal/"src"))
        os.environ.update(OPENARM_RECON_RESULTS=str(scratch.resolve()),
                          OPENARM_RIG_FILE=str(temporal/"config/camera-calibration.json"),
                          OPENARM_LINK_SAMPLES=str(temporal/"config/openarm-samples.npz"))
        from live import CameraReconstructor
        self.model = CameraReconstructor("rgbd", backbone)
        self.previous = None
        self.head_hash = file_hash(head)
        self.backbone_hash = file_hash(backbone)

    def reset(self):
        self.previous = None
        self.model.reset()

    @torch.inference_mode()
    def infer(self, rgb, depth_m, k, pose, previous=None, distortion=(), *, return_points=False):
        from rectify import K, rectify
        rgb, depth_m = np.asarray(rgb), np.asarray(depth_m)
        pose, k = np.asarray(pose), np.asarray(k)
        if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3
                or depth_m.shape != rgb.shape[:2] or k.shape != (3, 3)
                or not np.isfinite(k).all() or np.any(k.diagonal()[:2] <= 0)
                or pose.shape != (4,4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0,0,0,1], atol=1e-5)
                or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(pose[:3,:3]), 1., atol=1e-4)
                or np.count_nonzero(np.isfinite(depth_m) & (depth_m > .16) & (depth_m <= 3.)) < 128):
            raise ValueError("Invalid registered chest RGB-D or optical camera transform")
        if previous is not None and (previous.shape != rgb.shape or previous.dtype != np.uint8):
            raise ValueError("Invalid preceding chest RGB frame")
        current, z = rectify(rgb, depth_m, k, distortion)
        if previous is None:
            last = self.previous
        else:
            last, _ = rectify(previous, depth_m, k, distortion)
        self.previous = current
        if last is None:
            return None
        scores, _, _ = self.model._decode_views(np.stack([current, last]),
                np.stack([z, np.zeros_like(z)]), np.stack([K, K]), np.stack([pose, pose]),
                np.empty((0, 3), dtype=np.float32))
        if not torch.isfinite(scores).all():
            raise ValueError("Invalid reconstruction")
        labels = scores.argmax(0).cpu().numpy()
        grid = np.stack([(labels == channel).reshape(4, 12, 4, 16, 4, 8).mean((1, 3, 5))
                         for channel in (1, 2)]).astype(np.float32)
        if return_points:
            from volume import GRID
            return grid, GRID[labels.ravel() == 2]
        return grid


def records(model, args):
    reference = json.loads(args.split.read_text())
    pose = np.array(json.loads(args.survey.read_text())["base_from_camera"])
    for spec in [*reference["train"], reference["holdout"]]:
        folder = args.demos/spec["session"]
        path = folder/"frames.jsonl"
        if file_hash(path) != spec["frame_index_sha256"]:
            raise ValueError(f"Frame manifest changed in {folder}")
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        cam = json.loads((folder/"camera.json").read_text())["chest"]
        k = np.reshape(cam["k"], (3, 3))
        model.reset()
        previous_t = 0
        indices, grids = [], []
        for i, row in enumerate(rows):
            t = row["stamps"]["chest_rgb_ns"]
            if i == 0 or t - previous_t < int(args.interval * 1e9):
                continue
            if t - previous_t > 1e9:
                model.reset()
            paths = row["views"]["chest"]
            frame = image(folder/paths["rgb"])
            depth = cv2.imread(str(folder/paths["depth"]), cv2.IMREAD_UNCHANGED)
            prior = image(folder/rows[i-1]["views"]["chest"]["rgb"])
            if not 0 < t - rows[i-1]["stamps"]["chest_rgb_ns"] <= 1e9:
                model.reset()
                continue
            grid = model.infer(frame, depth.astype(np.float32) * .001, k, pose, prior, cam["d"])
            indices.append(i)
            grids.append(grid)
            previous_t = t
        args.cache.mkdir(exist_ok=True, parents=True)
        write_npz(args.cache/(folder.name+".npz"), index=indices, grid=grids,
                  head=model.head_hash, backbone=model.backbone_hash,
                  frames_sha256=spec["frame_index_sha256"], interval_s=args.interval)
        print(f"{folder.name}: {len(grids)} advancing reconstructions", flush=True)


def serve(model, directory):
    directory.mkdir(exist_ok=True, parents=True)
    history = None
    print("ready", flush=True)
    while True:
        pending = sorted(directory.rglob("*.request.npz"))
        for path in pending:
            dest = path.with_name(path.name.replace(".request.npz", ".response.npz"))
            if dest.exists():
                continue
            try:
                with np.load(path, allow_pickle=False) as f:
                    stream = str(f["stream"]) if "stream" in f else str(f["seed"])
                    tick = int(f["tick"])
                    stamp = float(f["time_s"])
                    if history is None or stream != history[0] or not 0 < stamp-history[1] <= 1.:
                        model.reset()
                    if not np.isfinite(stamp):
                        raise ValueError("Missing simulation clock")
                    if "previous_chest_rgb" in f and not 0 < stamp-float(f["previous_time_s"]) <= 1.:
                        raise ValueError("Preceding RGB exceeds the one-second temporal window")
                    k = f["chest_K"].reshape(3, 3)
                    want_points = bool(f.get("include_pouch_cloud", False))
                    result = model.infer(f["chest_rgb"], f["chest_depth_m"], k,
                                         f["base_from_chest"], f.get("previous_chest_rgb"),
                                         return_points=want_points)
                    grid, points = result if want_points and result is not None else (result, None)
                    history = stream, stamp
                    write_npz(dest, geometry=np.empty(0, np.float32) if grid is None else grid,
                              tick=tick, stream=stream, head=model.head_hash,
                              **({"pouch_xyz_m": points} if points is not None else {}))
            except FileNotFoundError:
                # The planner may cancel a request while the worker scans the exchange.
                continue
            except (KeyError, ValueError, RuntimeError, cv2.error) as exc:
                model.reset()
                history = None
                write_npz(dest, error=str(exc), geometry=np.empty(0, np.float32))
        time.sleep(.05)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("recordings", "serve"))
    p.add_argument("--temporal", type=Path, required=True)
    p.add_argument("--backbone", type=Path, required=True)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument("--exchange", type=Path)
    p.add_argument("--demos", type=Path)
    p.add_argument("--split", type=Path)
    p.add_argument("--survey", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--interval", type=float, default=.55)
    a = p.parse_args()
    if a.mode == "recordings" and (any(x is None for x in (a.demos, a.split, a.survey, a.cache))
                                     or not 0 < a.interval <= 1):
        p.error("Specify demos, split, survey, cache and an interval in (0,1] seconds")
    if a.mode == "serve" and a.exchange is None:
        p.error("Specify the simulation exchange directory")
    cv2.setNumThreads(0)
    torch.set_num_threads(1)
    model = Temporal(a.temporal.resolve(), a.backbone.resolve(), a.scratch)
    records(model, a) if a.mode == "recordings" else serve(model, a.exchange)
