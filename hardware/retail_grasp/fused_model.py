"""The thin-pair MASt3R model in a shelf frame observed by chest and fixed-left D415s."""

import os
from hashlib import sha256
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch
from scipy.ndimage import binary_erosion, gaussian_filter, zoom

from optical_docking import transform, separation

PAIR_HASH = "96892a3b98607b26229a857d36e3e8df4cf57cda0948b43ccd741f6dfa4b8419"
VIEWS = ("chest", "left")


def display_surface(mask, origin, pitch, tint):
    """Sample the learned 0.5 isosurface at half pitch, as in the six-panel film."""
    native = np.argwhere(mask & ~binary_erosion(mask))
    if not len(native):
        return (np.empty((0, 3), dtype="f4"), np.empty((0, 3), dtype="u1")), 0
    # Include the empty border. Cropping changes neither the half-grid origin nor the threshold.
    lo = np.maximum(0, native.min(axis=0) - 1)
    hi = np.minimum(mask.shape, native.max(axis=0) + 2)
    local = mask[tuple(slice(i, j) for i, j in zip(lo, hi))].astype("f4")
    field = zoom(local, 2, order=1, grid_mode=True, mode="grid-constant", prefilter=False)
    inside = field >= 0.5
    boundary = inside & ~binary_erosion(inside)
    coords = np.argwhere(boundary)
    xyz = (origin + (lo + (coords + 0.5) / 2) * pitch).astype("f4")
    normal = np.stack([g[boundary] for g in np.gradient(gaussian_filter(field, 0.8))], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1.0e-6)
    light = np.clip(0.87 + 0.23 * (normal @ np.array([0.3, 0.4, -0.85])), 0.54, 1.06)
    return (xyz, (light[:, None] * tint).astype("u1")), len(native)


class FusedModel:
    def __init__(self, runtime, backbone, head, scratch):
        from temporal_env import digest

        # Share the checked weights by content across worktrees and simultaneous viewers.
        payload = head.read_bytes()
        if sha256(payload).hexdigest() != PAIR_HASH:
            raise ValueError("unexpected thin-pair checkpoint")
        scratch = scratch / PAIR_HASH
        scratch.mkdir(parents=True, exist_ok=True)
        weight = scratch / "mast3r_joint_rgbd.pt"
        if not weight.exists():
            with NamedTemporaryFile(dir=scratch, delete=False) as staging:
                staging.write(payload)
            os.replace(staging.name, weight)
        if digest(weight) != PAIR_HASH:
            raise ValueError("cached thin-pair checkpoint digest differs")
        os.environ.update(
            OPENARM_RECON_RESULTS=str(scratch),
            OPENARM_RIG_FILE=str(runtime / "config/camera-calibration.json"),
            OPENARM_LINK_SAMPLES=str(runtime / "config/openarm-samples.npz"),
        )
        from live import CameraReconstructor

        self.model = CameraReconstructor("rgbd", backbone)
        self.last_tick = 0
        self.poses = None

    def reset(self):
        self.model.reset()
        self.poses = None
        self.last_tick = 0

    @torch.inference_mode()
    def infer(self, pair, poses, robot):
        from rectify import K, rectify
        from volume import ORIGIN, VOXEL

        tick = min(s[0] for s in pair.values())
        if tick <= self.last_tick:
            raise ValueError("out of order camera pair")
        if (
            self.poses is None
            or tick - self.last_tick > 850_000_000
            or any(
                any(a > b for a, b in zip(separation(poses[c], self.poses[c]), (0.009, 1.4))) for c in VIEWS
            )
        ):
            self.model.reset()
        rgb, z, raw = [], [], []
        for c in VIEWS:
            _, bgr, mm, k = pair[c]
            img, depth = rectify(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), mm.astype("f4") * 0.001, k, ())
            rgb.append(img)
            z.append(depth)
            yy, xx = np.mgrid[: depth.shape[0] : 3, : depth.shape[1] : 3]
            zz = depth[yy, xx]
            ok = (zz >= 0.16) & (zz < 2.0)
            uv = np.c_[xx[ok], yy[ok]]
            points = np.c_[(uv - K[:2, 2]) / np.diag(K)[:2], np.ones(len(uv))] * zz[ok, None]
            raw.append((transform(poses[c], points), img[yy[ok], xx[ok]]))
        t = np.stack([poses[c] for c in VIEWS])
        logits, _, _ = self.model._decode_views(np.stack(rgb), np.stack(z), np.stack([K, K]), t, robot)
        if not torch.isfinite(logits).all().item():
            self.reset()
            raise ValueError("nonfinite thin-pair logits")
        labels = logits.argmax(0).cpu().numpy()
        self.poses, self.last_tick = {c: poses[c].copy() for c in VIEWS}, tick
        layers, native_counts = {}, {}
        for name, label, tint in (("fixtures", 1, (103, 148, 171)), ("pouches", 2, (235, 148, 78))):
            layers[name], native_counts[name] = display_surface(labels == label, ORIGIN, VOXEL, tint)
        return raw, layers, native_counts


def sku_surface(detection, photo):
    """A known flexible pouch envelope fitted to visible print. Texture is a product reference."""
    T = np.asarray(detection["pose"])
    w, h = detection["size_m"]
    u, v = np.meshgrid(np.linspace(0.0, 1.0, 34), np.linspace(0.0, 1.0, 49))
    rim = np.minimum((0.5 - abs(u - 0.5)) * w, (0.5 - abs(v - 0.5)) * h)
    half = 0.0003 + 0.0067 * np.clip(rim / 0.020, 0.0, 1.0)
    face = np.c_[-half.ravel(), ((u - 0.5) * w).ravel(), ((v - 0.5) * h).ravel()]
    front = photo[
        np.rint((1 - (0.039 + 0.923 * v)) * (len(photo) - 1)).astype(int),
        np.rint((0.198 + 0.610 * u) * (photo.shape[1] - 1)).astype(int),
    ].reshape(-1, 3)
    return transform(T, np.vstack((face, face * [-1, 1, 1]))), np.vstack(
        (front, np.tile([181, 166, 137], (len(face), 1)))
    ).astype("u1")


def matched_films(views):
    """Only draw a single fitted object for an unambiguous pair of metric print observations."""
    from shelf_feedback import distance, angle

    matches = []
    for i, a in enumerate(views["chest"]):
        for j, b in enumerate(views["left"]):
            ta, tb = np.array(a["pose"]), np.array(b["pose"])
            if (
                distance(ta, tb) < 0.018
                and angle(ta, tb) < 14.0
                and np.max(abs(np.array(a["size_m"]) - b["size_m"])) < 0.018
            ):
                matches.append((i, j))
    return [
        min((views["chest"][i], views["left"][j]), key=lambda f: f["rms_mm"])
        for i, j in matches
        if sum(x == i for x, _ in matches) == 1 and sum(y == j for _, y in matches) == 1
    ]
