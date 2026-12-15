"""RGB-only optical-ray correction for the D/E hand readout."""

import cv2
import numpy as np
import torch
from torch import nn

from sim3d.hand_presence import Presence, detect


def make_ray_head():
    return nn.Sequential(nn.Linear(17, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                         nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 2))


def sample_rays(image, uv):
    x, y = np.rint(uv).astype(int).transpose(2, 0, 1)
    valid = (x >= 0) & (x < image.shape[1]) & (y >= 0) & (y < image.shape[0])
    return np.where(valid, image[y.clip(0, image.shape[0] - 1), x.clip(0, image.shape[1] - 1)], 0)


def ray_features(eye, uv, world, conf, pose, image, rectangles):
    local = (world - pose[:3, 3]) @ pose[:3, :3]
    u = np.clip(uv[..., 0].round().astype(int), 0, 639)
    v = np.clip(uv[..., 1].round().astype(int), 0, 359)
    color = image[v, u].astype("f4") / 255
    for x, y, w, h in rectangles:
        hit = ((np.abs(uv[..., 0] - (x + w / 2)) <= w / 2 + 8)
               & (np.abs(uv[..., 1] - (y + h / 2)) <= h / 2 + 8))
        if not hit.any():
            continue
        box = [x / 640, y / 360, w / 640, h / 360, eye, *pose[:3, 3]]
        box = np.broadcast_to(box, (int(hit.sum()), len(box)))
        feats = np.column_stack((uv[hit] / [640, 360], local[hit],
                                 np.log1p(np.maximum(0., conf[hit])), color[hit], box))
        yield hit, feats.astype("f4")


def overlap(a, b):
    x, y, w, h = a
    X, Y, W, H = b
    intersection = max(0, min(x + w, X + W) - max(x, X)) * max(0, min(y + h, Y + H) - max(y, Y))
    return intersection / (w * h + W * H - intersection)


class RGBHandRays:
    def __init__(self, presence, rays, device):
        self.presence = Presence().to(device).eval().requires_grad_(False)
        self.presence.load_state_dict(presence["state"])
        self.presence_threshold = presence["threshold"]
        self.head = make_ray_head().to(device).eval().requires_grad_(False)
        self.head.load_state_dict(rays["state"])
        self.offset = rays["offset"].to(device)
        self.scale = rays["scale"].to(device)
        self.threshold = rays["threshold"]

    @torch.inference_mode()
    def evidence(self, arrays, frames, regions):
        points = arrays["pointmap_base"].copy()
        original = arrays["point_confidence"]
        reliability = np.zeros_like(original)
        for eye, (view, camera_regions) in enumerate(zip(frames, regions, strict=True)):
            if not camera_regions:
                continue
            image = cv2.imdecode(np.frombuffer(view["jpeg"], dtype="u1"), cv2.IMREAD_COLOR)
            proposals, masks = detect(self.presence, self.presence_threshold, cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            scores = [[overlap(p, box) for p in proposals] for box in camera_regions]
            matches = [int(np.argmax(s)) if s and max(s) >= .25 else None for s in scores]
            # Keep the proposal's original dimensions for the trained depth
            # regressor. A connected foreground mask can include a sleeve or
            # shelf print. Never expand the classifier ROI to that silhouette.
            matched = [m for m in matches if m is not None and matches.count(m) == 1]
            if not matched:
                continue
            keep = sample_rays(np.logical_or.reduce([masks[m] for m in matched]), arrays["image_uv"][eye])
            uv, pose = arrays["image_uv"][eye], view["base_from_optical"]
            for hit, feats in ray_features(eye, uv, points[eye], original[eye], pose, image, [proposals[m] for m in matched]):
                x = torch.from_numpy(feats).to(self.offset.device)
                scores = self.head((x - self.offset) / self.scale)
                probability = scores[:, 0].sigmoid().cpu().numpy()
                depth = scores[:, 1].cpu().numpy()
                # The regressor can extrapolate when the palm is only partly
                # visible. Preserve the metric C depth on confident rays and
                # bound the residual by the validation depth error scale.
                raw = feats[:, 4]
                trusted = (original[eye][hit] > 1.) & (raw >= .16) & (raw <= 1.5)
                learned = (probability >= self.threshold) & (depth >= .16) & (depth <= 1.5)
                depth = np.where(trusted, raw + np.clip(depth - raw, -.030, .030), depth)
                valid = learned & keep[hit]
                rays = np.c_[uv[hit], np.ones(int(hit.sum()))] @ np.linalg.inv(view["K"]).T
                points[eye][hit] = (rays * depth[:, None]) @ pose[:3, :3].T + pose[:3, 3]
                reliability[eye][hit] = np.where(valid, 1 + 4 * probability, 0.)
        return {**arrays, "pointmap_base": points, "point_confidence": reliability}, regions
