"""Complete a hand envelope from current D/E evidence and calibrated RGB rays."""

from itertools import product

import cv2
import numpy as np
import torch
from torch import nn

from sim3d.hand_presence import Presence, detect
from sim3d.hand_voxels import ORIGIN, VOXEL_M, centers, voxel_input


N = 24
STEP = .025
LOCAL = (np.moveaxis(np.indices((N, N, N)), 0, -1) - (N-1)/2) * STEP
VIRTUAL_K = np.array([[160.0/np.tan(np.deg2rad(25)), 0, 160],
                      [0, 160.0/np.tan(np.deg2rad(25)), 120], [0, 0, 1]])


def volume(arrays, cameras, masks, boxes, hand, threshold):
    crop = voxel_input(arrays, boxes)
    if crop is None:
        return None
    stage, origin = crop
    logits = hand(torch.as_tensor(stage[None], dtype=torch.float32,
                                  device=next(hand.parameters()).device))[0, 0]
    probability = logits.sigmoid().cpu().numpy()
    points = centers(probability >= threshold, origin)
    if len(points) < 6:
        points = centers(np.any(stage[-2:] > .15, axis=0), origin)
    if len(points) < 6:
        return None
    center = np.median(points, axis=0)
    xyz = LOCAL + center
    cells = np.floor((xyz - ORIGIN) / VOXEL_M).astype(int) - origin
    inside = np.all((cells >= 0) & (cells < np.array(probability.shape)), axis=-1)
    out = np.zeros((9, N, N, N), "f4")
    idx = tuple(cells[inside].T)
    out[0, inside] = probability[idx]
    out[1:3, inside] = stage[-2:][(slice(None), *idx)]

    for eye, ((K, T), mask) in enumerate(zip(cameras, masks, strict=True)):
        p = (xyz - T[:3, 3]) @ T[:3, :3]
        uvz = p @ K.T
        uv = uvz[..., :2] / np.maximum(.025, uvz[..., 2:3])
        xy = np.rint(uv).astype(int)
        h,w = mask.shape
        seen = (p[..., 2] > .025) & (xy >= 0).all(-1) & (xy < [w,h]).all(-1)
        x,y = xy[...,0].clip(0,w-1),xy[...,1].clip(0,h-1)
        binary = mask.astype("u1")
        if binary.any():
            near = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
            far = cv2.distanceTransform(1-binary, cv2.DIST_L2, 3)
            out[3+3*eye] = np.where(seen, np.clip((near-far)[y,x]/45.,-1,1), 0)

        # DPT samples have been lifted with the original stereo scale and extrinsics.
        native = np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1)
        rectified = np.rint((native @ np.linalg.inv(K).T @ VIRTUAL_K.T)[...,:2]/4).astype(int)
        points = arrays["pointmap_base"][eye]
        dh,dw = points.shape[:2]
        valid = seen & (rectified >= 0).all(-1) & (rectified < [dw,dh]).all(-1)
        j,i = rectified[...,0].clip(0,dw-1),rectified[...,1].clip(0,dh-1)
        z = (points[i,j] - T[:3, 3]) @ T[:3, 2]
        c = np.clip(arrays["point_confidence"][eye,i,j].astype("f4")-1,0,4)*.25
        out[4+3*eye] = np.where(valid, np.clip((p[..., 2]-z)/.14,-1,1) * c, 0)
        out[5+3*eye] = np.where(valid,c,0)
    return out.astype("f2"), center

def model():
    return nn.Sequential(nn.Conv3d(9,16,3,stride=2,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
                         nn.Conv3d(16,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
                         nn.Conv3d(24,32,3,stride=2,padding=1),nn.GroupNorm(4,32),nn.SiLU(),
                         nn.Flatten(),nn.Linear(32*27,96),nn.SiLU(),nn.Dropout(.13),nn.Linear(96,6))


def image_box(bound, frame):
    corners = np.array(list(product(*np.array(bound).T)))
    t = frame["base_from_optical"]
    local = (corners-t[:3,3]) @ t[:3,:3]
    if local[:,2].min() <= .025:
        return None
    points = local @ frame["K"].T
    uv = points[:,:2]/points[:,2:]
    lo = np.maximum(uv.min(0), 0)
    hi = np.minimum(uv.max(0), [640,360])
    return np.r_[lo, hi-lo] if (hi>lo).all() else None


def mask_match(proposed, target):
    if target is None or not proposed:
        return None
    x, y, w, h = target
    scores = []
    for a, b, u, v in proposed:
        area = max(0, min(x+w, a+u)-max(x,a))*max(0,min(y+h,b+v)-max(y,b))
        scores.append(area/(w*h+u*v-area))
    ranked = sorted(range(len(scores)), key=lambda i: -scores[i])
    best = ranked[0]
    return best if scores[best] >= .25 and (len(ranked)==1 or scores[best]-scores[ranked[1]] >= .12) else None


class CompleteHandBox:
    def __init__(self, presence, completion, device):
        self.presence = Presence().to(device).eval().requires_grad_(False)
        self.presence.load_state_dict(presence["state"])
        self.threshold = presence["threshold"]
        self.model = model().to(device).eval().requires_grad_(False)
        self.model.load_state_dict(completion)
        self.device = device

    @torch.inference_mode()
    def complete(self, arrays, frames, boxes, readout, threshold, result):
        visible = {**result, "geometry_variant": "visible_only", "preview_only": True}
        if len(result["boxes_m"]) != 1 or any(result["unresolved"]):
            return visible
        regions, masks = [], []
        matched = False
        for eye, frame in enumerate(frames):
            image = cv2.imdecode(np.frombuffer(frame["jpeg"], "u1"), cv2.IMREAD_COLOR)
            proposed, segmented = detect(self.presence, self.threshold, cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            target = boxes[eye][0] if len(boxes[eye]) == 1 else image_box(result["boxes_m"][0], frame)
            index = mask_match(proposed, target)
            if index is None:
                regions.append(boxes[eye])
                masks.append(np.zeros(image.shape[:2], bool))
            else:
                matched = True
                regions.append([proposed[index]])
                masks.append(segmented[index])
        if not matched:
            return visible
        cameras = [(f["K"], f["base_from_optical"]) for f in frames]
        prepared = volume(arrays, cameras, masks, regions, readout, threshold)
        if prepared is None:
            return visible
        inputs, center = prepared
        prediction = self.model(torch.as_tensor(inputs[None], dtype=torch.float32,
                                                device=self.device))[0].cpu().numpy()
        bound = (prediction.reshape(2, 3)/5 + center)
        # Keep the new readout experimental until position and coverage qualify.
        if not np.isfinite(bound).all() or not ((bound[1] > bound[0]) & (bound[1]-bound[0] < .35)).all():
            return visible
        return {**result, "boxes_m": [bound.tolist()], "visible_boxes_m": result["boxes_m"],
                "geometry_variant": "completed_hand", "preview_only": True}
