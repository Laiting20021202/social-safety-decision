"""Bind a fresh hand readout to the same currently detected image regions."""

from itertools import product
import math
from pathlib import Path
import os

import numpy as np

from active.hand_stop import FRESH_NS

# Visualization can retain the last localized box while 2D still sees that hand.
# The stored sample never receives a newer observation timestamp.
DISPLAY_NS = 1_800_000_000
STATIONARY_DISPLAY_NS = 6_000_000_000
FOLLOW_DISPLAY_NS = 2_400_000_000
DISPLAY_OBSERVATION_NS = 650_000_000


def checkpoint():
    value = os.environ.get("OPENARM_HAND_VOXEL_CHECKPOINT")
    if value is not None and not Path(value).is_file():
        raise ValueError("OPENARM_HAND_VOXEL_CHECKPOINT must name a trained hand readout")
    return value


def display_only():
    return os.environ.get("OPENARM_HAND_VOXEL_DISPLAY_ONLY") == "1"


def overlap(a, b):
    width = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    height = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    union = a[2] * a[3] + b[2] * b[3] - width * height
    return width * height / union if union else 0


def preview_age(sample, row):
    """Extend the display lease only while the same hand is stationary in the fixed eye."""
    old, new = sample["image_boxes"][0], row["hands"]
    if len(old) != 1 or len(new) != 1:
        return DISPLAY_NS
    old, new = old[0], new[0]
    if overlap(old, new) >= .85 and max(abs(a-b) for a, b in zip(old, new, strict=True)) <= 6:
        return STATIONARY_DISPLAY_NS
    # Two consecutive completed-hand inferences take about two seconds on
    # Thor. Bridge them only with fresh matching RGB and a tracked palm.
    if (sample.get("geometry_variant") == "completed_hand" and overlap(old, new) >= .30
            and len(sample.get("chest_shapes", ())) == len(row.get("hand_shapes", ())) == 1):
        return FOLLOW_DISPLAY_NS
    return DISPLAY_NS


# A delayed, still associated observation may veto motion. It can never authorize it.
VETO_NS = 1_000_000_000


def current_geometry(sample, row, now, *, preview=False, veto=False):
    """A packet cannot survive an empty pair, a new hand, or a camera outage."""
    if not sample or not row.get("camera_pair_valid"):
        return None
    stamps = row["stamps"]
    anchor = sample["stamps"]
    if (not 0 <= now - min(stamps) < (DISPLAY_OBSERVATION_NS if preview else FRESH_NS)
            or not 0 <= now - min(anchor) < (preview_age(sample, row) if preview else VETO_NS if veto else FRESH_NS)
            or any(a > b for a, b in zip(anchor, stamps, strict=True))
            or min(anchor) < row["hand_epoch"]
            or sample["hand_epoch"] != row["hand_epoch"]):
        return None
    current = [row["hands"], row["wrist_boxes"]]
    origin = sample["image_boxes"]
    if preview:
        # A second camera may briefly lose the same hand on an oblique view.
        # Reuse the display box only if at least one eye still matches it.
        if (sample.get("geometry_variant") == "completed_hand"
                and len(current[0]) == len(origin[0]) == 1
                and overlap(current[0][0], origin[0][0]) >= .30):
            return sample
        same = any(overlap(a, b) >= .45 for new, old in zip(current, origin, strict=True)
                   for a in new for b in old)
        return sample if same else None
    for new, old in zip(current, origin, strict=True):
        if (len(new) != len(old)
                or any(sum(overlap(a, b) >= .65 for b in old) != 1 for a in new)
                or any(sum(overlap(a, b) >= .65 for a in new) != 1 for b in old)):
            return None
    return sample


def follow_preview(sample, row, now):
    """Move a recent display-only box with the same hand's fixed-camera palm."""
    if (sample.get("geometry_variant") != "completed_hand"
            or len(sample.get("chest_shapes", ())) != 1 or len(row.get("hand_shapes", ())) != 1):
        return sample
    indices = [0, 5, 9, 13, 17]
    old = 2*np.asarray(sample["chest_shapes"][0])[indices]
    new = 2*np.asarray(row["hand_shapes"][0])[indices]
    med_shift = np.median(np.linalg.norm(old-new, axis=1))
    if med_shift <= 3.:
        return sample
    age = preview_age(sample, row) if "hands" in row and "image_boxes" in sample else DISPLAY_NS
    if med_shift <= 9. and age == STATIONARY_DISPLAY_NS:
        # The current palm and box still agree. Finger flex can move the base
        # landmarks slightly between two Thor inferences on a stationary hand.
        return sample
    budget = FOLLOW_DISPLAY_NS if age >= FOLLOW_DISPLAY_NS else 1_700_000_000
    if now-min(sample["stamps"]) > budget:
        return None
    a,b = old.mean(0),new.mean(0)
    basis = old-a
    left, singular, right = np.linalg.svd(basis.T@(new-b))
    rotation = left@right
    scale = singular.sum()/max(1.e-8,np.sum(basis**2))
    residual = np.linalg.norm(scale*basis@rotation+b-new,axis=1)
    if (np.linalg.det(rotation) < 0 or not .82 <= scale <= 1.22
            or rotation[0,0] < .94 or np.median(residual) > 6):
        motion = np.median(new-old,axis=0)
        if np.median(np.linalg.norm((new-old)-motion,axis=1)) > 12:
            return None
        rotation, scale, b = np.eye(2), 1., a+motion
    k, t = (np.asarray(sample[name]) for name in ("chest_K", "base_from_chest"))
    predicted = []
    for bound in sample["boxes_m"]:
        corners = np.array(list(product(*np.asarray(bound).T)))
        optical = (corners-t[:3,3]) @ t[:3,:3]
        uvz = optical @ k.T
        if optical[:,2].min() <= .12:
            return None
        uv = uvz[:,:2]/uvz[:,2:]
        moved = ((uv-a)*scale) @ rotation+b
        rays = np.c_[moved,np.ones(len(corners))] @ np.linalg.inv(k).T
        points = (rays * optical[:,2:]/scale) @ t[:3,:3].T + t[:3,3]
        if np.linalg.norm(points.mean(0)-corners.mean(0)) > .12:
            return None
        predicted.append([points.min(0).tolist(),points.max(0).tolist()])
    return {**sample, "boxes_m":predicted, "display_followed":True}


def metric_boxes(packet, now, stamps, *, veto=False):
    if not isinstance(packet, dict) or packet.get("preview_only"):
        return None
    anchor = packet.get("stamps")
    if (not isinstance(anchor, (list, tuple)) or len(anchor) != 2
            or any(type(t) is not int or t <= 0 for t in anchor)
            or any(a > b for a, b in zip(anchor, stamps, strict=True))
            or max(anchor) - min(anchor) > 45_000_000
            or not 0 <= now - min(anchor) <= (VETO_NS if veto else FRESH_NS)
            or packet.get("unresolved") != [[], []]):
        return None
    boxes = packet.get("boxes_m")
    if not isinstance(boxes, list) or not 1 <= len(boxes) <= 4:
        return None
    mm = []
    for box in boxes:
        if (not isinstance(box, list) or len(box) != 2
                or any(not isinstance(edge, list) or len(edge) != 3 for edge in box)):
            return None
        lower, upper = box
        if (any(not isinstance(value, (int, float)) or not math.isfinite(value) or abs(value) > 1.2
                for value in (*lower, *upper))
                or any(not 0 < b - a < .26 for a, b in zip(lower, upper, strict=True))):
            return None
        mm.append([math.floor((value - .020) * 1000) for value in lower]
                  + [math.ceil((value + .020) * 1000) for value in upper])
    # Rounding and safety margins must fit the sweep's validated input range.
    if any(any(b-a >= 300 for a,b in zip(v[:3],v[3:])) for v in mm):
        return None
    return mm


def occupied_centers(packet):
    """Retain only valid, stamped E cells supported by the published hand boxes."""
    raw = packet.get("voxel_centers_m")
    if not isinstance(raw, list) or not raw:
        return None
    try:
        points = np.asarray(raw, dtype=float)
    except (TypeError, ValueError):
        return None
    if points.shape != (len(raw), 3) or not np.isfinite(points).all():
        return None
    boxes = np.asarray(packet["boxes_m"])
    contains = ((points[:, None] >= boxes[None, :, 0]) &
                (points[:, None] <= boxes[None, :, 1])).all(axis=2)
    if not contains.any(axis=1).all() or not contains.any(axis=0).all():
        return None
    return points
