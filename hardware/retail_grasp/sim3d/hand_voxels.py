"""Fourth-class RGB readout of current hand evidence and the frozen 3D decoder."""

import numpy as np
from scipy.ndimage import binary_dilation, label

from sim3d.temporal_pair import ORIGIN as SCENE_ORIGIN, SHAPE as SCENE_SHAPE, VOXEL_M

# Same 12.5 mm lattice, extended to cover the far side of the workcell.
ORIGIN = np.array([.025, -.64, .03])
SHAPE = np.array([64, 104, 52])
SCENE_START = np.rint((np.array(SCENE_ORIGIN) - ORIGIN) / VOXEL_M).astype(int)
SCENE_END = SCENE_START + SCENE_SHAPE
CHANNELS = 14
SIDE_PAD = 4


def indices(points):
    return np.floor((points - ORIGIN) / VOXEL_M).astype(np.int32)


def voxel_input(arrays, boxes):
    """Build only the region with same-exposure hand evidence.

    Boxes are in original 640 × 360 pixel coordinates. The two support channels
    contain current, independently weighted surface samples for each camera.
    """
    support = []
    for points, uv, confidence, rectangles in zip(
        arrays["pointmap_base"], arrays["image_uv"], arrays["point_confidence"], boxes,
    ):
        selected = np.zeros(confidence.shape, bool)
        for x, y, width, height in rectangles:
            selected |= (
                (x - 8 <= uv[..., 0]) & (uv[..., 0] < x + width + 8)
                & (y - 8 <= uv[..., 1]) & (uv[..., 1] < y + height + 8)
            )
        selected &= ((confidence > 1) & np.isfinite(confidence)
                     & np.isfinite(points).all(axis=-1) & np.isfinite(uv).all(axis=-1))
        ijk = indices(points[selected])
        keep = np.all((ijk >= 0) & (ijk < SHAPE), axis=1)
        support.append((ijk[keep], np.tanh((confidence[selected][keep].astype("f4") - 1.) / 2)))
    coords = np.concatenate([ijk for ijk, _ in support])
    if not len(coords):
        return None
    lo = np.maximum(0, coords.min(axis=0) - SIDE_PAD)
    hi = np.minimum(SHAPE, coords.max(axis=0) + SIDE_PAD + 1)
    x = np.zeros((CHANNELS, *(hi - lo)), dtype=np.float16)
    overlap_lo, overlap_hi = np.maximum(lo, SCENE_START), np.minimum(hi, SCENE_END)
    if np.all(overlap_lo < overlap_hi):
        scene_slices = tuple(slice(a, b) for a, b in zip(overlap_lo - SCENE_START, overlap_hi - SCENE_START))
        patch_slices = tuple(slice(a, b) for a, b in zip(overlap_lo - lo, overlap_hi - lo))
        x[(slice(0, 12), *patch_slices)] = np.tanh(arrays["decoder"][(slice(None), *scene_slices)])
    for channel, (voxels, weights) in enumerate(support, 12):
        np.maximum.at(x[channel], tuple((voxels - lo).T), weights.astype(np.float16))
    return x, lo


def make_head():
    from torch import nn

    return nn.Sequential(
        nn.Conv3d(CHANNELS, 12, 3, padding=1), nn.SiLU(),
        nn.Conv3d(12, 8, 3, padding=1), nn.SiLU(),
        nn.Conv3d(8, 1, 1),
    )


def centers(mask, offset):
    return ORIGIN + (np.argwhere(mask) + offset + .5) * VOXEL_M


def validate_boxes(views):
    if not isinstance(views, list) or len(views) != 2:
        raise ValueError("Expected chest and wrist hand detections")
    for rectangles in views:
        if not isinstance(rectangles, list) or len(rectangles) > 2:
            raise ValueError("Invalid number of hands per camera")
        for box in rectangles:
            if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
                raise ValueError("Invalid hand rectangle")
            x, y, width, height = box
            if not (0 <= x < x + width <= 640 and 0 <= y < y + height <= 360):
                raise ValueError("Hand rectangle outside the camera image")
    return views


def localize(model, threshold, arrays, views, boxes):
    """Return current fourth-class voxels and conservative per-detection boxes."""
    import torch

    boxes = validate_boxes(boxes)
    unresolved = [list(range(len(eye))) for eye in boxes]
    result = dict(boxes_m=[], unresolved=unresolved, voxels=0)
    crop = voxel_input(arrays, boxes)
    if crop is None:
        return result, np.empty((0, 3), dtype=np.int32)
    features, offset = crop
    tensor = torch.as_tensor(features, device=next(model.parameters()).device, dtype=torch.float32)
    probabilities = model(tensor[None])[0, 0].sigmoid().cpu().numpy()
    return supported_components(probabilities, threshold, features, offset, views, boxes)


def supported_components(probabilities, threshold, features, offset, views, boxes):
    """Do not turn a rectangular ROI or an unsupported decoder cell into a hand."""
    unresolved = [list(range(len(eye))) for eye in boxes]
    result = dict(boxes_m=[], unresolved=unresolved, voxels=0)
    support = binary_dilation(np.any(features[12:] > 0, axis=0))
    mask = np.isfinite(probabilities) & (probabilities >= threshold) & support
    if mask.sum() < 6:
        return result, np.empty((0, 3), dtype=np.int32)
    components, _ = label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    component = components[mask]
    occupied = centers(mask, offset)
    accepted = np.zeros(len(occupied), dtype=bool)
    matched = [[], []]
    for eye, (frame, detections) in enumerate(zip(views, boxes, strict=True)):
        pose, intrinsic = frame["base_from_optical"], frame["K"]
        local = (occupied - pose[:3, 3]) @ pose[:3, :3]
        projection = local @ intrinsic.T
        uv = projection[:, :2] / np.maximum(local[:, 2:3], .025)
        for i, (x, y, w, h) in enumerate(detections):
            relevant = ((local[:, 2] > .025) & (uv[:, 0] >= x - 12) & (uv[:, 0] <= x + w + 12)
                        & (uv[:, 1] >= y - 12) & (uv[:, 1] <= y + h + 12))
            if relevant.sum() < 6:
                continue
            # Two depths behind the same image rectangle are ambiguous. Taking
            # their joint bounds used to label shelf/background as a hand.
            groups, counts = np.unique(component[relevant], return_counts=True)
            groups = groups[counts >= 6]
            if len(groups) != 1:
                continue
            relevant &= component == groups[0]
            cells = occupied[relevant]
            low, high = cells.min(0) - VOXEL_M / 2, cells.max(0) + VOXEL_M / 2
            if np.any(high - low > .35) or np.any(low <= ORIGIN) or np.any(high >= ORIGIN + SHAPE * VOXEL_M):
                continue
            unresolved[eye].remove(i)
            matched[eye].append((relevant, low, high))
            accepted |= relevant
    chest, wrist = matched
    associations = {(i, j) for i, (a, _, _) in enumerate(chest) for j, (b, _, _) in enumerate(wrist)
                    if np.count_nonzero(a & b) >= .45 * min(a.sum(), b.sum())}
    merged = {(i, j) for i, j in associations if sum(a == i or b == j for a, b in associations) == 1}
    for i, j in sorted(merged):
        _, a, b = chest[i]
        _, c, d = wrist[j]
        result["boxes_m"].append([np.minimum(a, c).tolist(), np.maximum(b, d).tolist()])
    for eye, evidence in enumerate(matched):
        used = {pair[eye] for pair in merged}
        result["boxes_m"].extend([lo.tolist(), hi.tolist()] for i, (_, lo, hi) in enumerate(evidence) if i not in used)
    result["voxels"] = int(accepted.sum())
    return result, (np.argwhere(mask) + offset)[accepted]
