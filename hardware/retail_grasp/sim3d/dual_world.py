"""Calibrated two-view occupancy, with human evidence preceding FK ownership.

Only t0 depth is accepted here. Subsequent input is calibrated MASt3R matches,
original-view hand masks, and exposure-time joint feedback. Sparse matches do
not establish free space between rays; retained occupancy needs an observed
background ray before it can clear. This experimental map is not a safety-rated
sensor and must be qualified against an independent scene oracle.
"""

import numpy as np
from active.metric import BASE, bounds, shadow_boxes
from scipy.spatial import cKDTree
from sim3d import known_objects

CELL = 0.0125
PAD = 0.009
ROI = np.array([[0.10, -0.44, 0.08], [0.70, 0.36, 0.48]])


def project(xyz, view):
    pose, K = np.asarray(view["base_from_optical"]), np.asarray(view["K"])
    p = (xyz - pose[:3, 3]) @ pose[:3, :3]
    uvz = p @ K.T
    uv = uvz[:, :2] / np.maximum(uvz[:, 2:], 1e-9)
    return uv, p[:, 2]


def mask_at(mask, uv):
    pixel = np.rint(uv).astype(int)
    h, w = mask.shape
    valid = np.all((pixel >= 0) & (pixel < [w, h]), axis=1)
    result = np.zeros(len(uv), bool)
    result[valid] = mask[pixel[valid, 1], pixel[valid, 0]]
    return result


def anchor_points(depth, K, pose):
    v, u = np.indices(depth.shape)
    keep = np.isfinite(depth) & (depth > 0.12) & (depth < 1.5)
    rays = np.c_[u[keep], v[keep], np.ones(keep.sum())] @ np.linalg.inv(K).T
    return (rays * depth[keep, None]) @ pose[:3, :3].T + pose[:3, 3]


class DualWorld:
    def __init__(self, anchor, robot):
        self.robot = robot
        self.anchor = anchor_points(anchor["depth"], anchor["K"], anchor["pose"])
        self.anchor = self.anchor[~robot.mask(self.anchor, anchor["q"])]
        self.tree = cKDTree(self.anchor)
        self.fixed = []
        self.occupied = {}
        self.last = 0
        self.camera_stamps = {}
        self.clear_count = 0
        self.objects = []

    def set_objects(self, objects, tick):
        self.objects = known_objects.validate(objects, tick)

    def register_static(self, q, roi):
        lo, hi = np.asarray(roi)
        pts = self.anchor[np.all((self.anchor > lo) & (self.anchor < hi), axis=1)]
        self.fixed = shadow_boxes(pts, PAD)
        bounds(self.fixed)

    def unavailable(self, stamp, reason):
        """A bad exposure preserves occupied cells and requests a fresh view."""
        self.clear_count = 0
        self.last = max(self.last, stamp)
        for value in self.occupied.values():
            value[1] = 0
        retained = np.array([v[0] for v in self.occupied.values()]).reshape(-1, 3)
        return {
            "stamp_ns": stamp,
            "frame": BASE,
            "boxes_mm": self.fixed
            + known_objects.boxes(self.objects)
            + shadow_boxes(retained, PAD),
            "fixed_count": len(self.fixed),
            "known_object_count": len(self.objects),
            "known_objects": self.objects,
            "retained_box_count": len(shadow_boxes(retained, PAD)),
            "covered": True,
            "clear_count": 0,
            "unknown_between_rays": True,
            "measurement_failure": reason,
            "self_points": 0,
            "payload_points": 0,
            "human_points": 0,
            "occluded_points": 0,
            "known_object_points": 0,
        }

    def update(
        self, match, semantics, views, q, *, held=None, placed=None, temporal=None
    ):
        """Identity checks bind every semantic and geometric result to both RGBs."""
        ids = {v["camera_id"]: v for v in views}
        if set(ids) != {"chest", "wrist"} or len(views) != 2:
            raise ValueError("Both chest and wrist observations are required")
        stamps = [v["stamp_ns"] for v in views]
        if max(stamps) - min(stamps) > 40_000_000 or min(stamps) <= self.last:
            raise ValueError("Unsynchronized or repeated dual observation")
        if any(
            v["stamp_ns"] <= self.camera_stamps.get(v["camera_id"], 0) for v in views
        ):
            raise ValueError("A camera repeated its previous exposure")
        masks = {}
        for result in semantics["views"]:
            view = ids.get(result["camera_id"])
            if view is None or any(
                result[k] != view[k] for k in ("stamp_ns", "rgb_sha256")
            ):
                raise ValueError("Hand evidence belongs to another exposure")
            if not result["processed"] or result.get("human_mask") is None:
                raise ValueError("Complete human evidence is unavailable")
            mask = np.asarray(result["human_mask"])
            if mask.ndim != 2 or mask.dtype != np.bool_:
                raise ValueError("Invalid human mask")
            masks[result["camera_id"]] = mask
        if set(masks) != set(ids):
            raise ValueError("Missing camera hand evidence")
        for record in match["views"]:
            view = ids.get(record["camera_id"])
            if view is None or any(
                record[k] != view[k] for k in ("stamp_ns", "rgb_sha256")
            ):
                raise ValueError("Stereo evidence belongs to another exposure")
        if {v["camera_id"] for v in match["views"]} != set(ids):
            raise ValueError("Missing calibrated stereo view")
        points = np.asarray(match["xyz_base"], float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Invalid metric matches")
        if len(points) < 50:
            raise ValueError("Insufficient reciprocal matches; unknown space")
        human = np.zeros(len(points), bool)
        pixels = {}
        for name, view in ids.items():
            uv, z = project(points, view)
            pixels[name] = (uv, z)
            human |= mask_at(masks[name], uv) & (z > 0.0)
        # Human pixels remain foreign even when touching/overlapping the hull.
        own, payload, known, shadow = self.robot.ownership(
            points,
            q,
            np.asarray(ids["chest"]["base_from_optical"])[:3, 3],
            held,
            placed,
            payload_padding=0.006,
        )
        own &= ~human
        payload &= ~human
        known &= ~human
        known |= known_objects.ownership(points, self.objects) & ~human
        # A triangulated return hidden behind our known body in either source
        # camera cannot be a directly observed stereo surface. Retain UNKNOWN;
        # do not turn its wrong range into an orange obstacle or free space.
        for view in ids.values():
            shadow |= self.robot.ownership(
                points,
                q,
                np.asarray(view["base_from_optical"])[:3, 3],
                held,
                placed,
                payload_padding=0.006,
            )[3]
        shadow &= ~human
        static = self.tree.query(points)[0] <= 0.018
        inside = np.all((points > ROI[0]) & (points < ROI[1]), axis=1)
        foreign = inside & ~(own | payload | known | shadow) & (~static | human)
        self.point_labels = np.zeros(len(points), np.uint8)
        self.point_labels[own] = 1
        self.point_labels[payload] = 2
        self.point_labels[known] = 6
        self.point_labels[shadow] = 5
        self.point_labels[foreign] = 4
        self.point_labels[human] = 3
        # Pair correspondences outside known background remain uncertain, not
        # silently deleted. The bounded patch records what the cameras measured.
        cells = np.floor(points[foreign] / CELL).astype(int)
        updated = set()
        for cell in np.unique(cells, axis=0):
            key = tuple(cell)
            part = points[foreign][np.all(cells == cell, axis=1)]
            # Sparse isolated returns are retained; no count threshold may
            # silently remove a small finger or unknown object.
            self.occupied[key] = [part.mean(0), 0]
            updated.add(key)
        # Clear an old cell only through measured background rays, never merely
        # because the detector or reconstruction omitted it in a later frame.
        for key, value in list(self.occupied.items()):
            if key in updated:
                continue
            previous = value[0][None]
            clear = False
            for name, view in ids.items():
                uv, z = project(previous, view)
                current_uv, current_z = pixels[name]
                farther = (np.linalg.norm(current_uv - uv, axis=1) <= 2.0) & (
                    current_z > z + 0.025
                )
                eye = np.asarray(view["base_from_optical"])[:3, 3]
                blocked = np.logical_or.reduce(
                    self.robot.ownership(previous, q, eye, held, placed)
                )
                if farther.any() and not blocked[0] and not mask_at(masks[name], uv)[0]:
                    clear = True
                    break
            value[1] = value[1] + 1 if clear else 0
            if value[1] >= 3:
                del self.occupied[key]
        retained = np.array(
            [v[0] for k, v in self.occupied.items() if k not in updated]
        ).reshape(-1, 3)
        live = np.array(
            [v[0] for k, v in self.occupied.items() if k in updated]
        ).reshape(-1, 3)
        live_boxes = shadow_boxes(live, PAD)
        temporal_info = None
        if temporal is not None:
            from sim3d.temporal_fusion import envelope

            live_boxes, temporal_info = envelope(temporal, views, q, live, live_boxes)
        boxes = (
            self.fixed
            + known_objects.boxes(self.objects)
            + live_boxes
            + shadow_boxes(retained, PAD)
        )
        bounds(boxes)
        self.clear_count = self.clear_count + 1 if not len(self.occupied) else 0
        self.last = min(stamps)
        self.camera_stamps = {v["camera_id"]: v["stamp_ns"] for v in views}
        return (
            {
                "stamp_ns": self.last,
                "frame": BASE,
                "boxes_mm": boxes,
                "fixed_count": len(self.fixed),
                "known_object_count": len(self.objects),
                "known_objects": self.objects,
                "covered": False,
                "clear_count": self.clear_count,
                "retained_box_count": len(shadow_boxes(retained, PAD)),
                "self_points": int(own.sum()),
                "payload_points": int(payload.sum()),
                "human_points": int(human.sum()),
                "occluded_points": int(shadow.sum()),
                "known_object_points": int(known.sum()),
                "payload_filter_margin_mm": 6,
                "foreground": int(foreign.sum()),
                "known": int(static.sum()),
                "payload_shadow": int(payload.sum()),
                "residual_mm": None,
                "camera_ids": list(ids),
                "matched_points": len(points),
                "unknown_between_rays": True,
                "temporal_decoder": temporal_info,
            },
            points,
            foreign,
        )


def hand_route_overlap(points, views, semantics):
    """A hand silhouette without range is an unknown 3-D viewing cone.

    Test actual swept geometry against the cone in either camera. A negative
    mask is not a declaration that the whole workspace is clear.
    """
    hits = []
    for view, result in zip(views, semantics["views"], strict=True):
        if view["camera_id"] != result["camera_id"]:
            raise ValueError("Unordered semantic pair")
        uv, z = project(np.asarray(points), view)
        if not result["processed"] or result.get("human_mask") is None:
            raise ValueError("Complete human evidence is unavailable")
        hit = mask_at(result["human_mask"], uv) & (z > 0.12) & (z < 1.5)
        hits.append(
            {
                "camera_id": view["camera_id"],
                "swept_hits": int(hit.sum()),
                "human_pixels": int(result["human_mask"].sum()),
            }
        )
    return hits
