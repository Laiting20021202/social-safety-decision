"""A single visible, stationary change is kept out along its entire line of sight."""

from dataclasses import dataclass
from itertools import product

import numpy as np

# Margins at monitor resolution and in the collision world. These are not a
# measured human stopping distance. An incomplete or moving silhouette waits.
BORDER_PX = 8
PAD_M = 0.025
SIZE = (320, 180)


@dataclass
class Region:
    box: tuple
    pixels: np.ndarray
    image: np.ndarray

    @classmethod
    def observe(cls, change):
        if not change:
            return None
        details, (_, image, _, mask, pixels) = change
        x, y, w, h = details["bbox_xywh"]
        pad = BORDER_PX
        if (
            x < pad
            or y < pad
            or x + w + pad > SIZE[0]
            or y + h + pad > SIZE[1]
            or min(w, h) < 6
            or w * h > 0.05 * mask.size
            or details["area_px"] < 0.5 * w * h
            or np.count_nonzero(pixels) != details["area_px"]
            or mask.mean() > 0.72
            or mask[y - pad : y + h + pad, x - pad : x + w + pad].any()
        ):
            return None
        return cls((x, y, w, h), pixels, image)

    def observable(self, camera, *, clearing):
        """Require a view of the previous footprint before retiring a keep-out."""
        x, y, w, h = self.box
        pad = BORDER_PX
        if camera.observed_mask[y - pad : y + h + pad, x - pad : x + w + pad].any():
            return False
        # A partial silhouette can shrink below the detector's area threshold.
        return not clearing or not camera.observed_changes[y : y + h, x : x + w].any()

    def matches(self, other):
        if other is None or max(abs(a - b) for a, b in zip(self.box, other.box)) > 1:
            return False
        union = self.pixels | other.pixels
        if np.count_nonzero(self.pixels & other.pixels) < 0.95 * np.count_nonzero(
            union
        ):
            return False
        # Always compare to the first stationary observation. Slow motion
        # cannot accumulate by redefining the object at each callback.
        inside = union != 0
        diff = np.abs(self.image[inside].astype(int) - other.image[inside])
        return bool(diff.mean() <= 5 and diff.max() <= 26)


class ObservationWindow:
    """Require distinct post-brake frames from both cameras for a new scene."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.first = self.last = None
        self.count = 0
        self.region = None

    def add(self, stamps, region):
        if stamps is None:
            self.reset()
            return False
        if self.last is not None:
            same = (
                self.region.matches(region)
                if self.region is not None
                else region is None
            )
            if not same or any(
                b < a or b - a > 220_000_000 for a, b in zip(self.last, stamps)
            ):
                self.reset()
            elif any(a == b for a, b in zip(self.last, stamps)):
                return False
        if self.first is None:
            self.first, self.region = stamps, region
        self.last = stamps
        self.count += 1
        duration = 1_000_000_000 if region is not None else 700_000_000
        return (
            self.count >= 6
            and min(b - a for a, b in zip(self.first, stamps)) >= duration
        )


def volumes(chest, rectangle):
    """Enclose all four corner rays in overlapping optical-axis slabs."""
    roi = np.asarray(rectangle, dtype=float)
    if roi.shape != (4,) or not np.isfinite(roi).all():
        raise ValueError("bad RGB obstacle bounds")
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > SIZE[0] or y + h > SIZE[1]:
        raise ValueError("RGB obstacle outside monitor")
    matrix = np.asarray(chest["K"], dtype=float).copy()
    tf = np.asarray(chest["base_from_chest"], dtype=float)
    if (
        matrix.shape != (3, 3)
        or tf.shape != (4, 4)
        or not np.isfinite(matrix).all()
        or not np.isfinite(tf).all()
        or min(matrix[0, 0], matrix[1, 1]) <= 0
    ):
        raise ValueError("bad chest calibration")
    matrix[:2] *= (np.asarray(SIZE) / np.asarray(chest["size"])[::-1])[:, None]
    u, v = (x - BORDER_PX, x + w + BORDER_PX), (y - BORDER_PX, y + h + BORDER_PX)
    rays = np.asarray([[a, b, 1.0] for a, b in product(u, v)]) @ np.linalg.inv(matrix).T
    rotation = tf[:3, :3]
    # Start at the optical origin. Two metres exceeds the reach of the
    # V10 arms, wrist mount and carried package in this fixed-base cell.
    for near, far in zip(np.arange(20) * 0.1, np.arange(1, 21) * 0.1):
        corners = np.vstack((near * rays, far * rays))
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        yield (tf[:3, 3] + rotation @ ((lo + hi) * 0.5), hi - lo + 2 * PAD_M, rotation)


def pouch_check(chest, rectangle):
    """Check the pouch against RGB slabs while it still touches the feed table."""
    slabs = list(volumes(chest, rectangle))
    axes = slabs[0][2].T
    centers = np.array([center for center, _, _ in slabs])
    half = 0.5 * np.array([size for _, size, _ in slabs])

    def clear(pose):
        offset = (pose[:3, 3] - centers) @ axes.T
        extent = np.abs(axes @ pose[:3, :3]) @ np.array([0.020, 0.075, 0.100])
        return bool(np.all(np.any(np.abs(offset) > half + extent, axis=1)))

    return clear


def sync_obstacle(task, rectangle):
    """One ID, replaced or explicitly removed. Preserve all other fixtures."""
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene
    from planner import BASE, box

    roi = None if rectangle is None else tuple(rectangle)
    if getattr(task, "rgb_obstacle", None) == roi:
        return
    obj = CollisionObject(id="chest_rgb_obstacle")
    obj.header.frame_id = BASE
    if roi is None:
        obj.operation = CollisionObject.REMOVE
    else:
        obj.operation = CollisionObject.ADD
        for center, dimensions, rotation in volumes(task.req["chest"], roi):
            slab = box(obj.id, center, dimensions, rotation=rotation)
            obj.primitives.extend(slab.primitives)
            obj.primitive_poses.extend(slab.primitive_poses)
    request = ApplyPlanningScene.Request()
    request.scene.is_diff = request.scene.robot_state.is_diff = True
    request.scene.world.collision_objects = [obj]
    if roi is not None:
        # MoveIt drops an object's ACM entry on REMOVE. Restore only the
        # fixed optical origin / pedestal pair atomically with each ADD.
        # All moving links, the wrist mount and carried pouch stay checked.
        request.scene.allowed_collision_matrix = task.pedestal_matrix((obj.id,))
    if not task.call(ApplyPlanningScene, request).success:
        raise RuntimeError("MoveIt refused RGB obstacle update")
    task.rgb_obstacle = roi
