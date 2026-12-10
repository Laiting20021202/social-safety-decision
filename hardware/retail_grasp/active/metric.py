"""Base-frame temporal collision evidence. No ROS, rendering, or motor IO."""

import base64
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

from kinematics import Model
from route import JOINTS, LEFT_FINGER, SHELF

BASE = "openarm_body_link0"
SHAPE = (120, 160)
GRID = (48, 64, 32)
MODEL_BAND = 0.006


def array(data, dtype, shape):
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(data, validate=True), n + 1)
    if not decoder.eof or decoder.unused_data or len(raw) != n:
        raise ValueError("Bad pointmap length")
    return np.frombuffer(raw, dtype).reshape(shape)


def depth(value):
    return array(value, "<u2", SHAPE) * 0.001


class SelfFilter:
    """Remove measured returns in the V10 link hulls, never entire sight lines."""

    def __init__(self, model, links):
        self.model, self.links = model, links
        self.mesh = [
            (name, v.min(axis=0), v.max(axis=0), ConvexHull(v).equations)
            for name, v in links
        ]

    @classmethod
    def load(cls, xml, root):
        from active.vision import vertices

        return cls(Model(xml), vertices(xml, root))

    def ownership(
        self, points, joints, origin, held=None, placed=None, *, payload_padding=0.0
    ):
        """Separate the robot, its carried and placed payloads, and occluded rays."""
        if not np.isfinite(payload_padding) or not 0 <= payload_padding <= 0.012:
            raise ValueError("Invalid payload filtering margin")
        arm = self.mask(points, joints)
        hidden = self.mask(points, joints, origin) & ~arm
        payload = np.zeros(len(points), bool)
        if held is not None:
            frames = self.model.frames(dict(zip((*JOINTS, LEFT_FINGER), joints)))
            pose = np.linalg.solve(frames[BASE], frames[SHELF["tip_link"]]) @ held
            local = (points - pose[:3, 3]) @ pose[:3, :3]
            half = np.array([0.020, 0.075, 0.100]) + payload_padding
            payload = np.all(abs(local) <= half, axis=1) & ~arm
            hidden |= occluded(points, origin, pose, half) & ~payload
        placed_return = np.zeros(len(points), bool)
        if placed is not None:
            box = np.asarray(placed, float)
            if (
                box.shape != (2, 3)
                or not np.isfinite(box).all()
                or (box[1] <= box[0]).any()
            ):
                raise ValueError("Invalid placed payload envelope")
            placed_return = (
                np.all((points >= box[0]) & (points <= box[1]), axis=1)
                & ~arm
                & ~payload
            )
        return arm, payload, placed_return, hidden & ~(arm | payload | placed_return)

    def mask(self, points, joints, origin=None):
        q = np.asarray(joints, float)
        if q.shape != (16,) or not np.isfinite(q).all():
            raise ValueError("Invalid joint feedback for self-filter")
        frames = self.model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
        base = np.linalg.inv(frames[BASE])
        inside = np.zeros(len(points), bool)
        for name, lo, hi, planes in self.mesh:
            T = base @ frames[name]
            c = T[:3, :3] @ ((lo + hi) / 2) + T[:3, 3]
            h = abs(T[:3, :3]) @ ((hi - lo) / 2 + MODEL_BAND)
            if origin is None:
                ids = np.flatnonzero((~inside) & np.all(abs(points - c) <= h, axis=1))
            else:
                bound = T.copy()
                bound[:3, 3] = c
                ids = np.flatnonzero(
                    (~inside)
                    & occluded(points, origin, bound, (hi - lo) * 0.5 + MODEL_BAND)
                )
            if len(ids):
                local = (points[ids] - T[:3, 3]) @ T[:3, :3]
                # Half spaces of the convex collision mesh, in link coordinates.
                if origin is None:
                    inside[ids] = np.all(
                        local @ planes[:, :3].T + planes[:, 3] <= MODEL_BAND, axis=1
                    )
                else:
                    eye = (origin - T[:3, 3]) @ T[:3, :3]
                    allowance = MODEL_BAND - planes[:, 3] - eye @ planes[:, :3].T
                    slope = (local - eye) @ planes[:, :3].T
                    parallel = abs(slope) < 1e-10
                    t = allowance / np.where(parallel, 1.0, slope)
                    near = np.max(np.where(slope < -1e-10, t, -np.inf), axis=1)
                    far = np.min(np.where(slope > 1e-10, t, np.inf), axis=1)
                    inside[ids] = (np.maximum(0.0, near) <= np.minimum(1.0, far)) & ~(
                        parallel & (allowance < 0)
                    ).any(axis=1)
        return inside


def occluded(points, origin, pose, half):
    # Intersect the finite segment, not its extension beyond a foreground return.
    eye = (origin - pose[:3, 3]) @ pose[:3, :3]
    ray = (points - origin) @ pose[:3, :3]
    parallel = abs(ray) < 1e-10
    divisor = np.where(parallel, 1.0, ray)
    a, b = (-half - eye) / divisor, (half - eye) / divisor
    near = np.max(np.where(parallel, -np.inf, np.minimum(a, b)), axis=1)
    far = np.min(np.where(parallel, np.inf, np.maximum(a, b)), axis=1)
    return (np.maximum(near, 0.0) <= np.minimum(far, 1.0)) & ~(
        parallel & (abs(eye) > half)
    ).any(axis=1)


def clusters(xyz, labels, pad, *, support=None):
    """Compact supported 3-D cells, preserving separate surfaces at different ranges."""
    if not len(xyz):
        return [], 0
    cell = 0.0125
    idx = np.floor((xyz - [0.1, -0.44, 0.08]) / cell).astype(int)
    cells, inv, count = np.unique(idx, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    valid = np.all((cells >= 0) & (cells < GRID), axis=1)
    semantic = np.zeros(len(cells), bool)
    semantic[valid] = labels[tuple(cells[valid].T)] != 0
    # A learned label can reinforce sparse geometric returns. Hallucinated
    # labels alone never create or clear a collision volume.
    keep = (count >= 3) | (semantic & (count >= 2))
    if not keep.any():
        return [], 0
    selected = np.flatnonzero(keep)
    a, b = cKDTree(cells[keep]).query_pairs(1.74, output_type="ndarray").T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(selected),) * 2)
    n, group = connected_components(graph, directed=False)
    boxes = []
    for i in range(n):
        ids = selected[group == i]
        if count[ids].sum() < 10:
            continue
        selected_points = np.isin(inv, ids)
        pts = xyz[selected_points]
        if support is not None:
            support[selected_points] = True
        # Bound surface patches independently so gaps in a bent object stay open.
        patches = np.floor((pts - pts.min(0)) / 0.08).astype(int)
        _, bins = np.unique(patches, axis=0, return_inverse=True)
        for j in range(int(bins.max()) + 1):
            part = pts[bins.reshape(-1) == j]
            boxes.append(
                np.r_[
                    np.floor((part.min(0) - pad) * 1000),
                    np.ceil((part.max(0) + pad) * 1000),
                ]
                .astype(int)
                .tolist()
            )
    return boxes, int(semantic[inv].sum())


def foreground_depth(reference, depth, support, error):
    """Remove slowly varying depth bias while retaining local 3-D protrusions."""
    residual = reference - depth
    weight = gaussian_filter(support.astype(float), 5)
    filtered = gaussian_filter(
        np.where(support, np.clip(residual, -0.08, 0.08), 0.0), 5
    )
    # Compensate bias only where enough neighbors have a measured t0 surface.
    # This changes foreground selection, leaving the spatial coordinates intact.
    bias = np.divide(filtered, weight, out=np.zeros_like(filtered), where=weight > 0.28)
    return support & (residual - np.maximum(bias, 0.0) > max(0.035, 2 * error))


def bounds(boxes):
    if not isinstance(boxes, list) or len(boxes) > 96:
        raise ValueError("Invalid number of Temporal boxes")
    if not boxes:
        return np.empty((0, 2, 3))
    raw = np.asarray(boxes)
    if (
        raw.shape != (len(boxes), 6)
        or raw.dtype.kind not in "iu"
        or (raw < -1500).any()
        or (raw > 1500).any()
    ):
        raise ValueError("Invalid base-frame millimetres")
    b = raw.reshape(-1, 2, 3) * 0.001
    if (b[:, 1] <= b[:, 0]).any() or (b[:, 1] - b[:, 0] > 0.30).any():
        raise ValueError("Invalid Temporal extents")
    return b


def shadow_boxes(points, pad):
    """Bound previously supported occupancy whose original rays are now blocked."""
    if not len(points):
        return []
    _, group = np.unique(np.floor(points / 0.08), axis=0, return_inverse=True)
    boxes = []
    for index in np.unique(group):
        part = points[group == index]
        lo, hi = part.min(0) - pad, part.max(0) + pad
        boxes.append(
            np.r_[np.floor(lo * 1000), np.ceil(hi * 1000)].astype(int).tolist()
        )
    return boxes


class World:
    """Register each RGB pointmap to static t0 support in the fixed camera."""

    def __init__(self, reference, robot):
        self.robot = robot
        self.z0 = depth(reference["anchor_mm"])
        pred = depth(reference["predicted_mm"])
        self.known = (self.z0 > 0.16) & (self.z0 < 1.5) & (abs(pred - self.z0) < 0.055)
        K = np.asarray(reference["K"], float)
        T = np.asarray(reference["base_from_chest"], float)
        if (
            K.shape != (3, 3)
            or T.shape != (4, 4)
            or not np.isfinite(K).all()
            or not np.isfinite(T).all()
            or min(K[0, 0], K[1, 1]) <= 0
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
        ):
            raise ValueError("Missing calibrated optical frame")
        v, u = np.indices(SHAPE)
        self.rays = (
            np.stack((2 * u, 2 * v, np.ones_like(u)), 2)
            @ np.linalg.inv(K).T
            @ T[:3, :3].T
        )
        self.origin = T[:3, 3]
        self.last = 0
        self.previous = np.zeros(SHAPE, bool)
        self.last_full_stamp = None
        self.last_full_scale = None
        self.occupied_z = np.zeros(SHAPE)
        self.occupied_error = np.zeros(SHAPE)
        self.free_hits = np.zeros(SHAPE, "u1")
        self.clear_count = 0
        self.fixed = []

    def register_static(self, q, roi):
        """Keep measured t0 clutter in a surveyed free-space ROI for the whole trial."""
        points = self.rays * self.z0[:, :, None] + self.origin
        lo, hi = np.asarray(roi, float)
        keep = (self.z0 > 0.16) & np.all((points > lo) & (points < hi), axis=2)
        xyz = points[keep]
        xyz = xyz[~self.robot.mask(xyz, q)]
        self.fixed, _ = clusters(xyz, np.zeros(GRID, "u1"), 0.0125)
        bounds(self.fixed)

    def update(self, item, q, *, held=None, placed=None):
        stamp = item["stamp_ns"]
        if type(stamp) is not int or stamp <= self.last:
            raise ValueError("Out-of-order Temporal observation")
        if stamp - self.last > 1_000_000_000:
            self.clear_count = 0
            self.free_hits.fill(0)
        self.last = stamp
        z = depth(item["optical_mm"])
        labels = array(item["labels"], "u1", GRID)
        if labels.max() > 2:
            raise ValueError("Unknown Temporal class")
        seen = self.known & (z > 0.16) & (z < 1.5)
        support = seen
        partial = seen.sum() < 0.75 * self.known.sum()
        explained = 0
        if partial and self.last_full_stamp is not None and stamp - self.last_full_stamp <= 1_000_000_000:
            # Only credit missing t0 rays actually blocked by measured robot
            # geometry. Keep the unobserved cells unknown for clearance.
            anchor = self.rays[self.known] * self.z0[self.known, None] + self.origin
            hidden = np.zeros_like(seen)
            hidden[self.known] = np.logical_or.reduce(
                self.robot.ownership(anchor, q, self.origin, held, placed)
            )
            explained = int((hidden & ~seen).sum())
            support = seen & ~hidden
        if (support.sum() < 500 or seen.sum() + explained < .75 * self.known.sum()
                or partial and support.sum() < .5 * self.known.sum()):
            raise ValueError("Insufficient measured support for 3-D registration")
        measured, pred = self.z0[support], z[support]
        ratios = measured / pred
        scale = np.median(ratios)
        for _ in range(3):
            good = abs(measured - pred * scale) < 0.028
            if good.sum() < max(350, len(pred) * 0.5):
                raise ValueError("No stable scale consensus")
            scale = np.median(ratios[good])
        if not 0.45 <= scale <= 2.2:
            raise ValueError("Unstable metric scale")
        error = float(np.quantile(abs(measured[good] - pred[good] * scale), 0.9))
        if partial and abs(scale / self.last_full_scale - 1) > .025:
            raise ValueError("Occluded registration disagrees with the last complete view")
        z *= scale
        xyz = self.rays * z[:, :, None] + self.origin
        own, payload, known_payload, shadow = (np.zeros_like(seen) for _ in range(4))
        own[seen], payload[seen], known_payload[seen], shadow[seen] = (
            self.robot.ownership(xyz[seen], q, self.origin, held, placed)
        )
        obscured = own | payload | known_payload | shadow
        front = foreground_depth(self.z0, z, seen & ~obscured, error)
        supported = np.zeros(int(front.sum()), bool)
        boxes, votes = clusters(xyz[front], labels, 0.0125 + error, support=supported)
        bounds(self.fixed + boxes)
        observed = np.zeros_like(front)
        observed[front] = supported
        clearance = max(0.025, 2 * error)
        previous = self.previous & ~observed
        # Ask whether the viewing ray can still reach the last occupied depth.
        # A robot surface behind that depth does not hide the former obstacle.
        visible = previous & seen & (z > self.occupied_z + clearance)
        test_points = (
            self.origin
            + self.rays[visible] * (self.occupied_z[visible] + clearance)[:, None]
        )
        if len(test_points):
            ownership = self.robot.ownership(test_points, q, self.origin, held, placed)
            visible[visible] = ~np.logical_or.reduce(ownership)
        self.free_hits[~visible] = 0
        self.free_hits[visible] += 1
        self.previous[self.free_hits >= 3] = False
        self.occupied_z[observed] = z[observed]
        self.occupied_error[observed] = error
        self.previous |= observed
        retained = self.previous & ~observed
        occupied = (
            self.rays[retained] * self.occupied_z[retained][:, None] + self.origin
        )
        pad = 0.0125 + max(error, self.occupied_error[retained].max(initial=0.0))
        retained_boxes = shadow_boxes(occupied, pad)
        combined = self.fixed + boxes + retained_boxes
        bounds(combined)
        if not partial:
            self.last_full_stamp, self.last_full_scale = stamp, scale
        clear = not partial and not boxes and not np.any(retained & ~visible)
        self.clear_count = self.clear_count + 1 if clear else 0
        return {
            "stamp_ns": stamp,
            "frame": BASE,
            "boxes_mm": combined,
            "fixed_count": len(self.fixed),
            "covered": bool(partial),  # Keep the overlay, never authorize from missing rays.
            "retained_box_count": len(retained_boxes),
            "clear_count": self.clear_count,
            "scale": round(float(scale), 5),
            "residual_mm": round(1000 * error, 2),
            "known": int(seen.sum()),
            "occlusion_recovery": bool(partial),
            "explained_missing": explained,
            "registration_support": int(support.sum()),
            "self_points": int(own.sum()),
            "payload_points": int(payload.sum()),
            "placed_points": int(known_payload.sum()),
            "occluded_points": int(shadow.sum()),
            "previous_unknown": int((retained & ~visible).sum()),
            # Keep this published counter for comparison with earlier runs.
            "payload_shadow": int((shadow | payload).sum()),
            "foreground": int(front.sum()),
            "learned_support": votes,
        }


def sync_scene(task, snapshot):
    """Replace just the metric obstacle group. Never edit fixed fixtures or ACM."""
    from moveit_msgs.msg import CollisionObject
    from moveit_msgs.srv import ApplyPlanningScene
    from planner import box

    stamp = snapshot["stamp_ns"]
    if (
        snapshot["frame"] != BASE
        or snapshot["capture_sha256"] != task.req["capture_sha256"]
        or type(stamp) is not int
        or stamp < getattr(task, "temporal_stamp", 1)
        or snapshot["covered"] is not False
    ):
        raise ValueError("Unverified or occluded Temporal scene")
    boxes = snapshot["boxes_mm"]
    geometry = bounds(boxes)
    previous = getattr(task, "temporal_boxes", None)
    if not boxes and snapshot.get("clear_count", 0) < 3:
        raise ValueError("Waiting for distinct clear Temporal observations")
    if previous != boxes and stamp == getattr(task, "temporal_stamp", None):
        raise ValueError("Conflicting Temporal scene")
    if previous != boxes:
        obj = CollisionObject(id="temporal_workspace")
        obj.header.frame_id = BASE
        obj.operation = CollisionObject.ADD if boxes else CollisionObject.REMOVE
        for a, b in geometry:
            part = box(obj.id, (a + b) / 2, b - a)
            obj.primitives.extend(part.primitives)
            obj.primitive_poses.extend(part.primitive_poses)
        if boxes or previous:
            req = ApplyPlanningScene.Request()
            req.scene.is_diff = req.scene.robot_state.is_diff = True
            req.scene.world.collision_objects = [obj]
            if not task.call(ApplyPlanningScene, req).success:
                raise RuntimeError("MoveIt rejected Temporal geometry")
        task.temporal_boxes = boxes
    task.temporal_stamp = stamp
