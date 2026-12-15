"""Test metric obstacles or legacy sight lines against a checked trajectory."""

from functools import cached_property
from itertools import product

import cv2
import numpy as np

from active.background import ALARM_AREA
from active.obstacle import BORDER_PX, PAD_M, SIZE, volumes
from route import JOINTS, LEFT_FINGER, SHELF

# curve_samples limits total angular travel per interval to 0.012 rad.
# A 2 m reach bound plus 1 mm of finger motion gives a 25 mm interpolation
# allowance. The RGB ray slabs separately include their calibration margin.
SAMPLE_MARGIN = 0.025
# 26-DOP. Diagonal separating axes keep the tilted wrist camera's empty
# bounding-box corners from occupying every ray at the chest optical origin.
AXES = np.array([v for v in product((-1, 0, 1), repeat=3) if v > (0, 0, 0)], float)
AXES /= np.linalg.norm(AXES, axis=1)[:, None]


def occupied_cells_overlap(points, cell_half, centers, rotations, half, interpolation):
    """Test each cell against its candidate oriented part in the base frame."""
    base_axes = np.broadcast_to(np.eye(3), rotations.shape)
    part_axes = rotations.transpose(0, 2, 1)
    cross = np.cross(base_axes[:, :, None], part_axes[:, None, :]).reshape(-1, 9, 3)
    axes = np.concatenate((base_axes, part_axes, cross), axis=1)
    extent = (abs(axes @ rotations) @ half[:, :, None])[..., 0]
    extent += cell_half * abs(axes).sum(axis=2)
    extent += interpolation[:, None] * np.linalg.norm(axes, axis=2)
    distance = abs((axes @ (points-centers)[:, :, None])[..., 0])
    return (distance <= extent + 1e-9).all(axis=1)


def hand_planes(k, rect, shape):
    """Bound the observed palm and fingers separately from their swept image."""
    if shape is None:
        return None
    data = np.asarray(shape, float)
    if data.shape != (22, 2) or not np.isfinite(data).all():
        raise ValueError("Invalid hand landmarks")
    points, shift = data[:21], data[-1]
    if np.ptp(points, axis=0).min() < 2:
        return None
    future = points + shift
    lo = np.maximum(0, np.floor(np.minimum(points, future).min(axis=0)))
    hi = np.minimum(SIZE, np.ceil(np.maximum(points, future).max(axis=0)))
    if not np.array_equal(np.r_[lo, hi - lo], rect):
        raise ValueError("Hand forecast and landmarks disagree")
    if np.any(points <= 0) or np.any(points >= SIZE):
        # Do not classify the predicted displacement as observed contact.
        # Keep rectangular bounds, open towards every clipped image edge.
        def rectangle(lower, upper):
            faces = [k[2]]
            for j in range(2):
                if lower[j] > 0:
                    faces.append(k[j] - (lower[j] - BORDER_PX) * k[2])
                if upper[j] < SIZE[j]:
                    faces.append((upper[j] + BORDER_PX) * k[2] - k[j])
            return np.array(faces)
        return (rectangle(np.floor(points.min(0)), np.ceil(points.max(0))),
                rectangle(lo, hi))
    # Extra separating planes reject the empty corners of a diagonal
    # sweep. Preserve the rectangular pixel margin and metric padding.
    axes = np.array([[1,0], [0,1], [-1,0], [0,-1], [1,1], [-1,-1], [1,-1], [-1,1]])
    upper = (points @ axes.T).max(axis=0) + (BORDER_PX + 1) * abs(axes).sum(axis=1)
    def planes(b):
        return np.vstack((b[:, None] * k[2] - axes @ k[:2], k[2]))
    return planes(upper), planes(upper + np.maximum(0, axes @ shift))


class RouteSweep:
    """Union of optical-frame boxes, bound to one checked command profile."""

    def __init__(self, project, chest, points, carrying):
        self.project = project
        self.chest = chest
        self.optical = np.linalg.inv(np.asarray(chest["base_from_chest"], float))
        links = list(project.links)  # Includes the wrist camera hull.
        self.payload_corners = None
        payload_half = np.array([0.020, 0.075, 0.100])
        if carrying:
            from active.vision import CORNERS

            cuboid = CORNERS * payload_half
            pose = project.bag.copy()
            self.payload_corners = cuboid @ pose[:3, :3].T
            links.append((SHELF["tip_link"], self.payload_corners + pose[:3, 3]))
        self.names = [n for n, _ in links]
        self.components = self.names.copy()
        if carrying:
            self.components[-1] = "carried_pouch"
        # Projection appends the camera hull after the native collision meshes.
        if self.names.count("openarm_left_hand") > 1:
            idx = len(self.names) - 1 - self.names[::-1].index("openarm_left_hand")
            self.components[idx] = "wrist_camera"
        lo = np.stack([np.min(v, axis=0) for _, v in links])
        hi = np.stack([np.max(v, axis=0) for _, v in links])
        self.center, self.half = (lo + hi) * 0.5, (hi - lo) * 0.5
        self.voxel_half = self.half.copy()
        self.voxel_rotation = np.repeat(np.eye(3)[None], len(links), axis=0)
        if carrying:
            # Keep the registered pouch orientation for the occupancy check.
            # Its enclosing TCP-aligned box is suitable for the coarse filter.
            self.voxel_half[-1] = payload_half
            self.voxel_rotation[-1] = pose[:3, :3]
        poses = np.asarray(points, dtype=float)
        if (
            poses.ndim != 2
            or poses.shape[1] != 15
            or not len(poses)
            or not np.isfinite(poses).all()
        ):
            raise ValueError("missing validated arm profile")
        self.samples = len(poses)
        self.voxel_margins = np.full(self.samples, SAMPLE_MARGIN)
        self.joints = poses[:, :14].copy()
        self.held_observer = False
        self.times = None
        self.sent_time = 0.0
        # Group successive boxes for the same link. This can only enlarge
        # the forbidden volume. Each block overlaps the next by one pose.
        chunks = []
        parts = [self.optical_parts(q) for q in poses]
        self.parts = tuple(np.stack(values) for values in zip(*parts))
        self.part_bounds = np.array([self.limits(*part) for part in parts])
        for i in range(0, len(poses), 24):
            block = self.part_bounds[i : i + 25]
            chunks.append(np.stack((block[:, 0].min(axis=0), block[:, 1].max(axis=0))))
        self.bounds = np.concatenate(chunks, axis=1)
        if not np.isfinite(self.bounds).all():
            raise ValueError("invalid swept volume")

    def hand_envelope(self, left, *, detailed=False):
        """Display a coarser enclosure of the hand, fingers and payload in camera axes."""
        side = "openarm_left_" if left else "openarm_right_"
        keep = [
            i
            for i, n in enumerate(self.names)
            if n.startswith(side)
            and ("finger" in n or "hand" in n or n == SHELF["tip_link"])
        ]
        if not keep:
            return []
        axes = [int(np.argmax(AXES @ v)) for v in np.eye(3)]
        boxes = self.bounds.reshape(2, -1, len(self.names), len(AXES))[:, :, keep, :][
            :, :, :, axes
        ]
        result = []
        if detailed:
            # Display each physical part separately. Strip only the sampling
            # allowance from the drawing. Collision queries keep it in full.
            n = min(max(1, 160 // len(keep)), boxes.shape[1])
            for block in np.array_split(boxes, n, axis=1):
                lows = block[0].min(axis=0) + SAMPLE_MARGIN
                highs = block[1].max(axis=0) - SAMPLE_MARGIN
                for lo, hi in zip(lows, highs):
                    result.append(
                        np.r_[np.floor(lo * 1000), np.ceil(hi * 1000)]
                        .astype(int)
                        .tolist()
                    )
            return result
        for block in np.array_split(boxes, min(10, boxes.shape[1]), axis=1):
            lo, hi = block[0].min(axis=(0, 1)), block[1].max(axis=(0, 1))
            result.append(
                np.r_[np.floor(lo * 1000), np.ceil(hi * 1000)].astype(int).tolist()
            )
        return result

    def optical_parts(self, q):
        frames = self.project.model.frames(
            dict(zip((*JOINTS, LEFT_FINGER), [*q, self.project.lf]))
        )
        camera = self.optical @ np.linalg.inv(frames["openarm_body_link0"])
        transforms = camera @ np.stack([frames[n] for n in self.names])
        rotations = transforms[:, :3, :3]
        center = (rotations @ self.center[:, :, None])[:, :, 0] + transforms[:, :3, 3]
        return center, rotations

    def at(self, q):
        return self.limits(*self.optical_parts(q))

    def limits(self, center, rotations):
        extent = (np.abs(AXES @ rotations) @ self.half[:, :, None])[
            :, :, 0
        ] + SAMPLE_MARGIN
        mid = center @ AXES.T
        return np.stack((mid - extent, mid + extent))

    def remaining_parts(self, q):
        """Retain the earliest compatible sample, including repeated poses.

        Keep every future return and a one-sample interpolation overlap.
        A deviation outside the tracking envelope invalidates progress.
        """
        from tracking import MAX_LEAD

        if self.times is None or self.sent_time <= 0:
            return self.parts
        # Never discard an unissued knot even when feedback is far ahead.
        end = int(np.searchsorted(self.times, self.sent_time, side="right"))
        delta = np.max(np.abs(self.joints[:end] - np.asarray(q)[:14]), axis=1)
        nearby = np.flatnonzero(delta <= MAX_LEAD + 0.012)
        start = max(0, int(nearby[0]) - 1) if nearby.size else 0
        return tuple(component[start:] for component in self.parts)

    def stationary_intersection(self, hand):
        """Check the entire candidate, including the suffix beyond the forecast."""
        corners = np.array(list(product(*zip(*hand["box"]))))
        points = (corners @ self.optical[:3, :3].T + self.optical[:3, 3]) @ AXES.T
        lo, hi = points.min(0) - .035, points.max(0) + .035
        return bool(((self.bounds[0] <= hi) & (self.bounds[1] >= lo)).all(axis=1).any())

    def temporal_intersection(self, hands, q, age):
        """Base-frame 3D veto in addition to both camera projections."""
        from active.hand_forecast import HORIZON, forecast

        if self.times is None or len(self.times) != self.samples:
            raise ValueError("Untimed hand route")
        keep = np.array([n.startswith("openarm_right_") or n == "carried_pouch"
                         for n in self.components])
        if not keep.any():
            raise ValueError("Missing working arm")
        base = np.linalg.inv(self.optical)

        def boxes(center, rot):
            mid = center[..., keep, :] @ base[:3, :3].T + base[:3, 3]
            half = (abs(base[:3, :3] @ rot[..., keep, :, :]) @
                    self.half[keep, :, None])[..., 0] + SAMPLE_MARGIN
            return np.stack((mid - half, mid + half), axis=-2)

        current = boxes(*self.optical_parts(q))
        for hand in hands:
            lo, hi = hand["box"]
            if ((current[:, 0] <= hi) & (current[:, 1] >= lo)).all(axis=1).any():
                return ("measured", "right_or_payload", 0.)
        center, rot = self.remaining_parts(q)
        times = self.times[-len(center):]
        # Include all unconfirmed knots, even if the controller is lagging.
        end = min(len(times), np.searchsorted(times, self.sent_time + HORIZON) + 1)
        robot = boxes(center[:end], rot[:end])
        elapsed = np.maximum(0., times[:end] - self.sent_time)
        prior = elapsed <= 0
        if prior.any():
            current[:, 0] = np.minimum(current[:, 0], robot[prior, :, 0].min(0))
            current[:, 1] = np.maximum(current[:, 1], robot[prior, :, 1].max(0))
        path = np.concatenate((current[None], robot[~prior]))
        seconds = np.r_[0., elapsed[~prior]]
        if len(seconds) == 1:
            path, seconds = np.repeat(path, 2, axis=0), [0., HORIZON]
        conflict = forecast(path, seconds, hands, observations_old_s=age)
        return None if conflict is None else ("planned", "right_or_payload", conflict)

    def inside_print(self, rect, exposure, shape):
        """Identify a wrist ambiguity for braking only, never for clearance."""
        if self.payload_corners is None:
            return False
        x, y, w, h = rect
        if min(x, y, SIZE[0]-x-w, SIZE[1]-y-h) <= 0:
            return False
        wrist = self.project.wrist_rgb
        k = np.array(wrist["K"], float)
        k[:2] *= (np.asarray(SIZE) / np.asarray(wrist["size"])[::-1])[:, None]
        frames = self.project.model.frames(dict(zip((*JOINTS, LEFT_FINGER), exposure)))
        optical = frames["openarm_left_hand"] @ np.asarray(wrist["hand_from_wrist"])
        if hand_planes(k, rect, shape) is None:
            return False
        packet = np.linalg.solve(optical, frames[SHELF["tip_link"]] @ self.project.bag)
        # Use the centre plane, not the padded collision box or its enclosing rectangle.
        corners = np.array([[0., a, b, 1.] for a, b in product((-.075, .075), (-.1, .1))])
        uv = corners @ packet[:3].T @ k.T
        if not np.isfinite(uv).all() or np.min(uv[:, 2]) <= .14:
            return False
        hull = cv2.convexHull((uv[:, :2] / uv[:, 2:]).astype("f4"))
        return all(cv2.pointPolygonTest(hull, (float(u), float(v)), True) >= BORDER_PX
                   for u, v in product((x, x+w), (y, y+h)))

    def wrist_intersection(self, rectangles, q, exposure, shapes=None):
        wrist = getattr(self.project, "wrist_rgb", None)
        if not wrist:
            return "unknown wrist"
        frames = self.project.model.frames(dict(zip((*JOINTS, LEFT_FINGER), exposure)))
        optical = np.linalg.solve(
            frames["openarm_body_link0"], frames["openarm_left_hand"]
        ) @ np.asarray(wrist["hand_from_wrist"])
        transform = np.linalg.inv(self.optical @ optical)
        return self.hand_intersection(rectangles, q, view=wrist, transform=transform, shapes=shapes)

    def observed_wrist_intersection(self, rectangles, q, shapes, view, feeding):
        if view is None:
            return "unknown wrist"
        from geometry import rigid
        poses = view["candidates"]
        if not poses or not .0 <= view["margin_m"] <= .10:
            return "unknown wrist"
        for pose in poses:
            transform = np.linalg.inv(self.optical @ rigid(pose))
            if feeding and view.get("source") != "surveyed_wrist_mount":
                # An apparent separation with the jaws outside the wrist image cannot clear a visible hand.
                centers, _ = self.optical_parts(q)
                fingers = [i for i, n in enumerate(self.names) if n.startswith("openarm_right_") and "finger" in n]
                if not fingers:
                    return "unknown wrist"
                camera = centers[fingers] @ transform[:3, :3].T + transform[:3, 3]
                if camera[:, 2].min() <= .09:
                    return "unknown wrist"
                pix = camera @ np.asarray(view["K"]).T
                xy = pix[:, :2] / pix[:, 2:]
                if not ((xy >= 0) & (xy < view["size"][::-1])).all(axis=1).any():
                    return "unknown wrist"
            hit = self.hand_intersection(rectangles, q, view=view, transform=transform, shapes=shapes,
                                         working_hand=feeding, registration_margin=view["margin_m"])
            if hit is not None:
                return hit
        return None

    @cached_property
    def finger_pads(self):
        indices, centers, halves = [], [], []
        for i, (name, vertices) in enumerate(self.project.links):
            if not name.startswith("openarm_right_") or "finger" not in name:
                continue
            # Clip the native convex collision mesh at the end pad, including edges across the cut.
            cut = vertices[:, 2].max() - .016
            front, rear = vertices[vertices[:, 2] >= cut], vertices[vertices[:, 2] < cut]
            if len(rear):
                edges = front[:, None] - rear
                t = (cut - rear[:, 2]) / edges[..., 2]
                rim = rear + t[..., None]*edges
                front = np.vstack((front, rim.reshape(-1, 3)))
            lo, hi = front.min(axis=0), front.max(axis=0)
            hi[2] += .015
            indices.append(i)
            centers.append((lo+hi)/2 - self.center[i])
            halves.append((hi-lo)/2)
        return indices, np.asarray(centers), np.asarray(halves)

    def handoff_intersection(self, boxes, shapes, k, transform, actual, remaining, margin):
        """Project the open pinch area and its checked travel, including the space between fingers."""
        fingers, delta, half = self.finger_pads
        if len(fingers) != 2 or (shapes is not None and len(shapes) != len(boxes)):
            raise ValueError("Invalid pinch geometry")
        if self.payload_corners is not None:
            # Once the bag moves with the jaws, its occupied volume also travels through the handoff.
            fingers = [*fingers, len(self.components)-1]
            delta = np.vstack((delta, [0., 0., 0.]))
            half = np.vstack((half, self.half[-1]))
        checked = []
        for source, (position, rotation) in (("measured", actual), ("planned", remaining)):
            axes = rotation[..., fingers, :, :]
            tips = position[..., fingers, :] + (axes @ delta[..., None])[..., 0]
            if transform is not None:
                tips = tips @ transform[:3, :3].T + transform[:3, 3]
                axes = transform[:3, :3] @ axes
            # No interpolation distance exists in a measured or a stationary profile.
            interpolation = SAMPLE_MARGIN if source == "planned" and np.ptp(self.joints, axis=0).max() > 0 else 0.
            checked.append((source, tips, axes, margin + interpolation + PAD_M))
        for i, box in enumerate(boxes):
            planes = hand_planes(k, box, shapes[i]) if shapes is not None else None
            if planes is None:
                x, y, w, h = box
                cone = np.array([k[0]-(x-BORDER_PX)*k[2], (x+w+BORDER_PX)*k[2]-k[0],
                                 k[1]-(y-BORDER_PX)*k[2], (y+h+BORDER_PX)*k[2]-k[1], k[2]])
            else:
                cone = planes[0]
            cone = cone / np.linalg.norm(cone, axis=1, keepdims=True)
            for source, tips, axes, pad in checked:
                support = tips @ cone.T + (abs(cone @ axes) @ half[..., None])[..., 0]
                if ((support.max(axis=-2) + pad >= 0).all(axis=-1)).any():
                    return source, "right_jaws", tuple(box)
        return None

    def hand_intersection(self, rectangles, q, *, view=None, transform=None, shapes=None,
                          working_hand=False, registration_margin=0.):
        """Separate each oriented link from a hand cone, including measured pose.

        Retain interpolation and camera padding. A slab at the optical origin
        otherwise envelopes rays outside the hand, even for a stationary wrist.
        """
        camera = self.chest if view is None else view
        k = np.array(camera["K"], float)
        k[:2] *= (np.asarray(SIZE) / np.asarray(camera["size"])[::-1])[:, None]
        if (
            not np.isfinite(k).all()
            or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1])
        ):
            raise ValueError("Invalid projection")
        actual = self.optical_parts(q)
        remaining = self.remaining_parts(q)
        planned = observer = None
        # Only a fixed observer can be separated from a moving right-hand route.
        # Its cone is still a veto. Keep searching for current right-arm contact.
        static = self.held_observer and np.ptp(self.joints[:, :7], axis=0).max() <= 1e-6
        if static:
            left = np.array([name.startswith("openarm_left_") or name == "wrist_camera"
                             for name in self.components])
        if working_hand:
            return self.handoff_intersection(rectangles, shapes, k, transform, actual, remaining,
                                             registration_margin)
        if shapes is not None and len(shapes) != len(rectangles):
            raise ValueError("Unpaired hand geometry")
        for i, (x, y, w, h) in enumerate(rectangles):
            planes = hand_planes(k, (x, y, w, h), shapes[i]) if shapes is not None else None
            normals = np.array(
                [
                    k[0] - (x - BORDER_PX) * k[2],
                    (x + w + BORDER_PX) * k[2] - k[0],
                    k[1] - (y - BORDER_PX) * k[2],
                    (y + h + BORDER_PX) * k[2] - k[1],
                    k[2],
                ]
            )
            checks = [("measured", actual, normals), ("planned", remaining, normals)]
            if planes is not None:
                current, forecast = planes
                checks = [("measured", actual, current), ("planned", remaining, forecast)]
                if not np.array_equal(current, forecast):
                    checks.insert(1, ("planned", actual, forecast))
            for source, (center, rot), face in checks:
                normals = face / np.linalg.norm(face, axis=1, keepdims=True)
                pad = SAMPLE_MARGIN + registration_margin + PAD_M * np.abs(normals).sum(axis=1)
                if transform is not None:
                    center = center @ transform[:3, :3].T + transform[:3, 3]
                    rot = transform[:3, :3] @ rot
                extent = (np.abs(normals @ rot) @ self.half[:, :, None])[..., 0]
                support = center @ normals.T + extent + pad
                if not np.isfinite(support).all():
                    raise ValueError("Invalid hand sweep")
                hit = np.all(support >= 0, axis=-1)
                if (source == "measured" and self.payload_corners is not None and hit[-1]):
                    # A rotated pouch's tool-axis enclosure contains empty corners.
                    # Only a separating plane through the padded, oriented box can
                    # demote this hit to a pause. Keep the entire planned sweep.
                    vertices = self.payload_corners @ rot[-1].T + center[-1]
                    support = (vertices @ normals.T).max(axis=0) + pad
                    if not np.isfinite(support).all():
                        raise ValueError("Invalid payload projection")
                    if (support < 0).any():
                        hit[-1] = False
                        planned = ("planned", "carried_pouch", (x, y, w, h))
                if static and hit[..., left].any():
                    index = int(np.flatnonzero(left & hit.reshape(-1, len(left)).any(0))[0])
                    observer = ("observer", self.components[index], (x, y, w, h))
                    hit[..., left] = False
                if hit.any():
                    component = self.components[int(hit.argmax()) % len(self.components)]
                    if (source == "measured" and transform is not None
                            and self.payload_corners is not None and hit[-1]):
                        # A wrist ray through the bag often crosses its gripping
                        # fingers too. Any other link takes priority over the bag.
                        gripper = {"openarm_right_hand", "openarm_right_left_finger",
                                   "openarm_right_right_finger", "carried_pouch"}
                        component = next((name for name, seen in zip(self.components, hit, strict=True)
                                          if seen and name not in gripper), "carried_pouch")
                    match = (source, component, (x, y, w, h))
                    if source == "measured":
                        return match
                    planned = match
                    break
        return planned or observer

    def intersects(self, rectangle, actual, details=None):
        # Compare in the optical coordinate system of the same twenty
        # 3D slabs used by MoveIt. A 2D pixel never supplies a distance.
        lo, hi = np.concatenate((self.bounds, actual), axis=1)
        for i, (center, size, _) in enumerate(volumes(self.chest, rectangle)):
            mid = self.optical[:3, :3] @ center + self.optical[:3, 3]
            center_d = AXES @ mid
            extent = np.abs(AXES) @ (size / 2)
            hit = np.all((lo <= center_d + extent) & (hi >= center_d - extent), axis=1)
            if hit.any():
                if details is not None:
                    k = int(hit.argmax())
                    details["potential_overlap"] = {
                        "component": self.components[k % len(self.names)],
                        "source": "measured"
                        if k >= self.bounds.shape[1]
                        else "planned",
                        "ray_slab_mm": [100 * i, 100 * (i + 1)],
                        "bbox_xywh": [int(x) for x in rectangle],
                    }
                return True
        return False

    def metric_hit(self, boxes, q, *, remaining=False):
        """3-D separating-axis test in the same frame as the checked profile."""
        from active.metric import bounds

        planned = self.bounds
        if remaining:
            count = len(self.remaining_parts(q)[0])
            planned = self.part_bounds[-count:].transpose(1, 0, 2, 3).reshape(2, -1, len(AXES))
        lo, hi = np.concatenate((planned, self.at(q)), axis=1)
        if not np.isfinite([lo, hi]).all():
            raise ValueError("invalid measured sweep")
        axes = AXES @ self.optical[:3, :3]
        shift = AXES @ self.optical[:3, 3]
        for index, (lower, upper) in enumerate(bounds(boxes)):
            center = axes @ ((lower + upper) * 0.5) + shift
            extent = abs(axes) @ ((upper - lower) * 0.5)
            hits = np.all((lo <= center + extent) & (hi >= center - extent), axis=1)
            if hits.any():
                k = int(hits.argmax())
                return {
                    "component": self.components[k % len(self.names)],
                    "box": index,
                    "measured": k >= planned.shape[1],
                }
        return None

    def occupied_voxel_hit(self, boxes, points, q):
        """Confirm box overlaps with E occupancy and components in motion."""
        from active.metric import bounds
        from sim3d.temporal_pair import VOXEL_M

        centers, rotations = self.remaining_parts(q)
        translation = np.ptp(centers, axis=0).max(axis=1)
        rotation = np.ptp(rotations, axis=0).max(axis=(1, 2))
        moving = (translation > 1e-7) | (rotation > 1e-7)
        if not moving.any() or points is None:
            return None
        indices = np.flatnonzero(moving)
        planned = self.part_bounds[-len(centers):, :, moving, :].transpose(1, 0, 2, 3).reshape(2, -1, len(AXES))
        measured_center, measured_rotation = self.optical_parts(q)
        lo, hi = np.concatenate((planned, self.limits(measured_center, measured_rotation)[:, moving]), axis=1)
        if not np.isfinite([lo, hi]).all():
            raise ValueError("invalid measured sweep")
        base = np.linalg.inv(self.optical)
        part_centers = np.vstack((centers[:, moving].reshape(-1, 3), measured_center[moving]))
        part_centers = part_centers @ base[:3, :3].T + base[:3, 3]
        part_rotations = np.concatenate(
            (rotations[:, moving].reshape(-1, 3, 3), measured_rotation[moving]))
        margins = np.r_[np.repeat(self.voxel_margins[-len(centers):], len(indices)), np.zeros(len(indices))]
        axes = AXES @ self.optical[:3, :3]
        shift = AXES @ self.optical[:3, 3]
        # A candidate can lie within the coarse guard margin without an
        # actual occupied cell entering the route. Confirm the cell itself.
        cell_half = VOXEL_M/2
        cell_extent = abs(axes).sum(axis=1) * cell_half
        projections = points @ axes.T + shift
        for box_id, (lower, upper) in enumerate(bounds(boxes)):
            mid = axes @ ((lower + upper)/2) + shift
            # The box surrounds occupied cell centres. Include half a cell at
            # its boundary so this broad filter cannot discard a valid hit.
            extent = abs(axes) @ ((upper - lower)/2 + VOXEL_M/2)
            broad = np.flatnonzero(((lo <= mid + extent) & (hi >= mid - extent)).all(axis=1))
            in_box = ((points >= lower) & (points <= upper)).all(axis=1)
            cells, projected = points[in_box], projections[in_box]
            if not len(cells) or not len(broad):
                continue
            # Reject separated parts on the same three base axes as the exact
            # test before allocating the part-by-voxel projection matrix.
            parts = indices[broad % len(indices)]
            orientation = base[:3, :3] @ part_rotations[broad] @ self.voxel_rotation[parts]
            radius = (abs(orientation) @ self.voxel_half[parts, :, None])[..., 0]
            # Round out beyond the final SAT tolerance at cell boundaries.
            radius += margins[broad, None] + cell_half + 2e-9
            centers_in_box = part_centers[broad]
            keep = ((centers_in_box - radius <= cells.max(axis=0))
                    & (centers_in_box + radius >= cells.min(axis=0))).all(axis=1)
            broad = broad[keep]
            radius = radius[keep]
            for start in range(0, len(broad), 128):
                candidates = broad[start:start+128]
                separation = abs(cells[None] - part_centers[candidates, None])
                box_rows, cell_rows = np.nonzero((separation <= radius[start:start+128, None]).all(axis=2))
                if not len(box_rows):
                    continue
                targets = candidates[box_rows]
                possible = ((projected[cell_rows] + cell_extent >= lo[targets]) &
                            (projected[cell_rows] - cell_extent <= hi[targets])).all(axis=1)
                if not possible.any():
                    continue
                targets, cell_rows = targets[possible], cell_rows[possible]
                parts = indices[targets % len(indices)]
                orientation = base[:3, :3] @ part_rotations[targets] @ self.voxel_rotation[parts]
                confirmed = occupied_cells_overlap(cells[cell_rows], cell_half, part_centers[targets],
                                                   orientation, self.voxel_half[parts], margins[targets])
                if confirmed.any():
                    first = int(confirmed.argmax())
                    measured = bool(targets[first] >= planned.shape[1])
                    sample = None if measured else self.samples - len(centers) + int(targets[first] // len(indices))
                    return dict(component=self.components[parts[first]], box=box_id, measured=measured,
                                route_sample=sample, voxel_center_m=cells[cell_rows[first]].tolist())
        return None

    def assess(self, change, q):
        """Exclude a change only if all complete regions miss the entire sweep."""
        details, (_, _, _, mask, pixels) = change
        details.pop("potential_overlap", None)
        if mask.mean() > 0.72:
            return "limited_view"
        _, _, stats, _ = cv2.connectedComponentsWithStats(pixels)
        regions = [r for r in stats[1:] if r[4] >= ALARM_AREA]
        if (
            not 1 <= len(regions) <= 6
            or sum(int(r[2]) * int(r[3]) for r in regions) > 0.05 * mask.size
        ):
            return "ambiguous_extent"
        actual = self.at(q)
        if not np.isfinite(actual).all():
            return "invalid_pose"
        pad = BORDER_PX
        for x, y, w, h, _ in regions:
            if (
                x < pad
                or y < pad
                or x + w + pad > SIZE[0]
                or y + h + pad > SIZE[1]
                or mask[y - pad : y + h + pad, x - pad : x + w + pad].any()
            ):
                return "partial_view"
            if self.intersects((x, y, w, h), actual, details):
                return "intersects_3d"
        return "outside_3d"
