"""Low-latency RViz hand display from live RGB. Never supplies a guard packet."""

import cv2
import numpy as np

from active.hand_stop import FRESH_NS


def rgb_extent(shape, world, chest):
    """Fit relative landmark coordinates to current calibrated RGB rays."""
    if world is None:
        return None
    pixels = np.asarray(shape[:21], dtype=float) * (np.asarray(chest["size"])[::-1] / [320., 180.])
    points = np.asarray(world, dtype=float)
    if (pixels.shape != (21, 2) or points.shape != (21, 3)
            or not np.isfinite(pixels).all() or not np.isfinite(points).all()):
        return None
    k = np.asarray(chest["K"], dtype=float)
    mount = np.asarray(chest["base_from_chest"])
    # The metric prediction is relative to the palm. Normalize scale with
    # an adult hand-length prior, never substitute it for measured depth.
    length = np.linalg.norm(points[12] - points[0])
    if not .08 < length < .26:
        return None
    try:
        ok, r, t, keep = cv2.solvePnPRansac(points, pixels, k, None,
                                            flags=cv2.SOLVEPNP_EPNP, reprojectionError=13.)
        if not ok or len(keep) < 8:
            return None
        r, t = cv2.solvePnPRefineLM(points, pixels, k, None, r, t)
    except cv2.error:
        return None
    camera = (points @ cv2.Rodrigues(r)[0].T + t.ravel()) * (.18 / length)
    if not np.isfinite(camera).all() or camera[:, 2].min() < .075 or camera[:, 2].max() > 1.25:
        return None
    uvz = camera @ k.T
    residual = np.linalg.norm(pixels - uvz[:, :2] / uvz[:, 2:], axis=1)
    if np.median(residual) > 24:
        return None
    base = camera @ mount[:3, :3].T + mount[:3, 3]
    # Include the wrist and palm edges beyond the predicted joint centers.
    direction = base[0] - base[9]
    wrist = base[0] + .055 * direction / max(np.linalg.norm(direction), 1.e-6)
    cloud = np.vstack((base, wrist))
    return np.array([cloud.min(0)-.043, cloud.max(0)+.043])


class ShelfEdge:
    """Display partial foreground at the open side of a fixed right-arm station.

    A stationary calibrated camera sees the exposed end of the shelf at image
    left. Detect a new silhouette against its survey, including just fingertips.
    This is an uncertain reach volume, not a hand classification or depth sensor.
    """

    def __init__(self, reference, scene):
        self.anchor = self.strip(reference)
        self.plane = scene["visible_bounds_m"][0][0]
        self.background = self.chroma(reference)
        self.region = None
        self.followed = 0

    @staticmethod
    def chroma(image):
        small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)[:, :, 1:]

    def foreground(self, frame, row):
        """Reacquire the same palm by appearance through a short landmark miss."""
        from active.hand_voxel_gate import DISPLAY_NS, DISPLAY_OBSERVATION_NS

        stamp = row["stamps"][0]
        if not row.get("camera_pair_valid", True):
            self.region = None
            return None
        if len(row["hands"]) == 1:
            self.followed = 0
            x, y, w, h = row["hands"][0]
            roi = self.chroma(frame)[y+h//4:y+h-h//4, x+w//4:x+w-w//4]
            self.region = (stamp, (x, y, w, h), np.median(roi, axis=(0, 1))) if roi.size else None
            return None
        # A consecutive sequence of matched silhouettes can bridge a longer
        # landmark miss. A single gap, stale frame or failed match ends it.
        continuous = 0 < stamp-self.followed <= 220_000_000
        limit = DISPLAY_NS if continuous else DISPLAY_OBSERVATION_NS
        self.followed = 0
        if row["hands"] or not self.region or not 0 < stamp-self.region[0] < limit:
            self.region = None
            return None
        x, y, w, h = self.region[1]
        color = self.chroma(frame)
        changed = cv2.absdiff(self.background, color).max(axis=2) > 12
        like_palm = np.max(np.abs(color - self.region[2]), axis=2) < 14
        left, top = max(0, x-w), max(20, y-h//2)
        mask = (changed & like_palm)[top:y+2*h, left:x+2*w].astype("u1")
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), "u1"))
        components = cv2.connectedComponentsWithStats(mask, 8)[2][1:]
        parts = [(area, u+left, v+top, a, b) for u, v, a, b, area in components
                 if area >= max(80, .09*w*h) and .22*w < a < 1.8*w and b > .24*h]
        if not parts:
            return None
        _, u, v, a, b = max(parts)
        self.followed = stamp
        scale = np.array(frame.shape[1::-1]) / [320., 180.]
        return np.int32(np.array([[u, v], [u+a, v+b]]) * scale)

    @staticmethod
    def strip(frame):
        side = cv2.resize(frame[:, :frame.shape[1]//3], (106, 180), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(side, cv2.COLOR_BGR2YCrCb)[20:, :, 1:]

    def observe(self, image, chest):
        # Chroma suppresses cast shadows. Avoid the opposite edge where the
        # gripper enters, and require a connected region at the border.
        delta = cv2.absdiff(self.anchor, self.strip(image))
        mask = (np.max(delta, axis=2) >= 7).astype("u1")
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
        stats = cv2.connectedComponentsWithStats(mask, 8)[2][1:]
        regions = [(x+w, y+20, y+20+h) for x, y, w, h, a in stats if x <= 2 and w >= 5 and a > 80]
        if not regions:
            return None
        right, top, bottom = np.array(regions).T
        scale = np.asarray(chest["size"])[::-1] / [320., 180.]
        lo, hi = np.int32(np.array([[0, top.min()], [right.max(), bottom.max()]]) * scale)
        mount = np.asarray(chest["base_from_chest"])
        rays = np.array([[x, y, 1.] for x in (0, hi[0]) for y in (lo[1], hi[1])])
        rays = rays @ np.linalg.inv(chest["K"]).T @ mount[:3, :3].T
        if rays[:, 0].min() <= .1 or self.plane <= mount[0, 3]:
            return None
        xyz = mount[:3, 3] + rays * ((self.plane - mount[0, 3]) / rays[:, :1])
        # Bound the unseen wrist on the aisle side and allow depth uncertainty.
        bounds = np.array([xyz.min(0)-[.095, .10, .075], xyz.max(0)+[.095, .110, .075]])
        return bounds, lo, hi


class HandPreview:
    """One stable display ID per single-hand episode, with a bounded exit check."""

    def __init__(self, scene=None):
        self.scene = scene
        self.last = self.empty = 0
        self.bounds = None
        self.source = None

    def update(self, row, chest, metric, packet, now, *, edge=None, foreground=None):
        stamp = min(row["stamps"])
        if not row.get("camera_pair_valid") or not 0 <= now-stamp < FRESH_NS:
            self.bounds = None
            return None
        if (not row["hands"] and chest and self.scene and foreground is not None
                and len(row["wrist_boxes"]) <= 1 and (edge is None or foreground[0, 0] > 12)):
            # Fresh matching chroma and a changed silhouette are necessary on
            # every frame. Only a new landmark detection can extend the track.
            ray = np.linalg.solve(chest["K"], np.r_[foreground.mean(0), 1.])
            mount = np.array(chest["base_from_chest"])
            ray = mount[:3, :3] @ ray
            if ray[0] > .1:
                plane = self.scene["visible_bounds_m"][0][0]
                center = mount[:3, 3] + ray*((plane-mount[0, 3])/ray[0])
                margin = np.array([.096, .145, .083])
                self.last, self.empty = stamp, 0
                self.bounds, self.source = np.array([center-margin, center+margin]), "RGB track"
                return self.last, self.bounds, self.source
        if not row["hands"] and chest and edge is not None and len(row["wrist_boxes"]) <= 1:
            self.last, self.empty = stamp, 0
            self.bounds, self.source = edge[0], "Edge estimate"
            return self.last, self.bounds, self.source
        if not row["hands"] and not row["wrist_boxes"]:
            if (self.bounds is not None and foreground is not None and self.source != "Edge estimate"
                    and 0 <= now-self.last < FRESH_NS):
                return self.last, self.bounds, "Last RGB"
            if self.bounds is not None and 0 < stamp-self.last < FRESH_NS and not self.empty:
                self.empty = stamp
            if self.bounds is not None and self.empty == stamp and now-self.last < FRESH_NS:
                return self.last, self.bounds, "Last RGB"
            self.bounds = None
            return None
        self.empty = 0
        # Leave multiple people to the existing multi-box inference.
        if len(row["hands"]) != 1 or len(row["wrist_boxes"]) > 1 or not chest:
            self.bounds = None
            return None
        if self.last == stamp and self.bounds is not None:
            return self.last, self.bounds, self.source
        previous = self.bounds if 0 < stamp-self.last < FRESH_NS else None
        box = rgb_extent(row["hand_shapes"][0], metric, chest)
        source = "RGB estimate"
        if box is not None and self.scene:
            # A palm covering the observed stock cannot simultaneously lie behind
            # that stock or below its shelf. Correct scale along the optical ray.
            origin = np.array(chest["base_from_chest"])[:3, 3]
            center = box.mean(0)
            front = self.scene["occupied_front_m"]
            shelf = self.scene["deck_z_m"]
            if box[0, 2] < shelf and box[1, 0] > front:
                factor = np.clip((front-origin[0])/(box[1, 0]-origin[0]), .68, 1.)
                box += (factor-1.)*(center-origin)
                box[0] -= .014
                box[1] += .014
        if box is not None and packet and len(packet["boxes_m"]) == 1:
            bound = np.asarray(packet["boxes_m"][0])
            size = np.ptp(bound, axis=0)
            if (np.all((size > .02) & (size < .35))
                    and np.linalg.norm(bound.mean(0)-box.mean(0)) < .105):
                # Refine only when the Thor projection still matches this hand.
                center = .75 * bound.mean(0) + .25 * box.mean(0)
                half = np.maximum(size/2 + .012, np.ptp(box, axis=0)*.47)
                box = np.array([center-half, center+half])
                source = "Thor + RGB"
        if box is None:
            if previous is not None and now-self.last < FRESH_NS:
                return self.last, previous, "Last RGB"
            return None
        if np.min(np.asarray(row["hand_shapes"][0])[:21, 0]) < 18:
            # The wrist can be outside the image while the fingertips are visible.
            box[0] -= [.022, .04, .022]
            box[1] += [.022, .04, .022]
        if previous is not None:
            delta = box.mean(0) - previous.mean(0)
            # Suppress small variations during finger flex without lagging a fast exit.
            alpha = np.clip(np.linalg.norm(delta)/.043, .18, 1.)
            center = previous.mean(0) + alpha*delta
            half = .5*(.72*np.ptp(previous, axis=0)+.28*np.ptp(box, axis=0))
            box = np.array([center-half, center+half])
        self.last, self.bounds, self.source = stamp, box, source
        return stamp, box, source
