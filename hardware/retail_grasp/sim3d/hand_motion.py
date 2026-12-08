"""Hand-only risk for the Isaac study. All points and velocities use base axes."""

import itertools

import numpy as np
from scipy.ndimage import label
from active.hand_forecast import forecast
from sim3d.dual_world import project

CORNER = np.array(list(itertools.product((0, 1), repeat=3)), bool)
ROI = np.array([[0.07, -0.43, 0.09], [0.57, 0.42, 0.58]])
STEP_M = 0.015
GRID = np.stack(
    np.meshgrid(*(np.arange(a, b, STEP_M) for a, b in ROI.T), indexing="ij"), axis=-1
)
EDGES = [
    (i, j)
    for i, j in itertools.combinations(range(8), 2)
    if np.count_nonzero(CORNER[i] != CORNER[j]) == 1
]
MIN_COMPONENT = 10
MIN_POINTS = 12
MAX_SPEED = 2.0


def components(mask):
    ids, _ = label(np.asarray(mask, bool))
    count = np.bincount(ids.ravel())
    count[0] = 0
    return np.where(count[ids] >= MIN_COMPONENT, ids, 0)


def optical_views(features):
    k = np.array(features["K"], float, copy=True)
    k[:, :2] /= 4  # Feature coordinates sample every fourth rectified pixel.
    return [
        {"K": intr, "base_from_optical": pose}
        for intr, pose in zip(k, features["T"], strict=True)
    ]


def lookup(ids, uv, depth):
    xy = np.rint(uv).astype(int)
    h, w = ids.shape
    valid = ((xy >= 0) & (xy < [w, h])).all(1) & (depth > 0.12) & (depth < 1.5)
    value = np.zeros(len(xy), int)
    value[valid] = ids[xy[valid, 1], xy[valid, 0]]
    return value


def observe(features, semantic, views=None):
    """Intersect matching silhouettes. Keep unsupported silhouettes for the cone veto."""
    masks = [components(semantic[i] == 1) for i in range(2)]
    if views is None:
        views = optical_views(features)
    xyz = GRID.reshape(-1, 3)
    v0, v1 = [
        lookup(mask, *project(xyz, view))
        for mask, view in zip(masks, views, strict=True)
    ]
    paired = (v0 > 0) & (v1 > 0)
    confidence = np.asarray(features["point_confidence"])
    valid = confidence >= np.quantile(confidence, 0.5, axis=(1, 2), keepdims=True)
    support = np.asarray(features["pointmap_base"])[valid]
    c0, c1 = [
        lookup(mask, *project(support, view))
        for mask, view in zip(masks, views, strict=True)
    ]
    # Use metric Temporal pointmaps to associate silhouettes, never to contract
    # the resulting visual-hull enclosure. Ambiguous associations stay cones.
    live = []
    used = [set(), set()]
    pairs = np.unique(np.c_[v0[paired], v1[paired]], axis=0)
    counts = [
        {int(i): int((pairs[:, axis] == i).sum()) for i in pairs[:, axis]}
        for axis in range(2)
    ]
    for i, j in pairs:
        cloud = xyz[(v0 == i) & (v1 == j)]
        on_cloud = (support >= cloud.min(0) - STEP_M).all(1) & (
            support <= cloud.max(0) + STEP_M
        ).all(1)
        witnesses = int(((c0 == i) & (c1 == j) & on_cloud).sum())
        if (
            counts[0][i] != 1
            or counts[1][j] != 1
            or len(cloud) < MIN_POINTS
            or witnesses < 5
        ):
            continue
        live.append(
            {
                "box": np.stack((cloud.min(0) - STEP_M, cloud.max(0) + STEP_M)),
                "witnesses": witnesses,
            }
        )
        used[0].add(i)
        used[1].add(j)
    unresolved = [
        mask.astype(bool) & ~np.isin(mask, list(found))
        for mask, found in zip(masks, used, strict=True)
    ]
    return live, unresolved, masks, views


def track(previous, current, dt):
    """Estimate a velocity only if reciprocal proximity yields a unique association."""
    if not (0.05 <= dt <= 0.35) or not previous or not current:
        return [{**h, "velocity": None} for h in current]
    prev = np.array([h["box"].mean(0) for h in previous])
    curr = np.array([h["box"].mean(0) for h in current])
    distances = np.linalg.norm(curr[:, None, :] - prev[None, :, :], axis=-1)
    output = []
    for i, row in enumerate(distances):
        j = int(row.argmin())
        velocity = (curr[i] - prev[j]) / dt
        distinct = len(row) < 2 or np.partition(row, 1)[1] - row[j] >= 2 * STEP_M
        reliable = (
            distinct
            and int(distances[:, j].argmin()) == i
            and np.linalg.norm(velocity) <= MAX_SPEED
        )
        output.append({**current[i], "velocity": velocity if reliable else None})
    return output


def cone_hit(robot, masks, views):
    """Test sampled swept box projections against silhouettes with unknown range."""
    corner = np.where(
        CORNER[None, None, :, :], robot[:, :, 1, None, :], robot[:, :, 0, None, :]
    )
    for mask, view in zip(masks, views, strict=True):
        if not np.any(mask):
            continue
        camera = np.asarray(view["base_from_optical"])
        optical = (corner.reshape(-1, 8, 3) - camera[:3, 3]) @ camera[:3, :3]
        intrinsics = np.asarray(view["K"])
        for points in optical:
            depth = points[:, 2]
            if depth.max() <= 0.12 or depth.min() >= 1.5:
                continue
            kept = [point for point in points if 0.12 <= point[2] <= 1.5]
            for a, b in EDGES:
                for plane in (0.12, 1.5):
                    if (depth[a] < plane) != (depth[b] < plane):
                        t = (plane - depth[a]) / (depth[b] - depth[a])
                        kept.append(points[a] + t * (points[b] - points[a]))
            xy = np.asarray(kept) @ intrinsics.T
            px = xy[:, :2] / xy[:, 2, None]
            h, w = mask.shape
            x, y = np.clip(np.floor(px.min(0) - 1).astype(int), [0, 0], [w, h])
            X, Y = np.clip(np.ceil(px.max(0) + 2).astype(int), [0, 0], [w, h])
            if np.any(mask[y:Y, x:X]):
                return True
    return False


class HandPolicy:
    """One exposure update and an explicit hold/release latch for Isaac."""

    def __init__(self):
        self.hands = []
        self.stamp = None
        self.clear = 0
        self.held = False

    def update_tracks(self, features, labels, stamp, *, source=None):
        if self.stamp is not None and stamp <= self.stamp:
            raise ValueError("Repeated or backward hand observation")
        observed, unknown, silhouettes, views = observe(features, labels)
        if source is not None:
            # Rectification can crop a hand at the wrist image edge. Retain
            # every unresolved feature-grid veto even if RGB adds a 3D box.
            rgb_masks, cameras = source
            if any(np.any(m) for m in rgb_masks):
                extra, uncertain, full, raw_views = observe(
                    features, rgb_masks, cameras
                )
                use_rgb = not observed
                if use_rgb:
                    observed = extra
                for i, mask in enumerate(full):
                    clipped = any(
                        np.any(edge)
                        for edge in (mask[0], mask[-1], mask[:, 0], mask[:, -1])
                    )
                    if clipped or (extra and not use_rgb):
                        uncertain[i] = mask > 0
                unknown += uncertain
                silhouettes += full
                views += list(raw_views)
        dt = 0 if self.stamp is None else stamp - self.stamp
        self.hands = track(self.hands, observed, dt)
        self.stamp = stamp
        return unknown, silhouettes, views

    def step(self, features, labels, stamp, route, seconds, *, source=None):
        unknown, silhouettes, views = self.update_tracks(
            features, labels, stamp, source=source
        )
        decision = decision_for(route, seconds, self.hands, unknown, views)
        blocked = decision["conflict_s"] is not None or decision["unknown_in_route"]
        resume = self.update_hold(blocked)
        return {
            **decision,
            "action": "hold" if self.held else "proceed",
            "resumed": resume,
            "clear_observations": self.clear,
            "static_3d_blocked": forecast(
                route, seconds, [{**h, "velocity": np.zeros(3)} for h in self.hands]
            )
            is not None
            or decision["unknown_in_route"],
            "projected_2d_blocked": cone_hit(route, silhouettes, views),
            "hands": [
                {
                    "box_m": h["box"].tolist(),
                    "support_points": h["witnesses"],
                    "velocity_m_s": None
                    if h["velocity"] is None
                    else h["velocity"].tolist(),
                }
                for h in self.hands
            ],
        }

    def update_hold(self, blocked):
        self.clear = 0 if blocked else self.clear + 1
        resumed = self.held and self.clear >= 3
        self.held = blocked or (self.held and not resumed)
        return resumed


def decision_for(route, seconds, hands, unknown, views):
    return {
        "conflict_s": forecast(route, seconds, hands),
        "unknown_in_route": cone_hit(route, unknown, views),
    }


class RobotSweep:
    """Check both arms, including the stationary observer, and the carried pouch."""

    def __init__(self, robot, carried):
        from route import SHELF

        self.robot = robot
        self.links = [
            (name, p)
            for name, p in robot.links
            if name.startswith(("openarm_right_", "openarm_left_"))
        ]
        self.packet = None
        if carried is not None:
            vertices = np.where(CORNER, [0.020, 0.075, 0.100], [-0.020, -0.075, -0.100])
            self.packet = (
                SHELF["tip_link"],
                vertices @ carried[:3, :3].T + carried[:3, 3],
            )

    def envelope(self, q, path, *, loaded):
        from route import JOINTS, LEFT_FINGER

        links = self.links + (
            [self.packet] if loaded and self.packet is not None else []
        )
        array = np.empty((len(path), len(links), 2, 3), float)
        for i, row in enumerate(path):
            frames = self.robot.model.frames(
                dict(zip((*JOINTS, LEFT_FINGER), [*q[:7], *row, q[15]], strict=True))
            )
            world = np.linalg.inv(frames["openarm_body_link0"])
            for j, (link, vertices) in enumerate(links):
                tf = world @ frames[link]
                p = vertices @ tf[:3, :3].T + tf[:3, 3]
                array[i, j] = np.stack((p.min(0) - 0.008, p.max(0) + 0.008))
        return array
