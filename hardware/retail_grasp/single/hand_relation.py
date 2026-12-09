"""Current-pair landmark relations. Both independent silhouette vetoes remain active."""

from itertools import product

import numpy as np

from sim3d.hand_motion import track
from sim3d.stereo import RAW_HW, validate_pair, triangulate


def candidates(groups):
    """Group repeated full-image/crop detections only for stereo association."""
    kept = []
    for raw in groups:
        points = np.asarray(raw, float)
        if points.shape != (21, 2) or not np.isfinite(points).all():
            raise ValueError("Invalid hand landmark set")
        if not any(np.median(np.linalg.norm(points - prev, axis=1)) < 8 for prev in kept):
            kept.append(points)
    return kept


def associate(views, boxes):
    """Return uniquely matched landmark volumes in base coordinates for this RGB pair."""
    a, b = views
    sets = [candidates(boxes.get(i, [])) for i in (0, 1)]
    pairs = {}
    for i, j in product(range(len(sets[0])), range(len(sets[1]))):
        tri = triangulate(sets[0][i], sets[1][j], a["K"], b["K"],
                          a["base_from_optical"], b["base_from_optical"], image_hw=RAW_HW)
        xyz = tri["xyz_base"]
        if len(xyz) >= 5 and np.linalg.norm(np.ptp(xyz, axis=0)) <= .35:
            pairs[i, j] = xyz
    used = [set(), set()]
    current = []
    for (i, j), xyz in pairs.items():
        if sum(x == i or y == j for x, y in pairs) != 1:
            continue
        used[0].add(i)
        used[1].add(j)
        current.append(dict(box=np.stack((xyz.min(0) - .035, xyz.max(0) + .035)),
                            support=len(xyz)))
    return current, [len(u) != len(s) for u, s in zip(used, sets)]


class Relations:
    def __init__(self):
        self.last = (0, 0)
        self.previous = []

    def update(self, views, boxes):
        a, b = validate_pair(views)
        if (a["camera_id"], b["camera_id"]) != ("chest", "wrist"):
            raise ValueError("Expected chest then wrist")
        stamps = (a["stamp_ns"], b["stamp_ns"])
        if (abs(stamps[0] - stamps[1]) > 40_000_000
                or any(t <= old for t, old in zip(stamps, self.last))):
            raise ValueError("Skewed or reordered hand observations")
        current, unresolved = associate((a, b), boxes)
        dt = (stamps[0] - self.last[0]) * 1e-9
        self.previous = track(self.previous, current, dt)
        self.last = stamps
        return dict(source="stereo_landmarks", processed=True, stamps=list(stamps),
                    unresolved=unresolved,
                    hands=[dict(box=h["box"].tolist(), support=h["support"],
                                velocity=None if h["velocity"] is None else h["velocity"].tolist())
                           for h in self.previous])
