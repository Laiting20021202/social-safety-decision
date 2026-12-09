"""One in-flight semantic keyframe and per-exposure dual camera tracks."""

import time

import numpy as np

from hand_tracks import Tracks


class SemanticSlot:
    def __init__(self):
        self.pending = None
        self.submitted = 0.0
        self.stamp = 0

    def submit(self, pool, job, *args):
        if self.pending is not None:
            return False
        self.submitted = time.monotonic()
        self.pending = pool.submit(job, *args)
        return True

    def poll(self):
        if self.pending is None:
            return None, False
        payload = None
        finished = time.monotonic()
        if self.pending.done():
            self.stamp, finished, payload = self.pending.result()
            self.pending = None
        return payload, finished - self.submitted > 2.0

    def close(self):
        if self.pending is not None:
            self.pending.result()


class ImageTracks:
    def __init__(self):
        self.tracks = [Tracks(), Tracks()]

    def update(self, views, groups, *, horizon=1.15):
        fast = []
        for i, view in enumerate(views):
            boxes = [np.r_[np.min(p, 0), np.max(p, 0)] for p in groups.get(i, [])]
            fast.append(self.tracks[i].update(view["stamp_ns"], boxes, horizon=horizon))
        return fast, hand_shapes(groups.get(0, []), fast[0])


def hand_shapes(points, tracks):
    return [(np.vstack((p, t["delta"])) / 2).tolist()
            for p, t in zip(points, tracks, strict=True)]


def wrist_evidence(stamp, sample, tracks, points=None):
    if not tracks:
        return []
    if sample is None:
        raise RuntimeError("Wrist hand without exposure-matched feedback")
    item = [stamp, sample, [t["rect"] for t in tracks]]
    if points is not None:
        item.append(hand_shapes(points, tracks))
    return [item]
