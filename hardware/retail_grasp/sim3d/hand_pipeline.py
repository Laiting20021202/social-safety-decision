"""Shared dual-RGB inference and hand decision for Isaac and the robot."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from math import isfinite

import numpy as np
from active.temporal_control import MAX_MAP_AGE_NS
from sim3d.hand_motion import HandPolicy, cone_hit
from sim3d.semantic import POUCH_PROMPT, PROMPT, SemanticPair
from sim3d.shared_semantics import feature_pixels
from sim3d.temporal_pair import TemporalPair


def live_decision(result, age_ms):
    """Apply the same exposure-time limit before allowing hardware commands."""
    if (
        age_ms is None
        or not isfinite(age_ms)
        or not 0 <= age_ms <= MAX_MAP_AGE_NS / 1e6
    ):
        return {
            **result,
            "action": "hold",
            "clock_hold": "Exposure age unknown or over the native freshness budget",
            "resumed": False,
        }
    return result


def masks_from(views, name):
    rows = tuple(view["concept_masks"].get(name) for view in views)
    return rows if all(row is not None for row in rows) else None


class HandPipeline:
    def __init__(self, *, hand_only=False):
        self.profile = "hand_only" if hand_only else "hand_pouch"
        self.policy = HandPolicy()
        self.temporal = None
        self.semantic = SemanticPair()
        self.stack = ExitStack()

    def __enter__(self):
        self.semantic = self.stack.enter_context(self.semantic)
        self.pool = self.stack.enter_context(ThreadPoolExecutor(max_workers=2))
        return self

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def infer(self, views, q=None):
        geometry = None
        if q is not None:
            if self.temporal is None:
                self.temporal = TemporalPair()
                self.stack.callback(self.temporal.close)
            geometry = self.pool.submit(self.temporal.infer, views, q, features="hand")
        try:
            semantics = self.semantic.infer(views, profile=self.profile)
        finally:
            if geometry is not None:
                geometry_result = geometry.result()
        return (
            geometry_result if geometry is not None else None,
            semantics,
            masks_from(semantics["views"], PROMPT),
            masks_from(semantics["views"], POUCH_PROMPT),
        )

    def hold(self, reason):
        self.policy.update_hold(True)
        self.policy.hands, self.policy.stamp = [], None
        return {"action": "hold", "reason": reason}

    def decide(self, views, reconstruction, hand, envelope=None, seconds=None):
        if hand is None:
            return self.hold("Hand mask unavailable"), None
        if reconstruction is None:
            return self.hold(
                "Missing calibrated cameras or exposure-matched joints"
            ), None
        if envelope is None:
            return self.hold("Missing a checked timed route"), None
        if reconstruction["processed"]:
            labels = (
                feature_pixels(np.stack(hand), reconstruction["image_uv"]) == 1
            ).astype("u1")
            return self.policy.step(
                reconstruction,
                labels,
                views[0]["stamp_ns"] / 1e9,
                envelope,
                seconds,
                source=(hand, views),
            ), labels
        # A calibrated view still gives a silhouette when metric scale fails.
        overlap = cone_hit(envelope, hand, views)
        resumed = self.policy.update_hold(overlap)
        self.policy.hands, self.policy.stamp = [], None
        return {
            "action": "hold" if self.policy.held else "proceed",
            "reason": "Hand with unresolved range"
            if overlap
            else reconstruction["failure"],
            "unknown_in_route": overlap,
            "resumed": resumed,
        }, None
