"""Use the native two-camera landmark detector and stable-hand test in Isaac."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import numpy as np

from active.hand_stop import Guard
from hand_relation import Relations
from hand_watch import dual_detect


@contextmanager
def landmarks():
    import mediapipe as mp

    with ExitStack() as stack:
        detectors = [
            tuple(
                stack.enter_context(
                    mp.solutions.hands.Hands(
                        static_image_mode=True,
                        max_num_hands=3 - m,
                        model_complexity=m,
                        min_detection_confidence=0.5,
                    )
                )
                for m in (1, 0)
            )
            for _ in range(2)
        ]
        pool = stack.enter_context(ThreadPoolExecutor(4))
        relations = Relations()

        def detect(views):
            boxes = {}
            dual_detect(detectors, views, boxes, pool)
            pair = relations.update(views, boxes)
            return pair, boxes

        yield detect


class StableHand:
    def __init__(self):
        # Only use the pure stability test. No state file, relay or live publisher.
        self.guard = Guard("/tmp/openarm-hand-rgb-IsaacSim")

    def update(self, pair, *, conflict, paused):
        guard = self.guard
        guard.conflict, guard.paused = conflict, paused
        hands = [
            dict(box=np.asarray(h["box"]), velocity=h["velocity"])
            for h in pair["hands"]
        ]
        guard.track_conflict(pair, hands, pair["stamps"])
        guard.last_3d = pair["stamps"]
        return (
            guard.stable_since is not None
            and guard.last_3d[0] - guard.stable_since >= 450_000_000
        )
