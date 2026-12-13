"""Read the display's independent hand workspace stop and require a fresh ROS lease."""

import time

import numpy as np

from active.hand_stop import FRESH_NS, HandStop
from active.hand_voxel_gate import current_geometry, metric_boxes

STOP_AGE_NS = 350_000_000
SCENE_AGE_NS = 1_250_000_000


class WorkspaceStop:
    def __init__(self, workspace):
        self.workspace = np.asarray(workspace)
        self.last_clear = 0
        self.clear_pairs = 0

    def reason(self, row, latest_hand, thor_stamp, joint_stamp, now):
        reason = self.assess(row, latest_hand, thor_stamp, joint_stamp, now)
        if reason:
            self.last_clear = self.clear_pairs = 0
            return reason
        stamp = min(row["stamps"])
        if stamp > self.last_clear:
            self.last_clear = stamp
            self.clear_pairs += 1
        return None if self.clear_pairs >= 3 else "Confirming three clear camera pairs"

    def assess(self, row, latest_hand, thor_stamp, joint_stamp, now):
        if not 0 <= now - joint_stamp < 250_000_000:
            return "Joint feedback unavailable"
        if not 0 <= now - thor_stamp < SCENE_AGE_NS:
            return "Awaiting paired Thor inference"
        if not row or not row.get("camera_pair_valid") or not 0 <= now - min(row["stamps"]) < FRESH_NS:
            return "Waiting for fresh chest and wrist images"
        if not (row["hands"] or row["wrist_boxes"]):
            return None
        packet = current_geometry(latest_hand, row, now)
        boxes = metric_boxes(packet, now, row["stamps"])
        if boxes is None:
            return "Hand detected. Waiting for 3D localization"
        lo, hi = self.workspace
        if any(np.all(a <= hi) and np.all(b >= lo) for a, b in np.asarray(boxes).reshape(-1, 2, 3) * .001):
            return "Hand inside the work area"
        return None


class StopLease:
    """Only this trial's live viewer can clear the command interlock."""

    def __init__(self):
        self.source = None
        self.stamp = 0
        self.stopped = True
        self.latched = False
        self.active = False

    def receive(self, stop, gid, stamp, now):
        if not 0 <= now - stamp < STOP_AGE_NS or (self.source and self.source != gid) or stamp <= self.stamp:
            if self.active:
                self.latched = True
            return
        self.source, self.stamp, self.stopped = gid, stamp, stop
        if self.active and stop:
            self.latched = True

    def hold(self):
        self.stopped = True
        if self.active:
            self.latched = True

    def check(self, now=None):
        now = time.time_ns() if now is None else now
        if self.latched or self.stopped or not 0 <= now - self.stamp < STOP_AGE_NS:
            if self.active:
                self.latched = True
            raise HandStop("Perception requested STOP or its heartbeat is missing")
