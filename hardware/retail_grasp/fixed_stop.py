"""Read the display's independent hand workspace stop and require a fresh ROS lease."""

import time

import numpy as np

from active.hand_stop import FRESH_NS, HandStop
from active.hand_voxel_gate import current_geometry, metric_boxes

STOP_AGE_NS = 350_000_000
SCENE_AGE_NS = 1_250_000_000
HAND_INSIDE = "Hand inside the work area"
HAND_UNRESOLVED = "Hand detected. Waiting for 3D localization"
CONFIRM_CLEAR = "Confirming three clear camera pairs"
WAIT_PAIR = "Waiting for fresh chest and wrist images"
WAIT_SCENE = "Waiting for verified Thor scene"


def fresh_pair(stamps, now):
    return (isinstance(stamps, (list, tuple)) and len(stamps) == 2
            and all(type(stamp) is int and stamp > 0 and 0 <= now - stamp < FRESH_NS for stamp in stamps)
            and abs(stamps[0] - stamps[1]) <= 45_000_000)


class WorkspaceStop:
    def __init__(self, workspace):
        self.workspace = np.asarray(workspace)
        self.last_clear = (0, 0)
        self.clear_pairs = 0

    def reason(self, row, latest_hand, thor_stamp, joint_stamp, now, *, hand_stamps=(0, 0)):
        reason = self.assess(row, latest_hand, thor_stamp, joint_stamp, now, hand_stamps=hand_stamps)
        if (reason == WAIT_PAIR and self.clear_pairs >= 3 and fresh_pair(self.last_clear, now)
                and 0 <= now - thor_stamp < SCENE_AGE_NS):
            # A brief pairing gap cannot extend the clearance or count as a new observation.
            return None
        if reason:
            self.clear_pairs = 0
            return reason
        stamps = tuple(row["stamps"])
        if all(new > old for new, old in zip(stamps, self.last_clear)):
            self.last_clear = stamps
            self.clear_pairs += 1
        return None if self.clear_pairs >= 3 and fresh_pair(self.last_clear, now) else CONFIRM_CLEAR

    def assess(self, row, latest_hand, thor_stamp, joint_stamp, now, *, hand_stamps=(0, 0)):
        if not 0 <= now - joint_stamp < 250_000_000:
            return "Joint feedback unavailable"
        stamps = row["stamps"] if row else (0, 0)
        # A hand in a newer unpaired exposure overrides an earlier clear pair.
        if any(observed > paired and 0 <= now - observed < FRESH_NS
               for observed, paired in zip(hand_stamps, stamps)):
            return HAND_UNRESOLVED
        clear = not row or not (row["hands"] or row["wrist_boxes"])
        if not row or not row.get("camera_pair_valid") or not fresh_pair(stamps, now):
            return WAIT_PAIR if clear else HAND_UNRESOLVED
        if not 0 <= now - thor_stamp < SCENE_AGE_NS:
            return WAIT_SCENE if clear else HAND_UNRESOLVED
        if clear:
            return None
        packet = current_geometry(latest_hand, row, now)
        boxes = metric_boxes(packet, now, stamps)
        if boxes is None:
            return HAND_UNRESOLVED
        lo, hi = self.workspace
        if any(np.all(a <= hi) and np.all(b >= lo) for a, b in np.asarray(boxes).reshape(-1, 2, 3) * .001):
            return HAND_INSIDE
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
