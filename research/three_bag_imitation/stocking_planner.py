"""File transport between isolated Isaac and planning-only MoveIt processes."""
import json
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np


def publish(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, allow_nan=False))
    os.replace(temporary, path)


class MoveItRejected(RuntimeError):
    """The live scene rejects this path or one of its endpoints."""


class MoveItSession:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.last_result = None

    def plan(self, start, knots, left, finger, packet_no, tool_from_bag, *,
             clear, last_hand_bounds=None, left_finger=0.023, unresolved_boxes=(), uncertain_payload=False, measured_film=False, full_welds=False, lateral_welds=False, recent_welds=False, empty_grip=False):
        if clear is not True:
            raise RuntimeError('hold for the hand observation')
        identifier = uuid4().hex
        outgoing = self.directory / (identifier + '.request')
        incoming = outgoing.with_suffix('.reply')
        request = dict(start=np.asarray(start).tolist(), knots=np.asarray(knots).tolist(),
                       left=np.asarray(left).tolist(), finger=float(finger), packet=int(packet_no),
                       left_finger=float(left_finger), tool_from_bag=np.asarray(tool_from_bag).tolist(),
                       unresolved_boxes=list(unresolved_boxes),
                       uncertain_payload=bool(uncertain_payload),
                       measured_film=bool(measured_film), full_welds=bool(full_welds), lateral_welds=bool(lateral_welds), recent_welds=bool(recent_welds), empty_grip=bool(empty_grip),
                       last_hand_bounds=None if last_hand_bounds is None else np.asarray(last_hand_bounds).tolist())
        began = time.monotonic()
        deadline = began+60.
        progress = outgoing.with_suffix('.progress')
        last_progress = None
        publish(outgoing, request)
        try:
            while not incoming.exists():
                now = time.monotonic()
                try:
                    stamp = progress.stat().st_mtime_ns
                except FileNotFoundError:
                    stamp = None
                if stamp is not None and stamp != last_progress:
                    last_progress = stamp
                    deadline = min(began+120.,now+60.)
                if now > deadline:
                    raise RuntimeError('MoveIt reply timeout, hold')
                time.sleep(.02)
            result = json.loads(incoming.read_text())
            self.last_result = result
            if not result['accepted']:
                raise MoveItRejected('MoveIt hold: ' + result['reason'])
            path = np.asarray(result['path'])
            if (path.ndim != 2 or path.shape[1] != 7 or len(path) < 2 or
                    not np.isfinite(path).all() or not np.allclose(path[0], start) or
                    max(abs(path[-1]-request['knots'][-1])) > .001):
                raise RuntimeError('unexpected MoveIt path')
            return path.tolist()
        finally:
            outgoing.unlink(missing_ok=True)
            incoming.unlink(missing_ok=True)
            progress.unlink(missing_ok=True)
