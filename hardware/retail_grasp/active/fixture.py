"""Synthetic stationary shelf and visual observations for networkless GenericSystem tests."""

import json

from route import JOINTS, LEFT_FINGER


def mock_shelf():
    return {
        "deck_z_m": 0.1123,
        "board_x_m": 0.4059,
        "occupied_front_m": 0.3543,
        "occupied_center_m": [0.3846, -0.0712, 0.2682],
        "visible_bounds_m": [[0.238, -0.213], [0.401, 0.161]],
    }


def mock_input(folder, xml, rest):
    scene = mock_shelf()
    cells = [[u, v] for u in range(24, 40) for v in range(-21, 16)]
    slots = [[x, -0.0712, 0.2123] for x in (0.3093, 0.2943, 0.2793, 0.2643)]
    q = dict(zip(JOINTS, rest))
    q[LEFT_FINGER] = 0.0
    (folder / "native.urdf").write_text(xml)
    (folder / "request.json").write_text(
        json.dumps(
            {
                "active": True,
                "capture_sha256": "generic-system",
                "joints": q,
                "scene": scene,
                "deck_cells": cells,
                "obstacles": [],
                "slots": slots,
            }
        )
    )


def metric_rehearsal(active, report):
    """Exercise the native controller's pending, obstructed, and cleared states."""
    import time

    import numpy as np

    from active.metric_lane import MetricLane, packet
    from active.vision import Projection

    req = json.loads((active.folder / "request.json").read_text())
    req["chest"] = {
        "base_from_chest": np.eye(4).tolist(),
        "K": [[454, 0, 320], [0, 454, 180], [0, 0, 1]],
        "size": [360, 640],
    }
    active.capture = req["capture_sha256"]
    active.metric_projection = Projection(active.node, req)

    class Rehearsal(MetricLane):
        def __init__(self):
            super().__init__(active.capture, report)
            self.trigger = None
            self.last = 0

        def current(self, lease):
            blocked = False
            now = time.monotonic()
            if (
                active.phase == "carry_to_shelf"
                and active.sweep is not None
                and self.trigger is None
            ):
                self.trigger = now
                report("rehearsal_3d_intrusion", phase=active.phase)
            if self.trigger is not None:
                blocked = now - self.trigger < 0.65
            if now - self.last >= 0.08:
                self.last = now
                scene = {
                    "stamp_ns": time.time_ns(),
                    "capture_sha256": self.capture,
                    "frame": "openarm_body_link0",
                    "context": self.context,
                    "covered": False,
                    "clear_count": 3,
                    "boxes_mm": [[145, -280, 140, 380, -55, 420]] if blocked else [],
                }
                lease.temporal = packet(b"TEMPORAL " + json.dumps(scene).encode())
            return super().current(lease)

    return Rehearsal()
