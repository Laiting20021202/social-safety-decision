"""Synthetic stationary shelf and visual observations for networkless GenericSystem tests."""

import json

from route import JOINTS, LEFT_FINGER


def mock_input(folder, xml, rest):
    scene = {
        "deck_z_m": 0.1123,
        "board_x_m": 0.4059,
        "occupied_front_m": 0.3543,
        "occupied_center_m": [0.3846, -0.0712, 0.2682],
        "visible_bounds_m": [[0.238, -0.213], [0.401, 0.161]],
    }
    cells = [[u, v] for u in range(24, 40) for v in range(-21, 16)]
    slots = [[x, -0.0712, 0.2123] for x in (0.3093, 0.2943, 0.2793, 0.2643)]
    q = dict(zip(JOINTS, rest))
    q[LEFT_FINGER] = 0.0
    (folder / "native.urdf").write_text(xml)
    (folder / "request.json").write_text(
        json.dumps(
            {
                "active": True,
                "joints": q,
                "scene": scene,
                "deck_cells": cells,
                "obstacles": [],
                "slots": slots,
            }
        )
    )
