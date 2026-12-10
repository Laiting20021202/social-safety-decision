"""Bind the simulated observer planner to measured payload and object records."""

import json

import numpy as np
from sim3d.known_objects import rigid, validate


def observation(sample):
    tick = int(sample["tick"])
    q = np.asarray(sample["q"], float)
    if q.shape != (16,) or not np.isfinite(q).all():
        raise ValueError("Missing observer q16")
    source = json.loads(str(sample.get("held_source_json", "{}")))
    loaded = bool(sample["loaded"])
    held = []
    attachment = "taught_assisted_pickup" if loaded else "none"
    if loaded and source:
        held = np.linalg.solve(
            rigid(source["source_tool_pose"]), rigid(source["source_rgb_pose"])
        ).tolist()
        attachment = "rgb_fit"
    return {
        "tick": tick,
        "phase": str(sample["phase"]),
        "source_q16": q.tolist(),
        "held_transform": held,
        "held_source": source if loaded and source else {},
        "attachment_source": attachment,
        "world_objects": validate(
            json.loads(str(sample.get("world_objects_json", "[]"))), tick
        ),
    }
