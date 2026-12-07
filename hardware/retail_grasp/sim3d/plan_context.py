"""CPU validation of pinned simulation fixtures and RGB-bound planning context.

The support-contact allowance is a bounded Isaac contact experiment, not a
force/deep-contact safety guarantee. No hardware or actuator API is exposed.
"""

import copy
import hashlib
import itertools
import json
import re

import numpy as np
from sim3d import known_objects

STUDY_SHA = "3fe2c2f8876ddd4b989ce9c39a7afb1df25ecb8b53426fc07fe2b25d280ff6d9"
FIXTURE_SIZES = {
    "floor": [2.0, 2.0, 0.04],
    "support": [0.16, 0.15, 0.47],
    "feed_table": [0.23, 0.35, 0.03],
    "feed_edge": [0.009, 0.17, 0.036],
    "shelf": [0.204, 0.30, 0.04],
    "backboard": [0.018, 0.33, 0.26],
}
MAX_REPAIR_M = 0.002
MAX_VERTICAL_M = 0.0003
MAX_ROTATION_RAD = np.deg2rad(0.2)
NUMERIC_M = 1e-6


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def fixture_manifest(value):
    """Accept only the six fixture types/dimensions in the pinned study scene."""
    if (
        not isinstance(value, dict)
        or value.get("scene_kind") != "pinned_three_bag"
        or value.get("study_sha256") != STUDY_SHA
        or value.get("frame") != "openarm_body_link0"
        or type(value.get("initial_registered_pouches")) is not int
        or value["initial_registered_pouches"] != 0
        or not isinstance(value.get("boxes"), list)
        or len(value["boxes"]) != len(FIXTURE_SIZES)
    ):
        raise ValueError("Unverified pinned simulation fixture manifest")
    boxes = {}
    for item in value["boxes"]:
        label = item.get("id")
        center, size = (
            np.asarray(item.get("center"), float),
            np.asarray(item.get("size"), float),
        )
        if (
            label not in FIXTURE_SIZES
            or label in boxes
            or center.shape != (3,)
            or size.shape != (3,)
            or not np.isfinite(center).all()
            or not np.isfinite(size).all()
            or (abs(center) > 3).any()
            or not np.allclose(size, FIXTURE_SIZES[label], atol=1e-9, rtol=0)
        ):
            raise ValueError("Simulation fixture differs from pinned geometry")
        boxes[label] = {"id": label, "center": center.tolist(), "size": size.tolist()}
    if set(boxes) != set(FIXTURE_SIZES):
        raise ValueError("Missing pinned simulation fixture")
    centers = {key: np.asarray(item["center"]) for key, item in boxes.items()}
    if (
        not np.allclose(centers["floor"], [0, 0, -0.49], atol=1e-9, rtol=0)
        or not np.allclose(centers["support"], [0, 0, -0.235], atol=1e-9, rtol=0)
        or not np.allclose(
            centers["backboard"] - centers["shelf"],
            [0.111, 0, 0.150],
            atol=1e-9,
            rtol=0,
        )
        or not np.isclose(centers["shelf"][1], -0.13, atol=1e-9, rtol=0)
        or not np.isclose(centers["feed_table"][0], 0.04, atol=1e-9, rtol=0)
        or not np.allclose(
            (centers["feed_edge"] - centers["feed_table"])[1:],
            [0.035, 0.033],
            atol=1e-9,
            rtol=0,
        )
    ):
        raise ValueError("Simulation fixture frame/layout mismatch")
    return {**copy.deepcopy(value), "boxes": list(boxes.values())}


def observation(command):
    """Bind actual q16 and held pose to the frame used by this request."""
    value = command.get("sim_observation")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError("Invalid simulation observation")  # noqa: TRY004 - protocol boundary uses ValueError
    tick, phase = value.get("tick"), value.get("phase")
    source_q = np.asarray(value.get("source_q16"), float)
    q = np.asarray(command.get("q"), float)
    if (
        type(tick) is not int
        or tick < 0
        or not isinstance(phase, str)
        or not phase
        or len(phase) > 100
        or source_q.shape != (16,)
        or q.shape != (15,)
        or not np.isfinite(source_q).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid simulation observation tick/phase/q16")
    candidate = command.get("observer_candidate_left", False)
    if type(candidate) is not bool:
        raise ValueError("Invalid observer-candidate marker")
    repair = phase == "repair_backing" or command.get("phase") == "repair_backing"
    if candidate:
        if command.get("op") != "validate" or repair:
            raise ValueError(
                "Candidate left pose is restricted to ordinary observer validation"
            )
        points = np.asarray(command.get("points"), float)
        if (
            points.ndim != 2
            or points.shape[1:] != (15,)
            or not len(points)
            or not np.allclose(points[:, :7], q[:7], atol=1e-8, rtol=0)
        ):
            raise ValueError(
                "Observer candidate must stay fixed throughout right validation"
            )
        match = np.allclose(q[7:], source_q[7:15], atol=1e-8, rtol=0)
    else:
        match = np.allclose(q, source_q[:15], atol=1e-8, rtol=0)
    if not match:
        raise ValueError("Planning q differs from source observation")
    raw_held = value.get("held_transform")
    if not isinstance(raw_held, list):
        raise ValueError("Missing simulation held-transform state")  # noqa: TRY004 - protocol boundary uses ValueError
    held = None if not raw_held else known_objects.rigid(raw_held).copy()
    attachment_source = value.get("attachment_source")
    if attachment_source not in ("rgb_fit", "taught_assisted_pickup", "none"):
        raise ValueError("Missing explicit simulation attachment source")
    if (held is not None) != (attachment_source == "rgb_fit"):
        raise ValueError("Attachment source differs from observed held transform")
    if attachment_source == "taught_assisted_pickup" and repair:
        raise ValueError(
            "Backing correction requires RGB-held source, not assisted pickup"
        )
    if held is not None:
        if np.linalg.norm(held[:3, 3]) > 0.35:
            raise ValueError("Held transform exceeds 0.35 m tool-local bound")
        source = value.get("held_source")
        if (
            not isinstance(source, dict)
            or type(source.get("source_tick")) is not int
            or not 0 <= source["source_tick"] <= tick
            or not isinstance(source.get("source_rgb_array_sha256"), list)
            or len(source["source_rgb_array_sha256"]) != 2
            or not all(
                isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)
                for s in source["source_rgb_array_sha256"]
            )
        ):
            raise ValueError("Held transform lacks timestamp-bound RGB source")
        expected = np.linalg.solve(
            known_objects.rigid(source.get("source_tool_pose")),
            known_objects.rigid(source.get("source_rgb_pose")),
        )
        if not np.allclose(held, expected, atol=1e-5, rtol=0):
            raise ValueError("Held transform differs from its RGB/FK source")
    if "loaded" in command and (
        type(command["loaded"]) is not bool
        or command["loaded"] != (attachment_source != "none")
    ):
        raise ValueError("Loaded flag differs from observed held object")
    objects = known_objects.validate(value.get("world_objects"), tick)
    ids = [obj["id"] for obj in objects]
    if ids != [f"pouch_{i + 1}" for i in range(len(ids))]:
        raise ValueError("Known pouches are not in confirmed release order")
    if repair and (
        phase != "repair_backing"
        or command.get("phase") != "repair_backing"
        or command.get("op") != "validate"
        or command.get("side", "right") != "right"
        or held is None
        or command.get("raised") is not False
    ):
        raise ValueError(
            "Backing contact scope requires loaded right validation in repair_backing"
        )
    return {
        "tick": tick,
        "phase": phase,
        "held": held,
        "attachment_source": attachment_source,
        "source_q16": source_q.copy(),
        "world_objects": copy.deepcopy(objects),
        "sha256": digest(value),
        "repair": repair,
    }


def repair_path(command, context, fk):
    """Independently check every submitted point and each segment midpoint in FK."""
    if not context["repair"]:
        return None
    points = np.asarray(command.get("points"), float)
    start = np.asarray(command["q"], float)
    if (
        points.ndim != 2
        or points.shape[1:] != (15,)
        or not 1 <= len(points) <= 15000
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid backing correction profile")
    if not np.allclose(points[:, :7], start[:7], atol=1e-8, rtol=0) or not np.allclose(
        points[:, 14], start[14], atol=1e-6, rtol=0
    ):
        raise ValueError("Backing correction moved left arm or changed grip")
    if np.max(abs(points[0, 7:14] - start[7:14])) > 0.010:
        raise ValueError("Backing profile start differs from measured joints")
    profile = np.vstack([start, points])
    # The bridge supplies trajectory samples; independently add intermediate
    # joint samples so a large joint-space excursion cannot hide between them.
    dense = [profile[0]]
    for a, b in itertools.pairwise(profile):
        count = max(2, int(np.ceil(np.sum(abs(b[7:14] - a[7:14])) / 0.002)))
        if len(dense) + count > 15000:
            raise ValueError("Excessive backing correction profile")
        dense.extend(a + (b - a) * (i / count) for i in range(1, count + 1))
    poses = np.stack([known_objects.rigid(fk(row[7:14])) for row in dense])
    delta = poses[:, :3, 3] - poses[0, :3, 3]
    distance = np.linalg.norm(delta, axis=1)
    cosine = (np.trace(poses[:, :3, :3] @ poses[0, :3, :3].T, axis1=1, axis2=2) - 1) / 2
    angle = np.arccos(np.clip(cosine, -1, 1))
    if (
        distance.max() > MAX_REPAIR_M + NUMERIC_M
        or abs(delta[:, 2]).max() > MAX_VERTICAL_M + NUMERIC_M
        or angle.max() > MAX_ROTATION_RAD + 1e-8
    ):
        raise ValueError(
            "Backing correction exceeds 2 mm/0.3 mm vertical/0.2 degree bounds"
        )
    first_pose = known_objects.rigid(fk(points[0, 7:14]))
    if np.linalg.norm(first_pose[:3, 3] - poses[0, :3, 3]) > 0.0005 + NUMERIC_M:
        raise ValueError("Backing start drift exceeds 0.5 mm")
    objects = context["world_objects"]
    if len(objects) >= 3:
        raise ValueError("No fourth-pouch backing correction in pinned scene")
    support = objects[-1]["id"] if objects else "backboard"
    return {
        "points": np.asarray(dense),
        "allowed_pairs": [("carried_pouch", "shelf"), ("carried_pouch", support)],
        "maximum_displacement_m": float(distance.max()),
        "maximum_vertical_m": float(abs(delta[:, 2]).max()),
        "maximum_rotation_rad": float(angle.max()),
        "contact_scope": "simulation_only_not_force_or_deep_contact_safety",
    }
