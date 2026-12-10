"""RGB-tracked released pouches remain explicit world collision objects.

They are not external intrusions, but never disappear from planning geometry.
Human evidence overrides ownership at the consumer. Source ticks/hashes record
the measurement age; this module does not infer that an old pose is unchanged.
"""

import re

import numpy as np

FILTER_MARGIN = 0.006


def rigid(value):
    pose = np.asarray(value, float)
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1])
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)
    ):
        raise ValueError("Invalid known-object rigid pose")
    return pose


def validate(objects, tick):
    result = []
    if not isinstance(objects, list) or len(objects) > 3:
        raise ValueError("Invalid known-object set")
    for item in objects:
        pose, half = rigid(item["pose"]), np.asarray(item["half"], float)
        if (
            item["id"] not in ("pouch_1", "pouch_2", "pouch_3")
            or item["id"] in [r["id"] for r in result]
            or item["source_kind"] not in ("dual_rgb_print", "released_fk_prior")
            or type(item["source_tick"]) is not int
            or not 0 <= item["source_tick"] <= tick
            or pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)
            or half.shape != (3,)
            or not np.allclose(half, [0.020, 0.075, 0.100])
            or len(item["source_rgb_array_sha256"]) != 2
            or not all(
                isinstance(s, str) and re.fullmatch("[a-f0-9]{64}", s)
                for s in item["source_rgb_array_sha256"]
            )
        ):
            raise ValueError("Unverified RGB world object")
        if item["source_kind"] == "released_fk_prior":
            if (
                type(item.get("pose_tick")) is not int
                or not item["source_tick"] <= item["pose_tick"] <= tick
            ):
                raise ValueError("Invalid detach pose timestamp")
            predicted = rigid(item["release_tool_pose"]) @ np.linalg.solve(
                rigid(item["source_tool_pose"]), rigid(item["source_rgb_pose"])
            )
            if not np.allclose(predicted, pose, atol=1e-6):
                raise ValueError("Detached pose differs from its RGB/FK source")
        result.append(dict(item))
    return result


def ownership(points, objects):
    owned = np.zeros(len(points), bool)
    for obj in objects:
        pose = np.asarray(obj["pose"])
        local = (points - pose[:3, 3]) @ pose[:3, :3]
        owned |= np.all(abs(local) <= np.asarray(obj["half"]) + FILTER_MARGIN, axis=1)
    return owned


def boxes(objects):
    result = []
    for obj in objects:
        pose = np.asarray(obj["pose"])
        extent = abs(pose[:3, :3]) @ (np.asarray(obj["half"]) + FILTER_MARGIN)
        result.append(
            np.r_[
                np.floor((pose[:3, 3] - extent) * 1000),
                np.ceil((pose[:3, 3] + extent) * 1000),
            ]
            .astype(int)
            .tolist()
        )
    return result
