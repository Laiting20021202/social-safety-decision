"""Offline RGB perception checks. No camera, driver or controller."""

import cv2
import numpy as np
import pytest
from hand_flow import HandFlow
from relative_boxes import boxes
from replay_intervention import overlap
from rgb_start import CAMERAS, color


def test_rgb_initialization_rejects_depth():
    data = {
        "camera1_stamps": np.array([1, 2]),
        "camera1_serial": CAMERAS["camera1"],
        "camera1_K": np.eye(3),
        "camera1_D": np.zeros(5),
        "camera1_model": "plumb_bob",
        "camera1_jpeg": cv2.imencode(".jpg", np.zeros((40, 80, 3), "u1"))[1],
        "camera1_size": [40, 80],
    }
    assert color(data, "camera1")[0].shape == (40, 80, 3)
    with pytest.raises(ValueError, match="RGB-only"):
        color({**data, "fixed_left_depth": np.ones(1)}, "camera1")


def test_hand_flow_reprojects_late_seed_then_expires():
    frame = np.random.default_rng(23).integers(0, 256, (96, 96, 3), dtype="u1")
    seed = np.zeros((96, 96), "u1")
    seed[28:65, 28:65] = 1
    blank = np.zeros_like(seed)
    tracker = HandFlow()
    tracker.update(1, frame, blank)
    moved = np.roll(frame, 5, axis=1)
    mask = tracker.update(60_000_001, moved, blank, (1, seed))
    assert np.count_nonzero(mask & np.roll(seed, 5, axis=1)) > 1250
    assert not tracker.update(400_000_001, moved, blank).any()


def test_relative_surface_requires_mask_and_id():
    uv = np.indices((12, 25)).reshape(2, -1)[::-1].T
    xyz = np.c_[uv, np.ones(len(uv))] * 0.01
    masks = np.zeros((2, 12, 25), "u1")
    masks[0, :, :10] = 1
    masks[1, :, 15:] = 1
    ids = np.array([[0, 7, 5, 5], [1, 2, 20, 5]])
    assert [obj[:2] for obj in boxes(xyz, uv, masks, ids)] == [(0, 7), (1, 2)]
    assert not boxes(xyz, uv, masks, ids[:0])
    assert not boxes(xyz, uv, masks * 0, ids)


def test_replay_requires_route_overlap():
    path = np.array([[2, 4], [4, 8]])
    assert overlap([[5, 8, 7, 12]], path, 1)
    assert not overlap([[6, 8, 7, 12]], path, 1)


def test_no_second_model_load_without_verified_mount(tmp_path, monkeypatch):
    import rgb_start

    monkeypatch.delenv("OPENARM_RGB_MOUNT", raising=False)
    monkeypatch.setattr(rgb_start, "initial", lambda *_: pytest.fail("GPU started"))
    with pytest.raises(ValueError, match="OPENARM_RGB_MOUNT"):
        rgb_start.registered(tmp_path)
