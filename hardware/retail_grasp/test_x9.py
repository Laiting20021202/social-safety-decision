"""Offline X9 checks. No ROS graph or device is started."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from active.hand_voxel_gate import current_geometry, follow_preview
from single.planner import b3_approach
from sim3d.x9_survey import measure


def test_lane_retains_pickup_and_taught_order():
    poses = np.zeros((22, 7))
    poses[:, 2] = np.arange(22)/100.
    original = poses.copy()

    def fk(side, q, link):
        pose = np.eye(4)
        pose[:3, 3] = q[:3]
        return pose

    def ik(seed, goal):
        result = seed.copy()
        result[:3] = goal[:3, 3]
        return result

    solved = b3_approach(SimpleNamespace(fk=fk, ik=ik), poses)
    np.testing.assert_array_equal(poses, original)
    np.testing.assert_array_equal(solved[:11], original[:11])
    np.testing.assert_array_equal(solved[:, 2:], original[:, 2:])
    np.testing.assert_allclose(solved[-1, :2], [-.093, .094])
    assert np.all(np.diff(solved[10:, 0]) < 0)
    assert np.all(np.diff(solved[10:, 1]) > 0)


def test_survey_requires_actual_depth():
    image = np.zeros((360, 640, 3), dtype="u1")
    face = np.array([[230, 45], [410, 45], [410, 250], [230, 250]])
    with patch("scene.printed_face", return_value=(face, 120)), pytest.raises(ValueError, match="Incomplete"):
        measure(image, np.zeros(image.shape[:2]), np.eye(3), np.eye(4), None)


def test_current_stationary_hand_can_bridge_inference_but_not_empty_rgb():
    first, now = 10**9, 3*10**9
    box = [[121, 46, 85, 58]]
    palm = np.mgrid[0:21, 0:2].sum(axis=0).astype(float)
    sample = dict(stamps=[first]*2, hand_epoch=first, image_boxes=[box, []],
                  geometry_variant="completed_hand", chest_shapes=[palm])
    row = dict(stamps=[now-10**7]*2, hand_epoch=first, hands=box, wrist_boxes=[],
               hand_shapes=[palm+[3, 0]], camera_pair_valid=True)
    packet = current_geometry(sample, row, now, preview=True)
    assert follow_preview(packet, row, now) is sample
    assert current_geometry(sample, row, now) is None
    assert current_geometry(sample, dict(row, hands=[]), now, preview=True) is None
    assert current_geometry(sample, dict(row, hand_epoch=first+100), now, preview=True) is None
    assert current_geometry(sample, dict(row, camera_pair_valid=False), now, preview=True) is None
