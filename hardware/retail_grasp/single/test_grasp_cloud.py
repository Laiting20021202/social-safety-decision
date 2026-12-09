"""The RViz layers share the paired-RGB head's voxel grid and class IDs."""

import numpy as np

from grasp_cloud import display_layers
from sim3d.temporal_pair import ORIGIN, VOXEL_M


def test_rgb_support_and_semantic_candidates_share_the_model_frame():
    geometry = np.zeros((19, 3, 3, 3), dtype="u1")
    classes = np.zeros((3, 3, 3), dtype="u1")
    geometry[0, 1, 2, 0] = 128
    geometry[4:7, 1, 2, 0] = [128, 64, 16]
    geometry[0, 2, 1, 0] = 76
    classes[1, 2, 0], classes[2, 1, 0] = 2, 1
    (xyz, colors), (fixture, _), (pouch, _) = display_layers(dict(geometry=geometry, classes=classes))
    np.testing.assert_allclose(xyz, [np.asarray(ORIGIN) + np.array([1.5, 2.5, .5]) * VOXEL_M])
    np.testing.assert_array_equal(colors, [[255, 128, 32]])
    np.testing.assert_array_equal(pouch, xyz)
    np.testing.assert_allclose(fixture, [np.asarray(ORIGIN) + np.array([2.5, 1.5, .5]) * VOXEL_M])
