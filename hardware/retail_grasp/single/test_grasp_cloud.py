"""Point labels use the same depth measurements as the displayed surface."""

import numpy as np

from grasp_cloud import measured_points


def test_points_and_pouch_use_the_same_aligned_depth():
    rgb = np.full((32, 32, 3), (21, 40, 180), dtype=np.uint8)
    depth = np.full((32, 32), 400, dtype=np.uint16)
    depth[9:16, 9:16] = 0
    k = np.array([[300, 0, 16], [0, 300, 16], [0, 0, 1]])
    polygon = np.array([[0, 0], [16, 0], [16, 16], [0, 16]])
    surface, colors, pouch = measured_points(rgb, depth, k, np.eye(4), polygon)
    assert 0 < len(pouch) < len(surface)
    assert np.allclose(surface[:, 2], .4)
    assert np.all(colors == [180, 40, 21])
    assert all(np.any(np.all(surface == point, axis=1)) for point in pouch)
