"""The RViz layers share the paired-RGB head's voxel grid and class IDs."""

import numpy as np

from grasp_cloud import display_layers, pouch_surface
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
    assert fixture.shape == (0, 3)


def test_pouch_box_requires_current_print_and_matching_surface_points():
    from grasp_test import recognition_markers
    from visualization_msgs.msg import Marker
    import time

    mask = np.zeros((40, 40), "u1")
    mask[10:30, 10:30] = 1
    y, x = np.mgrid[0:40:3, 0:40:3]
    uv = np.stack((x, y), axis=-1)
    xyz = np.stack((x * .002, y * .003, y * 0 + .25), axis=-1)
    result = dict(image_uv=uv[None], pointmap_base=xyz[None], point_confidence=np.full((1, *x.shape), 2.))
    points, objects = pouch_surface(result, mask)
    assert len(points) == 36
    assert len(objects) == 1
    np.testing.assert_allclose(objects[0][2], [.039, .0585, .25])
    markers = recognition_markers(objects, time.time_ns()).markers
    assert [(m.type, len(m.points), m.text) for m in markers] == [
        (Marker.LINE_LIST, 24, ""), (Marker.TEXT_VIEW_FACING, 0, "Pouch")]
    empty, objects = pouch_surface(result, np.zeros_like(mask))
    assert len(empty) == 0 and objects == []
    result["point_confidence"][:] = 1
    empty, objects = pouch_surface(result, mask)
    assert len(empty) == 0
    gone = recognition_markers(objects, time.time_ns()).markers
    assert [m.action for m in gone] == [Marker.DELETEALL]
