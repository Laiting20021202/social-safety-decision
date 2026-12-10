"""Landmark-to-route checks using known projections. No hardware invocation."""

import numpy as np
import pytest

from hand_relation import Relations
from sim3d.test_stereo import packets, project


def example(shift=0):
    views = packets()
    for view in views:
        view["stamp_ns"] += shift
    a = views[0]
    points = np.column_stack([np.linspace(.01, .08, 21), np.linspace(.03, .06, 21),
                              np.linspace(.6, .62, 21)])
    xyz = points @ a["base_from_optical"][:3, :3].T + a["base_from_optical"][:3, 3]
    xyz[:, 1] -= shift * 1e-9 * .5
    return views, {i: [project(xyz, v["K"], v["base_from_optical"])]
                   for i, v in enumerate(views)}


def test_reciprocal_stereo_speed_and_repeated_stamp():
    rel = Relations()
    packet = rel.update(*example())
    assert packet["hands"][0]["support"] == 21
    assert packet["hands"][0]["velocity"] is None
    packet = rel.update(*example(100_000_000))
    np.testing.assert_allclose(packet["hands"][0]["velocity"], [0., -.5, 0.], atol=1e-6)
    with pytest.raises(ValueError, match="reordered"):
        rel.update(*example(100_000_000))


def test_one_view_and_ambiguous_pairs_keep_cones():
    views, boxes = example()
    packet = Relations().update(views, {1: boxes[1]})
    assert packet["unresolved"] == [False, True] and not packet["hands"]
    boxes[0].append(boxes[0][0] + [12, 0])
    packet = Relations().update(views, boxes)
    assert packet["unresolved"] == [True, True] and not packet["hands"]


def test_invalid_landmark_cannot_become_clear():
    views, boxes = example()
    boxes[0][0][1, 0] = np.nan
    with pytest.raises(ValueError, match="landmark"):
        Relations().update(views, boxes)


def test_reversed_camera_order_fails():
    views, boxes = example()
    with pytest.raises(ValueError, match="chest then wrist"):
        Relations().update(views[::-1], boxes)
