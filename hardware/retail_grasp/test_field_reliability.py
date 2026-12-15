"""Geometry ambiguity and continuous straight routes, without motors or GPU."""

import numpy as np
import pytest

from fixed_motion import straight_waypoints
from sim3d.hand_voxels import CHANNELS, ORIGIN, VOXEL_M, supported_components
from sim3d.test_stereo import packets, project
from stereo_check import audit_matches


def test_straight_transit_removes_only_redundant_stops():
    start = (0., 0., .02)
    goals = [(s, 2*s, .02) for s in (.01, .03, .06)]
    assert straight_waypoints(start, goals) == [goals[-1]]
    corner = (.07, .13, .02)
    assert straight_waypoints(start, [*goals, corner]) == [goals[-1], corner]
    assert straight_waypoints(start, [goals[-1], goals[0]]) == [goals[-1], goals[0]]
    assert straight_waypoints(start, [goals[-1], (*goals[-1][:2], .01)]) == [goals[-1], (*goals[-1][:2], .01)]


def hand_cells(groups, supported=True):
    shape = (5, 5, 18)
    probability = np.zeros(shape)
    features = np.zeros((CHANNELS, *shape))
    for z in groups:
        probability[1:4, 1:4, z] = 1
        if supported:
            features[12, 1:4, 1:4, z] = 1
    offset = np.array([10, 20, 15])
    k = np.array([[100., 0, 320], [0, 100., 180], [0, 0, 1.]])
    pose = np.eye(4)
    pose[:3, 3] = ORIGIN + (offset + [2., 2., -5.]) * VOXEL_M
    views = [dict(K=k, base_from_optical=pose)] * 2
    return probability, features, offset, views


def test_disconnected_depths_in_one_image_box_remain_unresolved():
    p, f, offset, views = hand_cells([3, 12])
    result, occupied = supported_components(p, .5, f, offset, views, [[[250, 110, 140, 140]], []])
    assert result == dict(boxes_m=[], unresolved=[[0], []], voxels=0)
    assert occupied.shape == (0, 3)


def test_decoder_without_surface_support_cannot_create_hand_cloud():
    p, f, offset, views = hand_cells([3], supported=False)
    result, occupied = supported_components(p, .5, f, offset, views, [[[250, 110, 140, 140]], []])
    assert result["unresolved"] == [[0], []] and not result["boxes_m"]
    assert not len(occupied)
    f[12, 1:4, 1:4, 3] = 1
    result, occupied = supported_components(p, .5, f, offset, views, [[[250, 110, 140, 140]], []])
    assert result["unresolved"] == [[], []] and result["voxels"] == len(occupied) == 9


def stereo_case(scale=1.):
    views = packets()
    y, x = np.mgrid[-.15:.15:12j, -.22:.22:16j]
    optical = np.c_[x.ravel(), y.ravel(), .65 + .04 * np.sin(x.ravel() * 18)]
    pose = views[0]["base_from_optical"]
    truth = optical @ pose[:3, :3].T + pose[:3, 3]
    uv = [project(truth, v["K"], v["base_from_optical"]) for v in views]
    measured = (truth - pose[:3, 3]) * scale + pose[:3, 3]
    arrays = dict(image_uv=np.stack(uv), pointmap_base=np.stack([measured] * 2),
                  point_confidence=np.full((2, len(truth)), 2.))
    return views, arrays, uv


def test_stereo_heldout_distinguishes_metric_geometry_from_confident_scale_error():
    views, arrays, uv = stereo_case()
    report = audit_matches(views, arrays, uv)
    assert report["passed"] and not report["independent_metrology"]
    assert all(v["p90_m"] < 1e-8 and v["heldout_points"] >= 8 for v in report["views"])
    views, arrays, uv = stereo_case(1.15)
    report = audit_matches(views, arrays, uv)
    assert not report["passed"]
    assert report["views"][0]["suggested_scale"] == pytest.approx(1/1.15)
    # More orientations of the same few features cannot pass as held-out data.
    with pytest.raises(ValueError, match="spatially independent"):
        audit_matches(views, {k: np.repeat(v[:, :4], 20, axis=1) for k, v in arrays.items()},
                      [np.repeat(v[:4], 20, axis=0) for v in uv])
