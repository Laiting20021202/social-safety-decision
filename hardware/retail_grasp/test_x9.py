"""Offline X9 checks. No ROS graph or device is started."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from active.hand_preview import HandPreview, ShelfEdge, rgb_extent
from active.hand_stop import FRESH_NS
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


def preview_row(stamp, count=1):
    return dict(stamps=[stamp]*2, camera_pair_valid=True, hands=[[30, 31, 50, 60]]*count,
                wrist_boxes=[], hand_shapes=[np.full((21, 2), 60.)]*count)


def test_first_hand_visible_thor_refinement_then_distinct_clear_pairs():
    track = HandPreview()
    t, step = 10**9, 80_000_000
    bounds = np.array([[.2, .1, .2], [.35, .3, .35]])
    chest = {"size": [360, 640]}
    with patch("active.hand_preview.rgb_extent", return_value=bounds.copy()):
        first = track.update(preview_row(t), chest, None, None, t)
        assert first[0] == t and first[2] == "RGB estimate"
        packet = {"boxes_m": [bounds + .005]}
        second = track.update(preview_row(t+step), chest, None, packet, t+step)
        assert second[2] == "Thor + RGB"
        assert np.max(np.abs(second[1]-bounds)) < .02
    empty = preview_row(t+2*step, 0)
    for now in (t+2*step, t+2*step+1):
        hold = track.update(empty, chest, None, None, now)
        assert hold[0] == t+step and hold[2] == "Last RGB"
    assert track.update(preview_row(t+3*step, 0), chest, None, None, t+3*step) is None


def test_partial_edge_requires_current_calibrated_foreground_and_cannot_rearm():
    track = HandPreview()
    chest = dict(K=[[460., 0., 320.], [0., 460., 180.], [0., 0., 1.]], size=[360, 640],
                 base_from_chest=[[0., 0., 1., 0.], [-1., 0., 0., 0.],
                                  [0., -1., 0., .4], [0., 0., 0., 1.]])
    ref = np.full((360, 640, 3), 160, "u1")
    detector = ShelfEdge(ref, dict(visible_bounds_m=[[.22, -.3]], occupied_front_m=.34))
    frame = ref.copy()
    frame[235:265, :45] = 90
    assert detector.observe(frame, chest) is None  # neutral shadow
    frame[235:265, 320:375] = [40, 50, 115]
    assert detector.observe(frame, chest) is None  # away from aisle edge
    frame[235:265, :45] = [40, 50, 115]
    edge = detector.observe(frame, chest)
    assert edge is not None and np.all(edge[0][1] > edge[0][0])
    row = preview_row(10**9, 0)
    assert track.update(row, chest, None, None, 10**9, edge=edge)[2] == "Edge estimate"
    assert track.update(row, chest, None, None, 10**9 + FRESH_NS, edge=edge) is None
    assert track.bounds is None
    assert track.update(dict(row, camera_pair_valid=False), chest, None, None, 10**9, edge=edge) is None
    assert track.update(preview_row(10**9, 2), chest, None, None, 10**9, edge=edge) is None


def test_short_landmark_loss_needs_real_foreground_and_cannot_refresh_last_pose():
    start = 10**9
    ref = np.full((360, 640, 3), 150, "u1")
    scene = dict(visible_bounds_m=[[.25, -.3]], occupied_front_m=.35)
    detector, track = ShelfEdge(ref, scene), HandPreview()
    frame = ref.copy()
    frame[64:180, 65:150] = [45, 55, 124]
    chest = {"size": [360, 640]}
    initial = preview_row(start)
    assert detector.foreground(frame, initial) is None
    bounds = np.array([[.18, .01, .24], [.32, .19, .37]])
    with patch("active.hand_preview.rgb_extent", return_value=bounds):
        track.update(initial, chest, None, None, start)
    for t in (start+90_000_000, start+190_000_000, start+300_000_000):
        row = preview_row(t, 0)
        region = detector.foreground(frame, row)
        assert region is not None
        assert detector.foreground(ref, row) is None
        stamp, box, source = track.update(row, chest, None, None, t, foreground=region)
        assert stamp == start and source == "Last RGB"
        np.testing.assert_array_equal(box, bounds)
    stale = preview_row(start+FRESH_NS, 0)
    assert detector.foreground(frame, preview_row(start+700_000_000, 0)) is None
    assert track.update(stale, chest, None, None, start+FRESH_NS, foreground=region) is None


def test_surveyed_foreground_tracks_motion_only_while_appearance_is_recent():
    from active.hand_voxel_gate import DISPLAY_OBSERVATION_NS

    t = 10**9
    chest = dict(K=[[460., 0., 320.], [0., 460., 180.], [0., 0., 1.]], size=[360, 640],
                 base_from_chest=[[0., 0., 1., 0.], [-1., 0., 0., 0.],
                                  [0., -1., 0., .4], [0., 0., 0., 1.]])
    scene = dict(visible_bounds_m=[[.25, -.3]], occupied_front_m=.35, deck_z_m=.21)
    ref = np.full((360, 640, 3), 150, "u1")
    detector, track = ShelfEdge(ref, scene), HandPreview(scene)
    frame = ref.copy()
    frame[64:180, 65:150] = [45, 55, 124]
    assert detector.foreground(frame, preview_row(t)) is None
    centers = []
    for i in range(1, 7):
        now = t + i*90_000_000
        row = preview_row(now, 0)
        region = detector.foreground(np.roll(frame, 6*i, axis=1), row)
        stamp, box, source = track.update(row, chest, None, None, now, foreground=region)
        assert stamp == now and source == "RGB track"
        centers.append(box.mean(0))
    np.testing.assert_allclose(np.array(centers)[:, 0], .25)
    assert np.all(np.diff(np.array(centers)[:, 1]) < 0)
    assert detector.foreground(ref, row) is None
    assert detector.foreground(frame, preview_row(t+DISPLAY_OBSERVATION_NS, 0)) is None
    invalid = dict(row, camera_pair_valid=False)
    assert track.update(invalid, chest, None, None, now, foreground=region) is None


def test_metric_projection_is_calibrated_and_rejects_degenerate_landmarks():
    rng = np.random.default_rng(542)
    points = rng.normal(0., .044, size=(21, 3))
    points[0], points[12] = [0., 0., 0.], [.18, 0., 0.]
    chest = dict(K=np.array([[450., 0., 320.], [0., 450., 180.], [0., 0., 1.]]),
                 base_from_chest=np.eye(4), size=[360, 640])
    camera = points + [-.075, .025, .48]
    uvz = camera @ chest["K"].T
    pixels = uvz[:, :2] / uvz[:, 2:] / 2
    lo, hi = rgb_extent(pixels, points, chest)
    assert (lo < camera).all() and (camera < hi).all()
    assert rgb_extent(pixels, np.zeros_like(points), chest) is None
    assert rgb_extent(pixels, None, chest) is None


def test_continuous_silhouette_bridge_requires_fresh_pixels_on_every_frame():
    from active.hand_voxel_gate import DISPLAY_NS
    ref = np.full((360, 640, 3), 150, "u1")
    detector = ShelfEdge(ref, dict(visible_bounds_m=[[.25, -.3]]))
    frame = ref.copy()
    frame[64:180, 65:150] = [45, 55, 124]
    t = 10**9
    assert detector.foreground(frame, preview_row(t)) is None
    for ms in range(100, 1700, 100):
        assert detector.foreground(frame, preview_row(t+ms*10**6, 0)) is not None
    assert detector.foreground(ref, preview_row(t+1650*10**6, 0)) is None
    assert detector.foreground(frame, preview_row(t+1700*10**6, 0)) is None
    assert detector.foreground(frame, preview_row(t+DISPLAY_NS, 0)) is None


def test_aisle_view_uses_measured_endpoints_and_rejects_a_blocked_waypoint():
    from unittest.mock import Mock
    from single.planner import ARM, Planning, pose
    start = np.array([.01, -.03, 0., 0., 0., 0., 0.])
    goal = np.array([.44, -1.10, .40, 1.34, .25, -.69, -1.16])
    task = Mock(q=dict(zip(ARM["left"], start)), req={"scene": {"fixture": "x9-b3-037"}},
                failure="shelf/wrist_camera")
    task.fk.side_effect = lambda side, q, link: pose(np.eye(3), [0, 0, q[3]*.15])
    task.valid.side_effect = lambda side, q: not (.23 < q[0] < .26 and q[1] < -.5)
    result = Planning.lift(task, goal)
    assert result["observer_waypoint"] == "outboard"
    np.testing.assert_equal(np.array(result["path"])[[0, -1]], [start, goal])
    assert result["validated_samples"] > 100
    task.plan.assert_not_called()
    task.valid.side_effect = lambda side, q: not (.23 < q[0] < .26)
    task.plan.side_effect = ValueError("no safe path")
    result = Planning.lift(task, goal)
    assert result["strategy"] == "HOLD" and "path" not in result


@pytest.mark.parametrize(("initial", "distance"), [(True, .055), (False, .060)])
def test_measured_press_leaves_room_for_grip_correction(initial, distance):
    from unittest.mock import Mock
    from single.planner import Planning
    front = .353
    slots = [[front-d, -.054, .314] for d in (.050, .055, .060, .062)]
    task = Mock(req=dict(scene=dict(fixture="x9-b3-037", occupied_front_m=front), slots=slots))
    task.record.return_value = dict(segments=[dict(name=s, q=[[0.]*7]) for s in ("lift", "seat")])
    task.valid.return_value = True
    # Refuse every proposal at the measured deck check. No IK or commands.
    task.supported_pose.return_value = False
    result = Planning.transfer(task, start=None if initial else np.zeros(7), tip_from_bag=np.eye(4))
    assert "hold" in result
    first = task.supported_pose.call_args_list[0].args[0]
    assert first[0, 3] == pytest.approx(front-distance)
    assert slots[0][0] == pytest.approx(front-.050)
    task.ik.assert_not_called()
