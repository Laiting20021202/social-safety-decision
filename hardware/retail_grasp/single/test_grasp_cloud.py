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


def test_chest_cloud_uses_the_current_pointmap_and_independent_metric_landmarks():
    from types import SimpleNamespace
    from grasp_cloud import chest_surface
    from numpy.testing import assert_raises

    k = np.array([[454., 0, 320.], [0, 454., 180.], [0, 0, 1.]])
    base = np.eye(4)
    raw = np.full((120, 160), .8, dtype=np.float32)
    image = np.full((360, 640, 3), [10, 33, 201], dtype="u1")
    v, u = np.mgrid[110:250:16, 200:465:16]
    uv = np.column_stack((u.ravel(), v.ravel()))
    measured = np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(k).T * .4
    base[0, 3] = .3
    fixture = SimpleNamespace(board_matches=lambda im: (measured + base[:3, 3], uv))
    xyz, colors, _, count = chest_surface(raw, image, k, base, fixture)
    assert len(xyz) > 30 and count >= 32
    np.testing.assert_allclose(xyz[:, 2], .4)
    np.testing.assert_array_equal(colors[0], [201, 33, 10])
    with assert_raises(ValueError):
        chest_surface(raw*0, image, k, base, fixture)


def test_released_pouch_keeps_identity_when_the_gripper_retracts_and_images_drop():
    from grasp_tracks import PouchTrack, held_adjustment
    from relative_boxes import HELD_SIZE
    from route_view import wireframe
    from active.pouch import corrected_grasp

    track = PouchTrack.__new__(PouchTrack)
    track.command = None
    track.package_size = HELD_SIZE.copy()
    pose = corrected_grasp(np.eye(4), [.008, -.004, .05], jaw_plane=True)
    points = wireframe([(pose[:3, 3], HELD_SIZE, pose[:3, :3])])
    track.set_grip(points, False, True, 10)
    track.measurement = track.command, 12, pose, ["chest", "wrist"]
    obj = track.current(13, np.eye(4))
    assert "chest+wrist" in track.label(obj, 13)
    row = dict(phase="held", stamp_ns=12, eyes=obj["eyes"], tip_from_pouch=obj["offset"].tolist())
    np.testing.assert_allclose(held_adjustment(row, np.eye(4), 14), [.008, -.004, .05])
    assert held_adjustment(row, np.eye(4), 2_000_000_013) is None
    track.set_grip(points, True, False, 15)
    assert track.current(14, None) is None
    released = track.current(20, None)
    np.testing.assert_allclose(released["frame"], pose, atol=1e-15)
    assert track.displayable(released, 20)
    assert track.displayable(released, 700_000_016)
    track.measurement = track.command, 25, pose, ["wrist"]
    away = np.eye(4)
    away[:3, 3] = [1., 1., 1.]
    obj = track.current(3_000_000_000, away)
    np.testing.assert_allclose(obj["frame"], pose)
    assert track.label(obj, 3_000_000_000) == "Placed pouch / Occluded / Last seen"
    assert track.displayable(obj, 2_000_000_025)
    assert track.displayable(obj, 3_000_000_000)
    track.measurement = track.command, 3_100_000_000, pose, ["chest", "wrist"]
    assert track.displayable(track.current(3_100_000_001, None), 3_100_000_001)
    track.set_grip(None, False, False, 0)
    assert track.current(4_000_000_000, None) is None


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
        (Marker.LINE_LIST, 24, ""), (Marker.TEXT_VIEW_FACING, 0, "Shelf pouch")]
    empty, objects = pouch_surface(result, np.zeros_like(mask))
    assert len(empty) == 0 and objects == []
    result["point_confidence"][:] = 1
    empty, objects = pouch_surface(result, mask)
    assert len(empty) == 0
    gone = recognition_markers(objects, time.time_ns(), [(m.ns, m.id) for m in markers]).markers
    assert len(gone) == 2 and all(m.action == Marker.DELETE for m in gone)


def test_shelf_and_held_pouches_remain_separate_even_on_the_same_pixels():
    from grasp_test import held_markers
    from visualization_msgs.msg import Marker
    from route import SHELF

    mask = np.ones((4, 4), "u1")
    y, x = np.mgrid[:4, :4]
    shelf = np.dstack((.38 + .001*x, -.05 + .002*y, .22 + .002*y))
    held = shelf + [-.09, -.1, .05]
    result = dict(image_uv=np.stack([np.tile(np.dstack((x, y)), (2, 1, 1))]),
                  pointmap_base=np.stack([np.concatenate([shelf, held])]),
                  point_confidence=np.ones((1, 8, 4))*2.)
    points, objects = pouch_surface(result, mask, np.array([[.36, -.14, .12], [.41, .03, .36]]))
    np.testing.assert_allclose(points, shelf.reshape(-1, 3))
    assert len(objects) == 1
    offset = np.eye(4)
    offset[:3, 3] = [.05, .003, .072]
    held = held_markers(offset).markers
    assert all(m.frame_locked and m.header.frame_id == SHELF["tip_link"] for m in held)
    center = np.mean([[p.x, p.y, p.z] for p in held[0].points], axis=0)
    np.testing.assert_allclose(center, offset[:3, 3])
    assert held[1].text == "Held pouch / FK"
    corrected = held_markers(offset, rgb_corrected=True).markers
    assert corrected[1].text == "Held pouch / RGB-corrected FK"
    assert corrected[0].points == held[0].points
    assert [m.action for m in held_markers(None).markers] == [Marker.DELETEALL]


def test_3d_hand_tracks_only_exact_stereo_and_expires_independently_of_shelf():
    from grasp_cloud import VisibleHands
    from grasp_test import recognition_markers
    from active.hand_stop import FRESH_NS
    from test_hand_relation import example
    from visualization_msgs.msg import Marker

    hands = VisibleHands()

    def sample(delta):
        v, pts = example(delta)
        row = dict(stamps=[i["stamp_ns"] for i in v], hand_shapes=[pts[0][0]/2],
                   wrist_shapes=[pts[1][0]/2], wrist_view=dict(K=v[1]["K"], size=[360, 640],
                   candidates=[v[1]["base_from_optical"]]))
        return row, dict(K=v[0]["K"], base_from_chest=v[0]["base_from_optical"], size=[360, 640])

    row, chest = sample(0)
    first = hands.update(row, chest, row["stamps"][1])
    row, chest = sample(100_000_000)
    second = hands.update(row, chest, row["stamps"][1])
    assert len(first) == len(second) == 1 and first[0][1] == second[0][1]
    np.testing.assert_allclose(second[0][2]-first[0][2], [0., -.05, 0.], atol=1e-6)
    sent = recognition_markers(second, row["stamps"][0], now=row["stamps"][1]).markers
    assert sent[0].lifetime.nanosec == FRESH_NS-30_000_000
    ids = [(m.ns, m.id) for m in sent]
    expired = recognition_markers(second, row["stamps"][0], ids, now=row["stamps"][0]+FRESH_NS).markers
    assert all(m.action == Marker.DELETE and m.ns.startswith("relative_1_") for m in expired)
    for delta, change in ((200_000_000, "single"), (300_000_000, "pose"), (400_000_000, "stale")):
        row, chest = sample(delta)
        if change == "single":
            row["hand_shapes"] = []
        if change == "pose":
            row["wrist_view"]["candidates"] *= 2
        now = row["stamps"][1] + (FRESH_NS if change == "stale" else 0)
        assert not hands.update(row, chest, now)


def test_current_uncovered_print_is_filtered_but_an_occluding_finger_is_retained():
    from pathlib import Path
    from unittest.mock import patch
    import cv2
    from grasp_images import PrintedSurface
    from grasp_test import HandWatch

    photo = Path(__file__).resolve().parents[3] / "research/three_bag_imitation/cod_snack_reference.jpg"
    physical = photo.with_name("cod_snack_workcell.jpg")
    printed = PrintedSurface(photo, physical)
    film = cv2.imread(str(physical))
    h, w = film.shape[:2]
    frame = np.zeros((360, 640, 3), "u1")
    frame[40:40+h, 220:220+w] = film
    grid = np.stack(np.meshgrid(np.linspace(300, 312, 5), np.linspace(70, 86, 5)), axis=-1)
    points = grid.reshape(-1, 2)[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 19, 20, 21, 22, 23, 24]]
    with patch("hand_watch.crop_hands", return_value=[points]), patch("grasp_images.same_hand_in_crop", return_value=True):
        assert HandWatch.hands(None, frame, printed) == ([], [])
        cv2.ellipse(frame, (306, 78), (5, 10), 15, 0, 360, (108, 148, 190), -1)
        boxes, shapes = HandWatch.hands(None, frame, printed)
        assert len(boxes) == len(shapes) == 1


def test_old_sam_hand_never_propagates_to_the_new_camera_exposure():
    from grasp_images import CameraLabels
    from active.vision import WRIST
    labels = CameraLabels.__new__(CameraLabels)
    image = np.full((180, 320, 3), 64, "u1")
    hand = np.zeros(image.shape[:2], "u1")
    hand[70:100, 150:180] = 1
    empty = np.zeros_like(hand)
    labels.latest = {WRIST: (100, image, empty, empty, hand)}
    assert not np.array_equal(labels.draw(WRIST, 100, image), image)
    np.testing.assert_array_equal(labels.draw(WRIST, 101, image), image)
    np.testing.assert_array_equal(labels.draw(WRIST, 100, image, fresh_hands=False), image)


def test_incomplete_or_expired_shelf_boxes_do_not_reach_the_landing():
    from unittest.mock import patch
    from grasp_test import HandFeed, MAP_AGE_NS

    feed = HandFeed.__new__(HandFeed)
    now = 5_000_000_000
    box = [[[.3, .02, .10], [.32, .06, .12]]]
    with patch("time.time_ns", return_value=now):
        feed.result = {"shelf_stamp_ns": now-100_000_000, "shelf_boxes_m": box}
        assert feed.current_shelf_boxes() == box
        feed.result["shelf_boxes_m"] = []
        assert feed.current_shelf_boxes() == []
        feed.result = {"shelf_stamp_ns": now-MAP_AGE_NS-1, "shelf_boxes_m": box}
        assert feed.current_shelf_boxes() == []


def test_small_hand_reconfirmation_uses_the_same_part_of_the_frame():
    from unittest.mock import patch
    from grasp_images import same_hand_in_crop

    image = np.zeros((360, 640, 3), "u1")
    box = [100, 70, 14, 18]
    with patch("hand_watch.crop_hands", return_value=[[[16., 16.], [44., 52.]]]):
        assert same_hand_in_crop(None, image, box)
    with patch("hand_watch.crop_hands", return_value=[[[0., 1.], [23., 20.]]]):
        assert not same_hand_in_crop(None, image, box)


def test_partial_pouch_boundary_keeps_identity_and_original_measurement(monkeypatch):
    import grasp_tracks
    from grasp_tracks import PouchTrack
    from route_view import wireframe
    from sim3d.temporal_pair import ORIGIN, SHAPE, VOXEL_M

    track = PouchTrack.__new__(PouchTrack)
    track.command = None
    track.scene = {}
    track.package_size = np.array([.040, .150, .200])
    pose = np.eye(4)
    pose[:3, 3] = [.32, 0., .24]
    track.set_grip(wireframe([(pose[:3, 3], track.package_size, pose[:3, :3])]), True, False, 10)
    track.measurement = track.command, 100, pose, ["chest"]
    probability = np.zeros((3, *SHAPE), np.float16)
    geometry = np.zeros((19, *SHAPE), np.uint8)
    nominal_rear = np.array([[.35, -.1, .12], [.45, .1, .36]])
    monkeypatch.setattr(grasp_tracks, "reference_bounds", lambda _: nominal_rear)

    def voxels(points):
        return tuple(np.floor((np.array(points) - ORIGIN)/VOXEL_M).astype(int).T)

    front = voxels([[.309, y, .245] for y in np.linspace(-.037, .037, 7)])
    rear = voxels([[.351, y, .245] for y in np.linspace(-.037, .037, 7)])
    geometry[0][rear] = 255
    probability[2][rear] = .95
    output = dict(probability=probability, geometry=geometry)
    assert track.voxel_boundary(pose, output, track.size, True) is None

    geometry[0][front] = 255
    probability[2][front] = .95
    outline = track.voxel_boundary(pose, output, track.size, True)
    np.testing.assert_allclose(outline, track.size)
    track.visibility = track.command, 200, outline
    display = track.current(210, None)
    assert display["state"] == "partial"
    assert display["stamp"] == 100 and display["evidence_stamp"] == 200
    np.testing.assert_allclose(display["frame"], pose)
    assert track.current(3_000_000_000, None)["state"] == "occluded"
    assert track.displayable(track.current(3_000_000_000, None), 3_000_000_000)
    track.measurement = track.command, 3_000_000_001, pose, ["wrist"]
    assert track.current(3_000_000_002, None)["state"] == "observed"


def test_scene_hand_matches_cloud_and_is_removed_on_next_empty_scene():
    from grasp_cloud import GraspMap
    from grasp_test import scene_hand_markers
    from visualization_msgs.msg import Marker

    stamp = 2_000_000_000
    box = [[.13, -.11, .25], [.395, .16, .44]]
    scene = GraspMap(stamp, (), [], (), "chest+wrist", dict(stamps=[stamp, stamp+2], boxes_m=[box]))
    markers, objects = scene_hand_markers(scene, set(), stamp + 380_000_000)
    assert len(objects) == 1
    line, text = markers.markers
    xyz = np.array([(p.x, p.y, p.z) for p in line.points])
    np.testing.assert_allclose([xyz.min(0), xyz.max(0)], box, atol=1e-9)
    assert text.text == "Hand / E 3D"
    assert line.header.stamp.sec == 2 and line.header.stamp.nanosec == 0
    ids = {(m.ns, m.id) for m in markers.markers}
    next_scene = scene._replace(stamp=stamp+350_000_000, hand=None)
    gone, objects = scene_hand_markers(next_scene, ids, stamp+700_000_000)
    assert not objects and len(gone.markers) == 2
    assert all(m.action == Marker.DELETE and m.header.stamp.nanosec == 350_000_000 for m in gone.markers)
    with np.testing.assert_raises(ValueError):
        scene_hand_markers(scene._replace(stamp=stamp+1), ids, stamp+350_000_000)
    expired, _ = scene_hand_markers(scene, ids, stamp+2_000_000_000)
    assert all(m.action == Marker.DELETE for m in expired.markers)


def test_compact_scene_preserves_surface_colors_and_places_e_cells_in_extended_grid():
    from sim3d.hand_voxels import ORIGIN as hand_origin
    from sim3d.temporal_pair import scene_packet

    geo = np.zeros((19, 3, 3, 3), dtype="u1")
    geo[0, 1, 2, 0] = 128
    geo[4:7, 1, 2, 0] = [128, 64, 16]
    classes = np.zeros((3, 3, 3), dtype="u1")
    classes[1, 2, 0] = 1
    arrays = dict(geometry=geo, classes=classes, probability=np.zeros((3, 3, 3, 3)),
                  K=None, T=None, image_uv=None, pointmap_base=None, point_confidence=None)
    packed = scene_packet(arrays, np.array([[6, 11, 12]], np.int32))
    (xyz, rgb), (fixed, _), _ = display_layers(packed)
    (raw, colors), (original, _), _ = display_layers(arrays)
    np.testing.assert_array_equal(xyz[:-1], raw)
    np.testing.assert_array_equal(rgb[:-1], colors)
    np.testing.assert_array_equal(fixed, original)
    np.testing.assert_allclose(xyz[-1], hand_origin + np.array([6.5, 11.5, 12.5])*VOXEL_M)


def test_display_confirms_clear_on_two_distinct_empty_pairs_after_the_last_hand():
    from grasp_cloud import GraspMap, interrupted_scene

    previous = GraspMap(10, (), [], (), "chest+wrist", {"boxes_m": [[[0, 0, 0], [1, 1, 1]]]})
    empty = dict(stamps=[100, 100], boxes_m=[])
    positive = dict(stamps=[120, 120], camera_pair_valid=True, hands=[[1, 2, 3, 4]], wrist_boxes=[])
    # A single miss never clears or refreshes the previous box.
    assert interrupted_scene(previous, empty, [], 0)
    assert interrupted_scene(previous, empty, [], previous.stamp)
    assert interrupted_scene(previous, empty, [], 100)
    assert not interrupted_scene(previous, empty, [], 50)
    assert interrupted_scene(previous, empty, [positive], 50)
    for row in (dict(hands=[]), dict(stamps=[99, 99]), dict(stamps=[600000000]*2), dict(camera_pair_valid=False)):
        assert not interrupted_scene(previous, empty, [{**positive, **row}], 50)
    assert not interrupted_scene(previous, previous.hand, [], 0)
    assert not interrupted_scene(None, empty, [], 0)
    assert previous.stamp == 10


def test_entry_dispatch_uses_only_a_fresh_exact_unprocessed_pair():
    from grasp_cloud import entry_pair, FRESH_NS

    old = dict(stamps=[30, 31], camera_pair_valid=True, hand_epoch=30)
    positive = dict(stamps=[60, 63], camera_pair_valid=True, hand_epoch=60)
    empty = dict(stamps=[80, 81], camera_pair_valid=True, hand_epoch=0)
    pairs = [((30, 31), "first"), ((60, 63), "second"), ((80, 81), "newest")]
    assert entry_pair(pairs, [old, positive, empty], (10, 10), 10, 90) == "second"
    assert entry_pair(pairs, [old, empty], (10, 10), 10, 90) == "first"
    for row in [dict(stamps=[60, 64]), dict(camera_pair_valid=False), dict(hand_epoch=0)]:
        assert entry_pair(pairs, [{**positive, **row}], (10, 10), 10, 90) is None
    for after, surface, now in [((10, 63), 10, 90), ((10, 10), 60, 90),
                                 ((10, 10), 10, 62), ((10, 10), 10, 60 + FRESH_NS // 2)]:
        assert entry_pair(pairs, [positive], after, surface, now) is None
