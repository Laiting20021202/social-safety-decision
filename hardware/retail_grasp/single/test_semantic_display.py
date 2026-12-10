import time

import cv2
import numpy as np
from semantic_display import (
    Display,
    VisualTracks,
    annotate,
    aligned_labels,
    save,
)


def test_phase_alignment_tracks_each_component_and_rejects_unmatched_images():
    image = np.random.default_rng(20).integers(0, 256, (120, 160), dtype='u1')
    jpeg = cv2.imencode('.jpg', image)[1]
    masks = np.zeros((2,120,160), 'u1')
    masks[0,25:85,30:90] = 1
    annotation = dict(jpeg=jpeg, masks=masks, ids=np.array([[0,7,59.5,54.5], [0,99,140,110]]), stamps=[1_000_000_000])
    translated = cv2.warpAffine(image, np.float32([[1,0,5],[0,1,3]]), (160,120))
    matched = aligned_labels(annotation, cv2.imencode('.jpg', translated)[1].tobytes(), 1_067_000_000)
    assert len(matched['ids']) == 1
    np.testing.assert_allclose(matched['ids'][0], [0,7,64.5,57.5], atol=1)
    assert matched['masks'][0].sum() >= 3000
    assert aligned_labels(annotation, jpeg.tobytes(), 1_200_000_000) is None
    blank = cv2.imencode('.jpg', np.zeros_like(image))[1].tobytes()
    assert not aligned_labels(annotation, blank, 1_067_000_000)['ids'].size


def test_registered_preview_boxes_never_become_control_collision_boxes(tmp_path):
    import base64
    import zlib
    from types import SimpleNamespace
    from unittest.mock import Mock
    from relative_boxes import preview_objects

    stamp, now = 1_000_000_000, time.monotonic()
    image = np.random.default_rng(4).integers(0, 256, (80,100), dtype='u1')
    jpeg = cv2.imencode('.jpg', image)[1]
    masks = np.zeros((2,80,100),'u1')
    masks[0,20:60,20:60] = 1
    annotation = dict(jpeg=jpeg, masks=masks, ids=np.array([[0,7,39.5,39.5]]), stamps=[stamp], arrival=now)
    v,u = np.mgrid[20:60:2,20:60:2]
    uv = np.c_[u.ravel(),v.ravel()]
    xyz = np.c_[uv*.001,np.full(len(uv),.4)]
    encoded = base64.b64encode(zlib.compress(uv.astype('<i2').tobytes())).decode()
    state = dict(display_geometry=(xyz,encoded), display_registered=False, display_preview=True,
                 display_jpeg=jpeg.tobytes(), display_item={'stamp_ns':stamp}, display_feedback=[0.]*16)
    viewer = Display(tmp_path)
    viewer.history.append(annotation)
    world = SimpleNamespace(origin=np.zeros(3), update=Mock(return_value=dict(scale=2.,boxes_mm=[[1,2,3]])))
    latest = now,stamp,state,200.
    joined = viewer.associate(latest,world)
    assert len(joined[2]['objects']) == 1
    np.testing.assert_allclose(joined[2]['objects'][0][2], [0.078,0.078,.8], atol=.002)
    assert 'metric' not in state and 'metric' not in joined[2]
    assert len(preview_objects(joined,annotation,now+.1)) == 1
    viewer.associate(latest,world)
    world.update.assert_called_once()
    state['display_preview'] = False
    assert viewer.associate(latest,world) is None  # Failed control registration has no estimated 3D box.
    state['display_preview'] = True
    viewer.registration_key = None
    world.update.side_effect = ValueError('no scale')
    assert viewer.associate(latest,world) is None
    world.update.reset_mock()
    state['display_geometry'] = xyz, 'broken display metadata'
    assert viewer.associate(latest,world) is None
    world.update.assert_not_called()


def test_annotation_history_keeps_latest_freshness_and_has_a_fixed_bound(tmp_path):
    import os

    frame = np.zeros((2,20,30,3),'u1')
    viewer = Display(tmp_path)
    for stamp in range(30):
        with (tmp_path/'tracked.npz').open('wb') as stream:
            np.savez(stream,frames=frame,jpeg=np.array([1],dtype='u1'),masks=np.zeros((2,20,30),'u1'),
                     ids=np.empty((0,4)),stamps=[stamp],arrival=time.monotonic())
        os.utime(tmp_path/'tracked.npz', ns=((stamp+1)*1_000_000,)*2)
        assert viewer.latest()[0] is not None
    assert len(viewer.history) == 24
    with (tmp_path/'tracked.npz').open('wb') as stream:
        np.savez(stream,frames=frame,arrival=time.monotonic()-1)
    assert viewer.latest() == (None,None)


def test_box_registration_cannot_block_the_gui_or_its_label_reader(tmp_path, monkeypatch):
    import threading
    import pytest

    entered, release = threading.Event(), threading.Event()
    viewer = Display(tmp_path)
    result = (time.monotonic(), 42, dict(objects=[]), 200.)
    def slow(*_):
        entered.set()
        assert release.wait(2)
        return result
    monkeypatch.setattr(viewer, 'associate', slow)
    try:
        assert viewer.render(result) is None
        assert entered.wait(1)
        assert viewer.render(result) is None
        assert viewer.latest() == (None,None)
        release.set()
        viewer.pending.result(timeout=1)
        assert viewer.render(result) == result
        def fail(*_):
            raise RuntimeError('optional overlay failure')
        monkeypatch.setattr(viewer, 'associate', fail)
        next_result = result[0],43,result[2],result[3]
        viewer.render(next_result)
        with pytest.raises(RuntimeError):
            viewer.pending.result(timeout=1)
        assert viewer.render(next_result) is None
        monkeypatch.setattr(viewer, 'associate', lambda *_: result)
        viewer.render((result[0],44,result[2],result[3]))
        viewer.pending.result(timeout=1)
        assert viewer.render((result[0],44,result[2],result[3])) == result
    finally:
        release.set()
        viewer.close()


def view():
    return {
        "arrival": time.monotonic(),
        "stamp_ns": 100,
        "K": np.diag([100.0, 100.0, 1.0]),
        "jpeg": cv2.imencode(".jpg", np.zeros((50, 100, 3), "u1"))[1].tobytes(),
    }


def test_only_two_classes_and_expiration(tmp_path):
    v = view()
    hand = np.zeros((50, 100), bool)
    bag = hand.copy()
    bag[10:20, 10:20] = True
    hand[30:40, 50:60] = True
    save(tmp_path, [v, v], [hand, hand], [bag, bag])
    data, _ = Display(tmp_path).latest()
    for frame in data["frames"]:
        assert tuple(frame[10, 10]) == (255, 0, 0)
        assert tuple(frame[30, 50]) == (0, 0, 255)
        assert not frame[25, 40].any()
    assert not annotate(v, None, None)[0].any()
    v["arrival"] -= 5
    save(tmp_path, [v, v], [hand, hand], [bag, bag])
    assert Display(tmp_path).latest() == (None, None)


def test_mediapipe_hand_only_on_detecting_camera(tmp_path):
    v = view()
    save(tmp_path, [v, v], fast={1: [[(10, 10), (10, 25), (25, 25)]]})
    data, _ = Display(tmp_path).latest()
    assert tuple(data["frames"][1, 10, 10]) == (0, 0, 255)
    assert not data["frames"][0].any()


def test_tracks_expire_on_miss_and_separate_the_two_labels():
    from hand_tracks import Tracks

    hands, pouches = Tracks(), Tracks()
    box = [[60, 120, 130, 180]]
    h = hands.update(100, box)[0]
    p = pouches.update(100, box)[0]
    assert hands.update(100_000_100, []) == []
    assert pouches.update(100_000_100, box)[0]["id"] == p["id"]
    assert hands.update(200_000_100, box)[0]["id"] != h["id"]


def test_rgb_temporal_reacquisition_requires_current_texture():
    from types import SimpleNamespace

    texture = np.random.default_rng(11).integers(0, 255, (120, 120), dtype="u1")

    def frame(stamp, x=None):
        img = np.zeros((360, 640), "u1")
        if x is not None:
            img[60:180, x : x + 120] = texture
        return {"stamp_ns": stamp, "jpeg": cv2.imencode(".jpg", img)[1].tobytes()}

    v = frame(1, 80)
    blank = frame(1)
    mask = np.zeros((360, 640), "u1")
    mask[60:180, 80:200] = 1
    sam = ([v, blank], {"pouch": [mask, mask * 0]})
    tracker = VisualTracks()
    matcher = SimpleNamespace(matches=[None, None], pending=[None, None])
    tracker.matcher = matcher

    def result(image, seed=None):
        p, h = tracker.update([image, blank], {}, seed)
        assert not p[1].any() and not np.any(h)
        return p[0]

    assert not result(v).any()
    assert np.array_equal(result(v, sam), mask)
    assert np.array_equal(result(frame(2, 91)), np.roll(mask, 11, 1))
    assert not result(frame(3, 200)).any()
    pairs = [[i, i + 6] for i in range(768) if i % 32 < 26]
    matcher.matches[0] = (1, 3, pairs)
    assert np.array_equal(result(frame(4, 200)), np.roll(mask, 120, 1))
    assert not result(frame(5)).any()
    matcher.matches[0] = (2, 4, pairs)
    assert not result(frame(6, 200)).any()
    assert not result(frame(6_000_000_000, 80)).any()


def test_rgb_worker_does_not_mount_scan_or_survey(monkeypatch):
    from pathlib import Path

    import station

    monkeypatch.setattr(station, "assets", lambda: [Path("/fake")] * 3)
    command = " ".join(station.gpu_command(None))
    assert "/scan.npz" not in command and "/survey.json" not in command


def test_same_texture_new_segmentation_does_not_resize_box():
    rng = np.random.default_rng(42)
    image = rng.integers(0, 255, (100, 120), dtype="u1")
    v = {"stamp_ns": 10, "jpeg": cv2.imencode(".jpg", image)[1].tobytes()}
    tracker = VisualTracks()
    mask = np.zeros_like(image)
    mask[20:80, 20:100] = 1
    for stamp, border in [(10, 0), (20, 5), (30, 0)]:
        frame = {**v, "stamp_ns": stamp}
        fresh = mask.copy()
        fresh[: 20 + border] = 0
        tracked = tracker.update(
            [frame, frame], {}, ([frame, frame], {"pouch": [fresh, fresh]})
        )[0]
        assert np.array_equal(tracked[0], mask)


def test_two_views_one_print_only_one_spatial_object(tmp_path):
    from relative_boxes import visible_objects
    from semantic_display import same_print

    rng = np.random.default_rng(21)
    im = rng.integers(0, 255, (180, 220), dtype="u1")
    mask = np.zeros_like(im)
    mask[20:150, 40:160] = 1
    shift = lambda a: np.roll(a, 17, axis=1)

    def frame(pixels):
        return {**view(), "jpeg": cv2.imencode(".jpg", pixels)[1].tobytes()}

    views = [frame(im), frame(shift(im))]
    masks = [mask, shift(mask)]
    ids = [[[{"id": 3, "center": [100, 85]}], []], [[{"id": 8, "center": [117, 85]}], []]]
    save(tmp_path, views, pouch=masks, tracks=ids, live=True, preview=True)
    data, _ = Display(tmp_path).latest()
    assert data["shared_pouch"] and data["preview"]
    assert data["rectangles"][:, 2].tolist() == [3, 3]
    assert not same_print([views[0], frame(rng.integers(0, 255, im.shape, dtype="u1"))], masks)
    assert not visible_objects(None, data)
    cloud = {"centers": data["ids"], "objects": [(0, 3), (0, 8)]}
    assert visible_objects(cloud, data) == [(0, 3)]
    assert not visible_objects(cloud, {"ids": [[0, 3, 200, 85]]})
