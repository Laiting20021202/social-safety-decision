"""Offline exposure and collision coverage checks for Isaac hand-route."""

from types import SimpleNamespace

import numpy as np

from sim3d.hand_motion import RobotSweep
from sim3d.hand_view import HandView


def test_keep_recent_identity_without_painting_missing_observations(tmp_path):
    source = tmp_path / "rgbd.npz"
    view = HandView()
    rgb = np.zeros((80, 160, 3), dtype="u1")
    mask = np.zeros((2, 80, 160), dtype=bool)
    mask[0, 20:41, 40:72] = True
    result = dict(action="hold", live_action="hold", seq=1)

    def observe(stamp, hand):
        sample = dict(rgb=rgb, wrist_rgb=rgb, camera_stamps_ns=[stamp, stamp])
        np.savez(source, hand=hand, pouch=np.zeros_like(mask))
        frames, points, colors, boxes = view.update(sample, result, source)
        assert points.shape == colors.shape == (0, 3)
        assert not boxes[1] and not frames[1][36:].any()
        if not hand.any():
            assert not frames[0][36:].any()
        return boxes[0]

    first = observe(100_000_000, mask)
    assert first == [(1, [40, 20, 72, 41])]
    assert not observe(200_000_000, np.zeros_like(mask))
    assert observe(300_000_000, mask) == first
    assert observe(800_000_000, mask)[0][0] == 2


def test_stationary_observer_finger_is_in_sweep():
    finger = "openarm_left_right_finger"
    frames = {"openarm_body_link0": np.eye(4), finger: np.eye(4)}
    vertices = np.array([[0.2, 0.1, 0.3], [0.3, 0.2, 0.4]])
    robot = SimpleNamespace(
        model=SimpleNamespace(frames=lambda q: frames), links=[(finger, vertices)]
    )
    sweep = RobotSweep(robot, None).envelope(
        np.zeros(16), np.zeros((2, 8)), loaded=False
    )
    assert sweep.shape == (2, 1, 2, 3)
    np.testing.assert_allclose(sweep[0, 0], vertices + np.array([[-0.008], [0.008]]))


def test_stereo_stability_excludes_unresolved_or_moving_hands():
    from sim3d.hand_landmarks import StableHand

    stable = StableHand()
    hand = dict(box=[[0, 0, 0], [0.08, 0.08, 0.1]], velocity=[0, 0, 0])
    pair = dict(source="stereo_landmarks", unresolved=[False, False], hands=[hand])

    def check(ms):
        pair["stamps"] = [ms * 1_000_000] * 2
        return stable.update(pair, conflict=True, paused=True)

    assert not check(100)
    assert not check(350)
    assert check(550)
    pair["unresolved"][0] = True
    assert not check(650)
    pair["unresolved"][0] = False
    hand["velocity"][0] = 0.06
    assert not check(750)
    assert not check(1000)
    assert not check(1300)


def test_edge_box_does_not_erase_unresolved_silhouettes(monkeypatch):
    from sim3d import hand_motion

    policy = hand_motion.HandPolicy()
    blank = np.zeros((10, 10), dtype=bool)
    edge = blank.copy()
    edge[:4, :3] = True
    box = dict(box=np.array([[0.2, 0, 0.3], [0.3, 0.1, 0.4]]), witnesses=6)

    def observe(features, semantic, views=None):
        if views is None:
            return [], [edge, blank], [edge, blank], [{}, {}]
        return [box], [blank, blank], [edge, blank], views

    monkeypatch.setattr(hand_motion, "observe", observe)
    unknown, _, _ = policy.update_tracks({}, [], 1, source=([edge, edge], [{}, {}]))
    assert len(policy.hands) == 1
    assert [bool(m.any()) for m in unknown] == [True, False, True, False]


def test_native_projection_is_independent_and_latches_measured_conflict(monkeypatch):
    from sim3d import native_projection as native

    class Sweep:
        def __init__(self, project, chest, path, loaded):
            self.joints = path[:, :14]

        def hand_intersection(self, boxes, pose, **kwargs):
            return None

        def wrist_intersection(self, regions, pose, sample, shapes):
            np.testing.assert_allclose(shapes[0][:21], points[0] / 2)
            return ("measured", "carried_pouch", regions[0])

    monkeypatch.setattr(native, "RouteSweep", Sweep)
    guard = native.NativeProjection(
        SimpleNamespace(links=[], model=None), None, np.eye(4)
    )
    sample = dict(
        path=np.zeros((2, 8)),
        loaded=True,
        observer_target=np.zeros(7),
        observer_velocity=np.zeros(7),
    )
    view = dict(K=np.eye(3), base_from_optical=np.eye(4), stamp_ns=100_000_000)
    points = [np.linspace([20, 20], [85, 115], 21)]

    def assess(groups):
        view["stamp_ns"] += 100_000_000
        return guard.assess(sample, [view, view], np.zeros(16), groups)[0]

    assert assess({0: points}) == "separated"
    assert assess({}) == "no_landmarks"
    assert assess({1: points}) == "latched"
    assert assess({}) == "latched"


def test_confirmed_hold_latches_drift_even_with_empty_views():
    from sim3d.native_projection import NativeProjection

    guard = NativeProjection(SimpleNamespace(links=[], model=None), None, np.eye(4))
    views = [dict(stamp_ns=100_000_000), dict(stamp_ns=100_000_000)]
    sample = dict(confirmed_hold=True, settled=True)
    assert guard.assess(sample, views, np.zeros(16), {})[0] == "no_landmarks"
    sample["settled"] = False
    for view in views:
        view["stamp_ns"] += 100_000_000
    assert guard.assess(sample, views, np.zeros(16), {})[0] == "latched"


def test_rgb_box_requires_current_match_and_expires(tmp_path):
    view = HandView()
    image = np.zeros((80, 160, 3), dtype="u1")
    image[20:41, 40:72] = np.random.default_rng(13).integers(0, 255, (21, 32, 3))
    mask = np.zeros((2, 80, 160), dtype=bool)
    mask[1, 20:41, 40:72] = True
    source = tmp_path / "frame.npz"
    np.savez(source, hand=mask, pouch=np.zeros_like(mask))
    sample = dict(rgb=image, wrist_rgb=image, camera_stamps_ns=[1, 1])
    result = dict(action="hold", live_action="hold", seq=1)
    view.update(sample, result, source)
    source.unlink()
    sample.update(wrist_rgb=np.roll(image, 5, axis=1), camera_stamps_ns=[100000001] * 2)
    assert not view.update(sample, result, source)[3][1]
    fast = [50, 26, 65, 34]
    result["fast_boxes"] = [[], [fast]]
    assert view.update(sample, result, source)[3][1] == [(1, [45, 20, 77, 41])]
    sample["wrist_rgb"] = np.zeros_like(image)
    assert view.update(sample, result, source)[3][1] == [(None, fast)]
    sample.update(wrist_rgb=image, camera_stamps_ns=[250000002] * 2)
    assert view.update(sample, result, source)[3][1] == [(None, fast)]
