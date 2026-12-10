"""Exposure, display and simulated JTC boundaries. No controller connections."""

from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest

from hand_stream import SemanticSlot
from sim3d.hand_view import HandView, visible_hand_boxes


def test_one_semantic_exposure_and_late_result(monkeypatch):
    clock = SimpleNamespace(now=1.0)
    monkeypatch.setattr("hand_stream.time.monotonic", lambda: clock.now)
    slot = SemanticSlot()
    job = Future()
    pool = SimpleNamespace(submit=lambda *_: job)
    assert slot.submit(pool, None)
    assert not slot.submit(pool, None)
    clock.now = 3.001
    assert slot.poll() == (None, True)
    job.set_result((17, clock.now, "veto"))
    assert slot.poll() == ("veto", True)
    assert slot.stamp == 17


def test_surface_not_whole_safety_hull(tmp_path):
    source = tmp_path / "pair.npz"
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 0.12, (2, 14, 12, 3))
    p[0, 1, 1] = 2.0
    labels = np.ones(p.shape[:-1], dtype="u1")
    np.savez(source, labels=labels, pointmap_base=p)
    [(lo, hi)] = visible_hand_boxes(source)
    assert (lo >= 0).all() and (hi < 0.121).all()
    labels[:, 1:] = 0
    np.savez(source, labels=labels, pointmap_base=p)
    assert visible_hand_boxes(source) == []


def test_only_current_landmarks_when_sam_pending(tmp_path):
    view = HandView()
    rgb = np.zeros((360, 640, 3), dtype="u1")
    sample = dict(rgb=rgb, wrist_rgb=rgb, camera_stamps_ns=[1, 1])
    result = dict(
        seq=1, action="hold", live_action="hold", fast_boxes=[[], [[10, 20, 40, 60]]]
    )
    *_, boxes = view.update(sample, result, tmp_path / "sample-001-rgbd.npz")
    assert boxes == [[], [(None, [10, 20, 40, 60])]]
    result.update(seq=2, fast_boxes=[[], []])
    *_, boxes = view.update(sample, result, tmp_path / "sample-002-rgbd.npz")
    assert boxes == [[], []]


def test_native_and_simulated_window_bytes_and_hold():
    pytest.importorskip("trajectory_msgs.msg")
    from rclpy.serialization import serialize_message
    from sim3d.hand_drive import Drive
    from trajectory_profile import Profile, arm_window

    drive = Drive.__new__(Drive)
    drive.ns = 2_000_000_000
    drive.windows = 0
    messages = {}
    drive.arms = {
        s: SimpleNamespace(publish=lambda msg, k=s: messages.update({k: msg}))
        for s in ("left", "right")
    }
    q = np.arange(15) / 100
    q[:7] = 0.0  # Exact stationary-axis reference for the wire comparison.
    end = q.copy()
    end[7] += 0.15
    full = Profile(q, [end])
    right = Profile(q[7:], [end[7:]])
    drive.follow(right, 0.1, lambda: True)
    drive.dispatch(q)
    assert len(messages) == 2
    for side, msg in messages.items():
        expected = arm_window(full.window(0.1)[0], drive.ns - 100_000_000, side)
        assert serialize_message(msg) == serialize_message(expected)
        assert len(msg.points) >= 3
        assert not any(msg.points[-1].velocities)
    messages.clear()
    drive.brake()
    drive.dispatch(q)
    assert not messages
    drive.ns += 500_000_000
    drive.follow(right, 0.6, lambda: False)
    drive.dispatch(q)
    assert not messages and drive.dispatch_gap and drive.braking
    drive.ns += 500_000_000
    checks = iter([True, False])
    drive.follow(right, 1., lambda: next(checks))
    with pytest.raises(RuntimeError, match="partial"):
        drive.dispatch(q)
    assert list(messages) == ["left"] and drive.braking


def test_deadline_and_async_veto(tmp_path, monkeypatch):
    from sim3d.hand_gate import HandGate

    gate = HandGate.__new__(HandGate)
    gate.folder = tmp_path
    gate.permit_until_ns = 450_000_000
    monkeypatch.setattr("sim3d.hand_gate.time.monotonic_ns", lambda: 451_000_000)
    assert not gate.fresh()
    monkeypatch.setattr("sim3d.hand_gate.time.monotonic_ns", lambda: 449_000_000)
    assert gate.fresh()
    (tmp_path / "semantic-veto").touch()
    assert not gate.fresh()


def test_shelf_observer_raises_once_and_excludes_lowered_fingers():
    from active.vision import candidate_views

    observer = np.array([.2836, -.7569, .3997, 1.5028, -.0468, -.6946, -.3661])
    baseline = {tuple(v) for v in candidate_views(observer)}
    shelf = {tuple(v) for v in candidate_views(observer, shelf_auto=True)}
    assert len(baseline) == 7
    raised = next(candidate_views(observer, shelf_auto=True))
    assert np.isclose(raised[3] - observer[3], 0.19)
    assert np.array_equal(next(candidate_views(raised, shelf_auto=True)), raised)
    lowered = raised.copy()
    lowered[4] += 0.2
    assert tuple(lowered) not in shelf
    assert len(shelf) == 6 and not baseline.intersection(shelf)


def test_live_maps_coalesce_backlog_and_finish(tmp_path):
    from sim3d.bridge import next_display_sample

    for name in (
        "sample-001-semantic.npz",
        "sample-007-rgbd.npz",
        "sample-009-semantic.tmp.npz",
        "sample-010.npz",
        "finished",
    ):
        (tmp_path / name).touch()
    assert next_display_sample(tmp_path, 0) == 7
    assert next_display_sample(tmp_path, 7) is None


def test_same_reference_and_topics_as_active_rviz():
    import yaml
    from pathlib import Path
    from map_viewer import reference_surface
    from sim3d.hand_scene import TOPICS, background, configure

    here = Path(__file__).parent
    rviz = yaml.safe_load((here / "decision.rviz").read_text())
    native = yaml.safe_load((here.parent / "single/active.rviz").read_text())
    configure(rviz)
    layers = []
    for root in (rviz, native):
        layers.append(
            {
                d.get("Topic", {}).get("Value"): d
                for d in root["Visualization Manager"]["Displays"]
                if d.get("Enabled")
            }
        )
    for key, name in TOPICS.items():
        for attr in ("Class", "Size (m)", "Color Transformer", "Style", "Alpha"):
            default = 1.0 if attr == "Alpha" else None
            assert layers[0][name].get(attr, default) == layers[1][name].get(
                attr, default
            )
    rgb = np.arange(3 * 6 * 8, dtype="u1").reshape(6, 8, 3)
    z = np.full((6, 8), 0.4)
    K = np.diag([15.0, 15.0, 1.0])
    pose = np.eye(4)
    actual = background(dict(rgb=rgb, depth=z, K=K, pose=pose))
    expected = reference_surface((rgb[:, :, ::-1], z, K), pose)
    assert len(actual[0]) > 0
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


def test_background_occlusion_is_display_only():
    from live_view import in_front_of_reference

    v, u = np.indices((8, 8))
    world = SimpleNamespace(
        rays=np.stack((u, v, np.ones_like(u)), 2),
        origin=np.zeros(3),
        z0=np.full_like(u, 0.5, dtype=float),
    )
    xyz = np.array([[0.4, 0.4, 0.4], [0.56, 0.56, 0.56], [-1.0, 0.4, 0.4]])
    assert in_front_of_reference(xyz, world).tolist() == [True, False, False]
    assert (world.z0 == 0.5).all()


def test_reject_unregistered_oversize_hand_preserve_pouch():
    from relative_boxes import boxes

    mask = np.ones((10, 10), "u1")
    uv = np.stack(np.indices((10, 10)), -1).reshape(-1, 2)
    xyz = np.c_[uv * 0.05, np.ones(len(uv))]
    observed = boxes(xyz, uv, [mask, mask], np.array([[0, 7, 5, 5], [1, 8, 5, 5]]))
    assert [o[:2] for o in observed] == [(0, 7)]


def test_latched_stop_observes_settling_without_resuming():
    from sim3d.hand_gate import HandGate

    gate = HandGate.__new__(HandGate)
    gate.drive = SimpleNamespace(windows=2, brake=lambda: None)
    gate.trial = SimpleNamespace(tick=20)
    gate.lab = SimpleNamespace(HZ=120)
    gate.hand = SimpleNamespace(start=1)
    gate.other, gate.launch_tick = None, 1
    gate.seq, gate.stop_events = 5, []

    def tick(stop):
        gate.trial.tick += 1
        stop["settled_tick"] = 21
        if gate.trial.tick == 28:
            gate.hand.start = None

    gate.hold_tick = tick
    gate.check_latched_stop({"native_stop": "measured overlap"})
    [stop] = gate.stop_events
    assert stop["windows_after_latch"] == 0
    assert stop["final_tick"] == 28 and stop["reach_finished"]
    assert "resume_tick" not in stop
    gate.other = object()
    gate.check_latched_stop({"native_stop": "measured overlap"})
    assert stop["final_tick"] == 469 and stop["reach_finished"]


@pytest.mark.parametrize("strategy", ["DIRECT", "REPLAN"])
def test_fixed_shelf_uses_only_checked_native_goal(tmp_path, strategy):
    import json
    from active.vision import shelf_observer
    from sim3d.bridge import observer_paths

    nominal = [.2836, -.7569, .3997, 1.5028, -.0468, -.6946, -.3661]
    np.savez(tmp_path / "anchor.npz", q=np.zeros(16))
    (tmp_path / "hand-mode.txt").touch()
    goals = []

    def request(cmd):
        if cmd["op"] == "view":
            return {"path": [[0.] * 7, nominal]}
        assert cmd["q"][:7] == nominal
        goals.append(cmd["goal"])
        return {"path": [nominal, cmd["goal"]], "strategy": strategy}

    observer_paths(tmp_path, request)
    plan = json.loads((tmp_path / "left-views.json").read_text())
    assert plan["fixed_shelf"] and plan["nominal"] == nominal
    assert goals == [shelf_observer(nominal).tolist()]
    assert len(plan["paths"]) == int(strategy == "DIRECT")
    if strategy == "DIRECT":
        assert plan["paths"][0] == [[0.] * 7, nominal, goals[0]]


def test_both_arms_and_grasp_feedback_before_resuming():
    from sim3d.hand_gate import HandGate

    gate = HandGate.__new__(HandGate)
    q = np.r_[np.zeros(14), .017]
    dq = np.zeros_like(q)
    gate.trial = SimpleNamespace(
        robot=SimpleNamespace(get_joint_positions=lambda: q, get_joint_velocities=lambda: dq),
        li=np.arange(7), ri=np.arange(7, 14), grip=[14], q=np.r_[np.zeros(14), .0025],
    )
    gate.carry_width = None
    gate.check_width()
    assert gate.arms_stopped()
    for idx in (0, 7):
        dq[idx] = .046
        assert not gate.arms_stopped()
        dq[idx] = 0
    for width in (.012, .0025, np.nan):
        q[14] = width
        with pytest.raises(RuntimeError, match="displacement"):
            gate.check_width()


def test_two_jaws_can_exchange_offset_without_losing_aperture():
    from sim3d.hand_gate import HandGate

    gate = HandGate.__new__(HandGate)
    q = np.array([.0171, .0047])
    gate.trial = SimpleNamespace(robot=SimpleNamespace(get_joint_positions=lambda: q),
                                 grip=[0, 1], q=np.array([.0025, .0025]))
    gate.carry_width = None
    gate.check_width()
    q[:] = q[::-1]
    gate.check_width()
    assert gate.carry_width == pytest.approx(.0109)
    q[:] = .0026
    with pytest.raises(RuntimeError, match="displacement"):
        gate.check_width()


def test_late_receipt_invalidates_previous_clearance(tmp_path):
    from sim3d.hand_async import AsyncGate

    def detect(_):
        return {"hands": []}, {}

    with AsyncGate(None, detect, SimpleNamespace(assess=lambda *a: ("separated", None)), tmp_path) as gate:
        gate.held = False
        gate.last_clear = 456
        gate.clear.pairs = 6
        gate.clear.semantic.update((123, 456))
        gate.slot.submit = lambda *a: False
        import time
        sample = dict(receipt_gap=True, exposure_monotonic_ns=time.monotonic_ns(),
                      settled=True, tick=1, loaded=True)
        result = gate.update([], sample, [], np.zeros((2, 1, 2, 3)), [0., .1], 1)
        assert result["action"] == "hold" and gate.clear.pairs == 0
        assert not gate.clear.semantic and gate.last_clear == 0


def test_audit_counts_both_stereo_and_legacy_without_double_counting():
    from sim3d.hand_audit import localization_counts

    stereo = {"hands": [{"velocity": None}]}
    legacy = [{"velocity_m_s": [0, 0, 0]}]
    rows = [{}, {"hands": [], "stereo_landmarks": stereo},
            {"hands": legacy, "stereo_landmarks": stereo},
            {"stereo_landmarks": {"hands": [{"velocity": [1, 0, 0]}]}}]
    assert localization_counts(rows) == dict(localized_frames=3, velocity_frames=2)


def test_inspection_after_opening_drops_carried_grip_reference():
    from sim3d.hand_gate import HandGate

    gate = HandGate.__new__(HandGate)
    intervals = []
    gate.carry_width = .017
    gate.lab = SimpleNamespace(np=np, HZ=120)
    gate.strict = True
    gate.trial = SimpleNamespace(
        hold=intervals.append, robot=SimpleNamespace(get_joint_positions=lambda: np.zeros(16)),
        ri=np.arange(7, 14), grip=[14])
    gate.observe = lambda path, loaded: "proceed"
    gate.events = [{"pose": None}]
    for loaded, expected in [(True, .017), (False, None)]:
        gate.measure_pouch([], np.zeros(3), np.eye(3), loaded=loaded)
        assert gate.carry_width == expected
        assert intervals[-1] == pytest.approx(1 / 15)


def test_replacement_budget_requires_clearance_and_progress():
    from sim3d.hand_gate import checked_replacements

    gate = SimpleNamespace(strict=True, stop_events=[], pending=None)
    replacements = checked_replacements(gate)
    for length in (1., .8, .6, .4, .2, .2, .2, .2):
        gate.pending = [[0.] * 7, [length] + [0.] * 6]
        stop = dict(settled_tick=4, resume_tick=8)
        gate.stop_events.append(stop)
        result = next(replacements, None)
        assert (result is None) == (stop["stalled_rebuilds"] == 3)
    assert result is None and gate.pending is not None
    for failed in ({"settled_tick": 1}, {"settled_tick": 1, "resume_tick": 2, "latched_tick": 3}):
        gate.stop_events.append(failed)
        with pytest.raises(RuntimeError, match="cleared stop"):
            next(checked_replacements(gate))


def test_final_dispatch_gap_cannot_complete_carry():
    from sim3d.hand_gate import checked_replacements

    gate = SimpleNamespace(strict=True, ros=True, pending=None,
                           drive=SimpleNamespace(dispatch_gap=True))
    with pytest.raises(RuntimeError, match="final carry"):
        list(checked_replacements(gate))


def test_temporal_print_region_expires_and_never_overrides_a_hand():
    from sim3d.shared_semantics import print_search, pouch_features

    q = np.zeros(16)
    masks = np.zeros((2, 40, 40), bool)
    hand = masks.copy()
    view = dict(K=np.array([[100., 0, 20], [0, 100, 20], [0, 0, 1]]),
                base_from_optical=np.eye(4))
    prior = np.eye(4)
    prior[2, 3] = .5
    frame = dict(pointmap_base=np.tile(prior[:3, 3], (2, 3, 4, 1)),
                 point_confidence=np.full((2, 3, 4), 2.),
                 image_uv=np.full((2, 3, 4, 2), 20.))
    last = masks.copy()
    last[:, 20, 20] = True
    cloud = pouch_features(frame, last, hand)
    def region(t=100, actual=q):
        return print_search((10, q, cloud), t, actual, prior, [view, view], masks, hand)
    assert region()[:, 20, 20].all() and not masks.any()
    # The live SAM worker returns a pair, while NPZ replay returns an array.
    live = print_search((10, q, cloud), 100, q, prior, [view, view], tuple(masks), hand)
    np.testing.assert_array_equal(live, region())
    assert region(9) is None and region(1_000_000_011) is None
    assert region(actual=q + .006) is None
    hand[:, 20, 20] = True
    assert region() is None
    assert not len(pouch_features(frame, last, hand))


def test_print_search_audit_only_counts_successful_second_passes():
    from sim3d.hand_bridge import pouch_pose

    mask = np.zeros((2, 6, 6), dtype=bool)
    mask[:, 1, 1] = True
    sample = dict(rgb=mask[0], wrist_rgb=mask[1], pouch_prior=np.eye(4),
                  pouch_outline=np.zeros((4, 3)))
    views = [dict(K=np.eye(3), base_from_optical=np.eye(4))] * 2
    fit = (np.zeros(3), np.eye(3), 20, .5)

    def audit(results):
        estimates = iter(results)
        observer = SimpleNamespace(camera_estimate=lambda *a, **k: next(estimates))
        return pouch_pose(observer, sample, views, mask, np.zeros_like(mask),
                          search=np.ones_like(mask))

    assert audit([fit, fit])["search_views"] == []
    assert audit([fit, None, fit])["search_views"] == [1]
    assert audit([None, None, None, None]) is None
