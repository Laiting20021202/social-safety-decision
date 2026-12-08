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
    with pytest.raises(RuntimeError, match="expired"):
        drive.dispatch(q)
    assert not messages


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
