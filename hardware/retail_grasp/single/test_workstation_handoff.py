"""Workstation handoff, independent camera clocks and bounded RGB placement."""

from unittest.mock import Mock, patch

import cv2
import numpy as np

from active.hand_pause import Clearance
from active.hand_stop import FRESH_NS, Guard, GuardedPublisher, LiftHold, SERIALS
from active.pouch import HALF_THICKNESS, corrected_grasp, fit_print


def test_wrist_can_stop_and_resume_at_feed_without_chest_updates():
    now = 7_000_000_000
    guard = Guard("workstation", read_pair=lambda: row)
    guard.grasp_test = guard.stop_only = guard.auto_resume = guard.feeding = True
    guard.route, guard.pose = Mock(), (0.,) * 15
    guard.hand_status = Mock()
    guard.route.observed_wrist_intersection.side_effect = lambda boxes, *args: "jaw" if boxes[0][0] > 100 else None
    row = dict(run="workstation", serials=SERIALS, veto=False, independent=True,
               stamps=[0, now-4_000_000], hands=[], hand_shapes=[], wrist_shapes=[None],
               wrist_boxes=[[8, 60, 28, 38]], wrist_view=None)
    output = Mock()
    publisher = GuardedPublisher(guard, output)
    with patch("time.time_ns", side_effect=lambda: now):
        publisher.publish("side feed")
        assert guard.visible_clear(guard.route)
        row["wrist_boxes"] = [[130, 60, 28, 38]]
        with np.testing.assert_raises(LiftHold):
            publisher.publish("on path")
        assert guard.hand_stopped
        clear = Clearance(0, 0)
        assert not clear.hand_clear_at_rest(guard, True, now, True)
        now += 70_000_000
        row.update(stamps=[0, now-2_000_000], wrist_boxes=[], wrist_shapes=[])
        guard.check()
        assert clear.hand_clear_at_rest(guard, True, now, False)
        guard.paused = False
        publisher.publish("resume")
        assert [c.args[0] for c in output.publish.call_args_list] == ["side feed", "resume"]
        assert [c.args[0] for c in guard.hand_status.call_args_list] == [True, False]
        now += FRESH_NS+1
        guard.check()
        assert guard.paused and guard.stale


def test_fresh_chest_hand_supplements_wrist_without_extending_its_clock():
    now = 8_000_000_000
    row = dict(run="workstation", serials=SERIALS, veto=False, independent=True,
               stamps=[now-5, now-1], hands=[[50, 50, 12, 20]], hand_shapes=[None],
               wrist_shapes=[], wrist_boxes=[], wrist_view=None)
    g = Guard("workstation", read_pair=lambda: row)
    g.grasp_test = g.feeding = g.stop_only = g.auto_resume = True
    g.route, g.pose, g.hand_status = Mock(), (0.,)*15, Mock()
    g.route.hand_intersection.return_value = ("planned", "right_finger", row["hands"][0])
    with patch("time.time_ns", return_value=now):
        g.check()
        assert g.conflict and g.hand_stopped
        assert g.route.hand_intersection.call_args.kwargs["working_hand"]
    now += FRESH_NS+2
    row["stamps"] = [now, row["stamps"][1]]
    row["hands"] = []
    with patch("time.time_ns", return_value=now):
        g.check()
        assert g.stale and g.paused


def test_known_size_rgb_recovers_high_grasp_and_push_offset():
    camera = np.eye(4)
    camera[:3, :3] = [[0, -1, 0], [0, 0, -1], [1, 0, 0]]
    camera[:3, 3] = [.005, .01, .35]
    k = np.array([[454., 0., 320.], [0., 454., 180.], [0., 0., 1.]])
    yz = np.random.default_rng(341).uniform([-.065, -.088], [.065, .088], (92, 2))
    actual = [.001, -.006, .008, .004]
    bag = camera @ corrected_grasp(np.eye(4), actual)
    object_points = np.c_[np.full(len(yz), -HALF_THICKNESS), yz]
    pixels = cv2.projectPoints(object_points, cv2.Rodrigues(bag[:3, :3])[0], bag[:3, 3], k, None)[0][:, 0]
    result = fit_print(yz, pixels, camera, k, depth=True)
    np.testing.assert_allclose(result["adjustment"], actual, atol=1e-5)
    with np.testing.assert_raises(ValueError):
        corrected_grasp(np.eye(4), [0., 0., 0., .04])


def test_wrist_overlap_with_carried_bag_waits_in_current_run():
    stamp = 9_000_000_000
    row = dict(run="workstation", serials=SERIALS, veto=False, independent=True,
               stamps=[stamp, stamp], hands=[], hand_shapes=[], wrist_boxes=[[12, 40, 9, 12]],
               wrist_shapes=[None], wrist_view=None)
    g = Guard("workstation", read_pair=lambda: row)
    g.grasp_test = g.stop_only = g.auto_resume = g.observer_still = g.polling_transit = True
    g.route, g.pose, g.hand_status = Mock(), (0.,)*15, Mock()
    g.route.observed_wrist_intersection.return_value = ("measured", "carried_pouch", (12, 40, 9, 12))
    with patch("time.time_ns", return_value=stamp):
        g.check()
        assert g.paused and g.hand_stopped and g.failed is None
        row.update(wrist_boxes=[], wrist_shapes=[])
        g.check()
        assert not g.conflict and g.failed is None


def test_intervention_before_first_open_requires_fresh_support_and_retains_grip():
    from types import SimpleNamespace as NS
    from active.session import Active
    from motion import Player

    pose = tuple([0.]*14+[.009])
    grip = NS(hold=.009, lost=None)
    p = NS(scene_resumes=0, release_epoch=None, grip=grip, check_seat=Mock())
    t = Active(NS(mock=False, tip_error=Mock(return_value=(0., 0.))), pose, [])
    t.player, t.auto_shelf, t.grasp_test, t.loaded = p, {}, True, True
    t.anchor, t.vision, t.stage = pose, NS(released=None, carrying=True), Mock()
    attempts = []
    def move(phase, side, *args, **kwargs):
        assert p.grip is grip and t.loaded
        attempts.append(p.release_epoch)
        if len(attempts) == 1:
            p.scene_resumes += 1
        Player.check_release_epoch(p)
        p.grip, t.loaded, p.release_epoch = None, False, None
        return (*pose[:-1], .028)

    t.move = move
    with patch("active.shelf_stop.confirm_release", return_value=pose) as confirm:
        t.release({"placed": [[0., 0., 0.], [.1, .1, .1]]})
    assert confirm.call_count == 2 and attempts == [0, 1]
    assert p.grip is None and not t.vision.carrying
