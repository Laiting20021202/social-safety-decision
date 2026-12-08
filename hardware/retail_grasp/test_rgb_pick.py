"""Offline checks of raised survey, stereo evidence and hand interruption."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from active.hand_pause import Clearance, wait_clear
from active.hand_stop import Guard, GuardedPublisher, HandStop
from active.lift import ObserverPathRejected
from active.observer_trial import survey
from active.raised_check import stereo_support
from active.worker import route


class PickChecks(unittest.TestCase):
    def test_survey_checks_each_connection_and_returns_once(self):
        task = Mock()
        task.aim.return_value = True
        survey(task, np.zeros(7), Mock())
        self.assertEqual(task.aim.call_count, 9)
        self.assertEqual(task.player.wait.call_count, 9)
        self.assertTrue(all(call.args[1][5] == 0. for call in task.aim.call_args_list))
        self.assertEqual(sorted(c.args[0] for c in task.aim.call_args_list), list(range(9)))
        np.testing.assert_array_equal(task.aim.call_args.args[1], np.zeros(7))
        task.aim.reset_mock()
        task.aim.side_effect = [False] + [True] * 7 + [False]
        report = Mock()
        survey(task, np.zeros(7), report)
        report.assert_any_call("survey_center_unavailable", index=0)
        self.assertEqual(task.player.wait.call_count, 17)

    def test_survey_never_accepts_pickup_or_right_arm(self):
        task = NS(req={"attended_observer": "fixture", "survey_rgb": True})
        for op in ("pickup", "transfer", "connect"):
            with self.assertRaisesRegex(ValueError, "observer"):
                route(task, {"op": op, "side": "right"})

    def test_triangulation_checks_geometry(self):
        xyz = np.array(
            [
                [x, y, z, 1]
                for x in np.linspace(-0.10, 0.10, 8)
                for y in np.linspace(-0.08, 0.08, 6)
                for z in (0.4, 0.5)
            ]
        )
        k = np.array([[450, 0, 320], [0, 450, 180], [0, 0, 1]])
        p = [k @ np.c_[np.eye(3), [d, 0, 0]] for d in (0, -0.09)]
        a, b = [(xyz @ m.T)[:, :2] / xyz[:, 2:3] for m in p]
        self.assertEqual(stereo_support(a, b, p), len(xyz))
        with self.assertRaises(ValueError):
            stereo_support(a, b + [0, 20], p)
        with self.assertRaises(ValueError):
            stereo_support(b, a, p)

    def test_clearance_rejects_repeated_and_stale_masks(self):
        c = Clearance()
        for i in range(1, 30):
            self.assertFalse(
                c.update(i * 100000000, (i * 100000000,) * 2, 200000000, False)
            )
        self.assertFalse(c.update(3000000000, (2900000000,) * 2, 2700000000, False))
        self.assertTrue(c.update(3100000000, (3100000000,) * 2, 2800000000, False))
        self.assertFalse(c.update(3200000000, (3200000000,) * 2, 2900000000, True))
        self.assertFalse(c.update(3300000000, (3300000000,) * 2, 3100000000, False))

    def test_only_future_overlap_can_pause_and_no_publication(self):
        guard = Guard("/tmp/openarm-hand-rgb-12345678")
        guard.polling_transit = True
        guard.pose = (0,) * 15
        guard.route = Mock()
        guard.route.hand_intersection.return_value = ("planned", "right", (1, 2, 3, 4))
        guard.assess([[1, 2, 3, 4]])
        self.assertTrue(guard.paused)
        raw = Mock()
        with patch.object(guard, "check"), self.assertRaises(HandStop):
            GuardedPublisher(guard, raw).publish(None)
        raw.publish.assert_not_called()
        guard.route.hand_intersection.return_value = ("measured", "right", (1, 2, 3, 4))
        with self.assertRaises(HandStop):
            guard.assess([[1, 2, 3, 4]])

    def test_clear_requires_rebuild_from_stopped_feedback(self):
        task = Mock(phase="carry_to_shelf")
        task.vision.blocked.return_value = False
        guard = Mock(polling_transit=True, route=task.sweep, present=False, paused=True)
        player = Mock(grip=None, scene_resumes=0, command=(0.0,) * 15)
        actual = (0.1,) * 14 + (0.002,)
        player.feedback.return_value = (actual, (0.0,) * 15)

        def clock():
            t = clock.t = clock.t + 200000000
            guard.last = [t, t]
            guard.sam_stamp = t - 100000000
            return t

        clock.t = 0
        with patch("active.hand_pause.time.time_ns", side_effect=clock):
            wait_clear(task, player, guard, Mock())
        self.assertEqual(player.scene_resumes, 1)
        self.assertIsNone(guard.route)
        self.assertIsNone(task.sweep)
        self.assertFalse(guard.paused)
        self.assertEqual(player.command, (*actual[:-1], 0.0))
        player.send_window.assert_not_called()

    def test_observer_hold_requires_both_views_clear_before_rebuild(self):
        task = Mock(phase="right_approach", hold_observer=True)
        task.vision.blocked.return_value = False
        guard = Guard("/tmp/openarm-hand-rgb-12345678")
        guard.route = task.sweep
        guard.route.held_observer = True
        guard.observer_still = True
        guard.route.hand_intersection.return_value = ("observer", "wrist_camera", (1, 2, 3, 4))
        guard.pose, guard.polling_transit = (0.,) * 15, True
        guard.assess([[1, 2, 3, 4]])
        player = Mock(grip=None, scene_resumes=0, command=guard.pose)
        player.feedback.return_value = (guard.pose, guard.pose)
        def update():
            update.t += 200000000
            guard.last = [update.t] * 2
            guard.sam_stamp = update.t - 10000000
            guard.assess([[1, 2, 3, 4]] if update.t <= 2000000000 else [])
        update.t = 0
        task.node.pump.side_effect = lambda _: update()
        with patch.object(guard, "check", side_effect=update), patch(
                "active.hand_pause.time.time_ns", side_effect=lambda: update.t):
            wait_clear(task, player, guard, Mock())
        self.assertGreaterEqual(update.t, 3200000000)
        self.assertIsNone(guard.observer_pause)
        self.assertIsNone(task.sweep)
        self.assertEqual(player.scene_resumes, 1)
        player.send_window.assert_not_called()
        task.plan_hand_detour.assert_not_called()

    def test_physical_survey_discards_only_rejected_observer_profile(self):
        from active.session import Active

        task = Mock(observer_trial=True, loaded=False, anchor=(0.,) * 15)
        task.player.trim = [0.] * 15
        goal = np.ones(7) * 0.01
        task.request.return_value = {"path": [[0.] * 7, goal.tolist()], "strategy": "REPLAN"}
        task.move.side_effect = ObserverPathRejected("left_aim collision: observed_0/wrist_camera")
        self.assertFalse(Active.aim(task, 1, goal))
        task.rest_after_rejected_view.assert_called_once()
        task.request.assert_called_once_with("connect", side="left", goal=goal.tolist(),
                                            replan=True, trim=[0.] * 14)

    def test_observer_in_collision_does_not_skip_to_next_view(self):
        from active.session import Active

        task = Mock(observer_trial=True, loaded=False, anchor=(0.,) * 15)
        task.player.trim = [0.] * 15
        task.request.side_effect = ValueError("observer start collision: measured")
        with self.assertRaisesRegex(ValueError, "observer start collision"):
            Active.aim(task, 1, np.ones(7) * 0.01)
        task.move.assert_not_called()

    def test_stationary_hand_ahead_can_replace_carry_before_clearance(self):
        sweep = Mock()
        replacement = Mock()
        task = Mock(phase="carry_to_shelf", sweep=sweep, hand_goal=(0.1,) * 15)
        task.vision.blocked.return_value = False
        task.hold_observer = True
        targets = [(0.2,) * 15, task.hand_goal]
        task.plan_hand_detour.return_value = (targets, replacement)
        guard = Mock(polling_transit=True, route=sweep, present=True,
                     conflict=True, paused=True)
        guard.detour_ready.return_value = True
        guard.blocks_candidate.return_value = False
        player = Mock(grip=None, scene_resumes=0, command=(0.0,) * 15)
        player.feedback.return_value = ((0.,) * 15, (0.,) * 15)
        now = iter(range(20))
        with patch("active.hand_pause.time.monotonic", side_effect=lambda: next(now)):
            wait_clear(task, player, guard, Mock())
        task.plan_hand_detour.assert_called_once()
        self.assertIs(guard.route, replacement)
        self.assertEqual(task.hand_detour, targets)
        self.assertIsNone(task.sweep)
        self.assertEqual(player.scene_resumes, 1)
        player.send_window.assert_not_called()

    def test_blocked_candidate_keeps_held_until_fresh_clearance(self):
        sweep = Mock()
        replacement = Mock()
        task = Mock(phase="carry_to_shelf", sweep=sweep, hand_goal=(0.1,) * 15)
        task.vision.blocked.return_value = False
        task.plan_hand_detour.return_value = ([], replacement)
        guard = Mock(polling_transit=True, route=sweep, present=True,
                     conflict=True, paused=True, last=(0, 0), sam_stamp=0)
        guard.detour_ready.return_value = True
        guard.blocks_candidate.return_value = True
        player = Mock(grip=None, scene_resumes=0, command=(0.0,) * 15)
        player.feedback.return_value = ((0.,) * 15, (0.,) * 15)
        with patch("active.hand_pause.time.monotonic", side_effect=iter([0, 1, 1.1, 2, 2.1, 31])):
            with self.assertRaisesRegex(HandStop, "clearance"):
                wait_clear(task, player, guard, Mock())
        task.plan_hand_detour.assert_called_once()
        self.assertTrue(guard.paused)
        self.assertIs(guard.route, sweep)
        self.assertEqual(player.scene_resumes, 0)

    def test_held_observer_does_not_search_for_pickup_or_chase_load(self):
        from active.session import Active

        rest = (0.0,) * 15
        task = Active(NS(mock=False, hand_guard=Mock()), rest, [])
        task.anchor = rest
        task.vision = Mock(project=NS(wrist_rgb={"K": np.eye(3)}))
        task.pick_and_place = Mock()
        task.aim = Mock(side_effect=AssertionError("unexpected wrist motion"))
        task.observe_then_pick(rest[:7])
        task.pick_and_place.assert_called_once_with(rest[:7])
        self.assertTrue(task.vision.require_wrist and task.vision.watch_wrist)
        task.loaded = True
        task.player = Mock(grip=NS(hold=.01, lost=None))
        task.player.monitor.return_value = (rest, rest)
        task.vision.quality.return_value = 0.
        task.vision.carry_coverage.return_value = .4
        task.vision.fresh_pair.return_value = (123, 124)
        self.assertEqual(task.watch_after_lift(rest[:7], "checked"), "checked")
        task.vision.fresh_pair.return_value = None
        with self.assertRaisesRegex(ValueError, "lost coverage"):
            task.watch_after_lift(rest[:7], "checked")

    def test_hand_detour_rejoins_unissued_knots_and_pins_observer(self):
        import time
        from active.session import Active
        q = (0.,) * 15
        node = Mock(mock=False, limits=[(-2., 2.)] * 15)
        task = Active(node, q, [])
        task.phase = "carry_to_shelf"
        task.loaded = task.hold_observer = True
        task.anchor = q
        task.hand_rates = (.1, .01, 1.)
        task.hand_remaining = [(0.,) * 7 + (i / 100.,) + (0.,) * 7 for i in range(1, 6)]
        task.player = Mock(grip=None, command=q, trim=(.002,) * 7 + (0.,) * 8)
        task.player.trimmed.side_effect = lambda v: tuple(np.add(v, task.player.trim))
        task.player.feedback.return_value = (q, q)
        task.vision = Mock()
        task.vision.blocked.return_value = False
        task.vision.prepare_sweep.return_value.done.return_value = True
        task.planner = Mock()
        task.planner.request.side_effect = [
            {"candidates": [[[.01, .1, 0., 0., 0., 0., 0.], list(task.hand_remaining[2][7:14])]]},
            {"checked": 1}]
        guard = Mock(stable_hand={"box": np.array([[.2, .1, .3], [.3, .2, .4]])})
        guard.detour_ready.return_value = True
        guard.blocks_candidate.return_value = False
        targets, sweep = task.plan_hand_detour(q, guard, time.monotonic() + 30.)
        self.assertEqual(task.planner.request.call_args_list[0].args[0]["goal"],
                         list(task.hand_remaining[2][7:14]))
        self.assertEqual([t[7:] for t in targets[1:]], [t[7:] for t in task.hand_remaining[2:]])
        points = task.planner.request.call_args.args[0]["points"]
        self.assertEqual(len(points), len(sweep.times))
        self.assertTrue(sweep.held_observer)
        np.testing.assert_allclose(np.array(points)[:, :7], 0., atol=1e-10)
        request = task.planner.request.call_args_list[0].args[0]
        self.assertEqual(request["hand_bounds"], guard.stable_hand["box"].tolist())
        for phase, loaded, join, advance in (("carry_to_shelf", True, 3, 1),
                                              ("right_approach", False, 0, 0)):
            task.phase, task.loaded = phase, loaded
            end = list(task.hand_remaining[join][7:14])
            task.planner.request.side_effect = [
                {"candidates": [[[.01, .1, 0., 0., 0., 0., 0.], end]], "advance": advance},
                {"checked": 1}]
            targets, _ = task.plan_hand_detour(q, guard, time.monotonic() + 30.)
            request = task.planner.request.call_args_list[-2].args[0]
            self.assertEqual((request["phase"], request["loaded"]), (phase, loaded))
            self.assertEqual(request["suffix"], [list(t[7:14]) for t in task.hand_remaining[join-advance+1:]])
            self.assertEqual([t[7:] for t in targets[1:]], [t[7:] for t in task.hand_remaining[join:]])
        for answer in ({"advance": 1, "candidates": []}, {"candidates": [[[0.] * 7]]}):
            task.planner.request.side_effect = [answer]
            with self.assertRaises(ValueError):
                task.plan_hand_detour(q, guard, time.monotonic() + 30.)
        guard.detour_ready.side_effect = [True, False]
        task.planner.request.side_effect = [{"candidates": []}]
        self.assertIsNone(task.plan_hand_detour(q, guard, time.monotonic() + 30.))

    def test_unavailable_detour_waits_for_fresh_clearance(self):
        task = Mock(phase="right_approach", hold_observer=True)
        task.vision.blocked.return_value = False
        task.plan_hand_detour.return_value = None
        guard = Mock(polling_transit=True, route=task.sweep, paused=True,
                     observer_pause=None, present=True, conflict=True, last=(0, 0), sam_stamp=0)
        guard.detour_ready.return_value = True
        player = Mock(grip=None, scene_resumes=0, command=(0.,) * 15)
        player.feedback.return_value = ((0.,) * 15, (0.,) * 15)
        ticks = iter(range(1, 200))

        def sample():
            t = next(ticks) * 100_000_000
            guard.last = (t, t)
            guard.sam_stamp = t - 1
            guard.present = guard.conflict = t < 3_000_000_000
            return t

        with patch("active.hand_pause.time.monotonic", side_effect=lambda: next(ticks) * .1), \
             patch("active.hand_pause.time.time_ns", side_effect=sample):
            wait_clear(task, player, guard, Mock())
        task.plan_hand_detour.assert_called_once()
        self.assertFalse(guard.paused)
        self.assertIsNone(guard.route)
        self.assertEqual(player.scene_resumes, 1)
        player.send_window.assert_not_called()

    def test_detour_removes_hand_even_on_rejection_or_planner_failure(self):
        from active.worker import hand_detour
        from moveit_msgs.msg import CollisionObject
        task = Mock(req={"active": True}, limits=np.tile([-2., 2.], (7, 1)))
        task.call.return_value.success = True
        cmd = dict(goal=[.1]*7, suffix=[], phase="right_approach", loaded=False,
                   hand_bounds=[[.1, .2, .3], [.2, .3, .4]])
        for checks, reason in (([False], "blocked_start"), ([True, False], "blocked_endpoint"),
                               ([RuntimeError("planner offline")], None)):
            task.valid.side_effect = checks
            if reason:
                result = hand_detour(task, np.zeros(15), cmd, None)
                self.assertEqual(result, {"candidates": [], "reason": reason})
            else:
                with self.assertRaisesRegex(RuntimeError, "planner offline"):
                    hand_detour(task, np.zeros(15), cmd, None)
            obj = task.call.call_args.args[1].scene.world.collision_objects[0]
            self.assertEqual((obj.id, obj.operation), ("active_stereo_hand", CollisionObject.REMOVE))

    def test_held_observer_waits_out_interference_without_detouring(self):
        task = Mock(phase="carry_to_shelf", hold_observer=True)
        task.vision.blocked.return_value = False
        guard = Mock(polling_transit=True, route=task.sweep, paused=True,
                     present=True, conflict=True, last=(0, 0), sam_stamp=0)
        player = Mock(grip=None, scene_resumes=0, command=(0.,) * 15)
        player.feedback.return_value = ((0.,) * 15, (0.,) * 15)

        def sample(t):
            guard.last = [t, t]
            guard.sam_stamp = t - 1
            guard.present = guard.conflict = t <= 3_000_000_000
            return t

        ticks = iter(range(1, 100))
        with patch("active.hand_pause.time.monotonic", side_effect=lambda: next(ticks) * .1), \
             patch("active.hand_pause.time.time_ns", side_effect=lambda: sample(next(ticks)*500_000_000)):
            wait_clear(task, player, guard, Mock())
        task.plan_hand_detour.assert_not_called()
        player.send_window.assert_not_called()
        self.assertEqual(player.scene_resumes, 1)

    def test_stereo_gate_preserves_taught_approach_and_holds_on_failure(self):
        from active.session import Active
        from taught import load_route, stages_from_recording

        rest = (0.0,) * 15
        task = Active(NS(mock=False, hand_guard=Mock()), rest,
                      stages_from_recording(load_route(), rest))
        task.prepare_pickup = Mock(return_value=({"entry": [rest[:7], rest[:7]]}, {}))
        task.move = Mock()
        task.player = Mock()
        task.stage = Mock(side_effect=RuntimeError("stop before contact"))
        with patch("active.raised_check.confirm", side_effect=ValueError("bad geometry")):
            with self.assertRaisesRegex(ValueError, "geometry"):
                task.pick_and_place(None)
        task.move.assert_not_called()
        with patch("active.raised_check.confirm"):
            with self.assertRaisesRegex(RuntimeError, "before contact"):
                task.pick_and_place(None)
        taught = task.pickup["right_approach"].targets
        self.assertEqual(task.move.call_args.args[2], [q[7:14] for q in taught])
        task.player.close_at_pickup.assert_not_called()


class FixtureConsensus(unittest.TestCase):
    def setUp(self):
        self.views = [
            (np.float32([[272, 75], [457, 73], [453, 251], [305, 243]]), 92),
            (np.float32([[265, 60], [478, 57], [414, 228], [313, 222]]), 87),
        ]

    def test_observer_requires_both_fixed_zones_and_skips_print_matching(self):
        from active.observer_trial import check_fixture
        import scene as prints

        image = np.zeros((360, 640, 3), dtype=np.uint8)
        k = np.array([[360, 0, 320], [0, 360, 180], [0, 0, 1]], dtype=float)
        # World x points into the image, y points right, z points up.
        camera = [[0, 0, 1, 0], [1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]]
        chest = dict(size=[360, 640], K=k, base_from_chest=camera)
        scene = dict(occupied_center_m=[.50, 0., .10], deck_z_m=-.15,
                     occupied_front_m=.42, board_x_m=.60)
        rim = np.array([(x, y) for x in (*range(165, 216, 8), *range(426, 486, 8))
                        for y in range(73, 316, 15)], dtype="f4")
        background = np.array([(x, y) for x in (*range(15, 120, 10), *range(530, 610, 10))
                               for y in range(20, 350, 25)], dtype="f4")
        packet = np.array([(x, y) for x in range(290, 350, 5)
                           for y in range(114, 235, 7)], dtype="f4")
        base = np.vstack((rim, background, packet))
        with patch.object(prints, "print_candidates", side_effect=AssertionError("print matching used")):
            with patch("rgb_start.correspondences", return_value=(base, base)):
                fixed = check_fixture(image, k, image, chest, scene)
            moved = base.copy()
            moved[-len(packet):, 0] += 25
            with patch("rgb_start.correspondences", return_value=(base, moved)):
                self.assertEqual(check_fixture(image, k, image, chest, scene), fixed)
            moved = base.copy()
            moved[:len(rim), 1] += 14
            with patch("rgb_start.correspondences", return_value=(base, moved)):
                with self.assertRaisesRegex(ValueError, "固定貨架"):
                    check_fixture(image, k, image, chest, scene)
            with patch("rgb_start.correspondences", return_value=(base, base + [14, 0])):
                with self.assertRaisesRegex(ValueError, "胸鏡背景"):
                    check_fixture(image, k, image, chest, scene)

    def test_pickup_still_rejects_disagreement(self):
        import scene

        with patch.object(scene, "print_candidates", return_value=self.views):
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                scene.printed_face(None)
