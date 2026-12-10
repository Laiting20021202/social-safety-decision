"""Exercise the loaded transit separately from the registered final approach."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from active.session import Active, ReplanPlacement
from active.vision import CHEST, WRIST, Cameras, small
from active.worker import follow_knots, route
from kinematics import tip_error
from motion import Player
from single.planner import NAMES, Planning, pose
from test_tracking import Plant
from tracking import ToolProgress
from trajectory_profile import Profile


class CarryRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.q = (0.0,) * 14 + (0.012,)
        plant = self.plant = Plant(self.q, np.zeros(15))
        plant.mock = False
        plant.stage = "bag1/carry_to_shelf"
        plant.tip = lambda q: pose(np.eye(3), [0.5 * q[7], 0.02 * q[8], 0])
        plant.precision_frames = {"pickup": np.eye(4)}
        plant.tip_error = lambda q, key: tip_error(
            plant.tip(q), plant.precision_frames[key]
        )
        plant.finger_sample = (0.0, 0.012, 0.5)
        t = self.t = plant.active_control = Active(plant, self.q, [])
        t.phase = "carry_to_shelf"
        t.loaded, t.descent_steps, t.anchor = True, 4, self.q
        for name in ("motion.Heartbeat", "motion.report", "active.session.report"):
            handle = patch(name)
            self.events = handle.start()
            self.addCleanup(handle.stop)
        clock = patch("motion.time.monotonic", side_effect=lambda: plant.clock.t)
        clock.start()
        self.addCleanup(clock.stop)
        p = self.p = t.player = Player(plant, self.q)
        p.taught = True
        p.grip = NS(
            hold=0.012,
            width=0.012,
            lost=None,
            load_target=None,
            adjusting_since=None,
            check=Mock(return_value=None),
        )
        self.target = (*self.q[:8], 1.2, *self.q[9:])
        self.tool = ToolProgress(t.phase)

    def test_reference_bag_rechecks_smaller_offset_before_sending_and_keeps_the_grip(self):
        p, t = self.p, self.t
        p.active, t.grasp_test, t.loaded = t, True, True
        p.trim[8] = .040
        moved_left = tuple([.014, *self.q[1:]])
        p.monitor = Mock(side_effect=[(self.q, self.q), (moved_left, self.q)])
        sent = []
        def profile(goals):
            if p.trim[8] > .031:
                raise ValueError("carry_to_shelf collision: reference_pouch/carried_pouch")
            sent.append((goals[0], p.trim[8], p.command))
        p.follow = profile
        p.follow_grasp_waypoints([self.target], "right")
        assert len(sent) == 1 and sent[0][1] == .030
        assert sent[0][0][0] == sent[0][2][0] == moved_left[0]
        assert sent[0][0][-1] == p.grip.hold == .012

    def test_adaptive_carry_uses_the_lowest_checked_height_allowed_by_geometry(self):
        from active.worker import fit_carry_height
        task = NS(req={"scene": dict(occupied_front_m=.4, board_x_m=.43,
                                     occupied_center_m=[.4, .2, .2], deck_z_m=0.)})
        task.fk = lambda side, q, tip: pose(np.eye(3), q[:3])
        task.ik = lambda seed, T: np.r_[T[:3, 3], seed[3:]]
        path = np.zeros((3, 7))
        path[:, 0], path[:, 2] = [.1, .2, .3], [.16, .26, .16]
        for clearance in (.15, .185, .22):
            task.valid = lambda side, q, payload: abs(q[0]-.20) >= .008 or q[2] >= clearance
            route = fit_carry_height(task, path, np.eye(4))
            np.testing.assert_allclose(route[:, 0], path[:, 0])
            np.testing.assert_allclose(route[[0, -1]], path[[0, -1]])
            self.assertGreaterEqual(route[1, 2], max(.16, clearance) - 1e-9)
            self.assertLessEqual(route[1, 2], max(.16, clearance) + .009)

    def test_shelf_blocked_taught_knots_are_raised_over_their_original_xy(self):
        task = NS(req={"grasp_test": True}, failure="shelf/carried_pouch")
        task.fk = lambda side, q, link: pose(np.eye(3), q[:3])
        task.ik = lambda seed, target: np.r_[target[:3, 3], seed[3:]]
        task.valid = lambda side, q, bag, finger=None: not (.009 < q[0] < .036 and q[2] < .026)
        start = np.zeros(7)
        targets = np.array([[.015, .012, 0., 0., 0., 0., 0.],
                            [.032, .021, 0., 0., 0., 0., 0.],
                            [.051, .018, 0., 0., 0., 0., 0.], [.06, .018, 0., 0., 0., 0., 0.]])
        raised = []
        path, repairs = follow_knots(task, start, targets, np.eye(4), .012, raised_knots=raised)
        self.assertEqual(repairs, [[0, 2]])
        self.assertEqual(raised, [1, 2])
        for knot in targets[:2]:
            self.assertTrue(any(np.allclose(q[:2], knot[:2]) and q[2] >= .029 for q in path))
        np.testing.assert_allclose(path[-2:], targets[-2:])

    def test_raised_descent_starts_at_each_measurement_without_relearning_the_carry_bias(self):
        p, t = self.p, self.t
        p.active = t
        t.grasp_test, t.placement_rise, t.phase = True, .03, "seat_on_shelf"
        p.monitor = Mock(return_value=(self.q, self.q))
        p.follow = Mock()
        targets = [self.target, self.target]
        p.follow_grasp_waypoints(targets, "right")
        self.assertEqual(p.follow.call_count, 2)
        self.assertEqual(list(p.trim[7:14]), [0.]*7)
        self.assertEqual(p.command, self.q)

    def test_after_hand_hold_rejoin_only_unissued_right_knots(self):
        from taught import load_route

        record = load_route()["packets"][0]
        knots = next(s["q"] for s in record["segments"] if s["name"] == "carry")
        self.plant.hand_guard = Mock()
        self.t.hold_observer = True
        self.t.anchor = (*([.15] * 7), *self.q[7:])
        remaining = self.t.targets("right", knots[12:], self.q[-1])
        brake = np.mean(knots[11:13], axis=0)
        self.p.command = (*self.t.anchor[:7], *brake, self.q[-1])
        worker = NS(q={}, valid=lambda *a: True, record=lambda: record, plan=Mock())

        def solve(op, **kw):
            self.assertEqual(op, "refine")
            return route(worker, dict(op=op, q=self.p.command, **kw))

        self.t.request = solve
        self.assertEqual(self.t.resume(remaining), remaining)
        worker.plan.assert_not_called()

    def test_only_blocked_span_is_replaced_and_goal_is_mandatory(self):
        def point(x, y=0.):
            return np.array([x, y, 0., 0., 0., 0., 0.])

        bag = object()
        def valid(side, p, carried, finger=None):
            self.assertIs(carried, bag)
            return not (.35 < p[0] < .65 and p[1] < .1)

        worker = NS(valid=valid, plan=Mock(return_value=np.array(
            [point(.2), point(.5, .3), point(.8)])))
        path, fixes = follow_knots(worker, point(0), [point(.2), point(.4), point(.6),
                                  point(.8), point(1)], bag, .012)
        np.testing.assert_allclose(path, [point(0), point(.2), point(.5, .3), point(.8), point(1)])
        self.assertEqual(fixes, [[1, 3]])
        worker.plan.assert_called_once()
        worker.plan.side_effect = ValueError("goal collision")
        with self.assertRaisesRegex(ValueError, "goal collision"):
            follow_knots(worker, point(0), [point(.2), point(.4)], bag, .012)

    def test_following_lag_retimes_the_checked_carry_without_a_hold(self):
        plant, task, p = self.plant, self.t, self.p
        plant.state = lambda: (max(1, plant.get_clock().now().nanoseconds),
                               tuple(plant.q), tuple(plant.v))
        task.request = Mock(return_value={"state_checks": 1})
        pump = plant.pump
        samples = []

        def sluggish(dt):
            before = plant.q.copy()
            pump(dt)
            # Model a motor that keeps moving but follows its command slowly.
            plant.q = before + (plant.source - before) * min(1., 4.0 * dt)
            plant.v = (plant.q - before) / dt
            samples.append((plant.clock.t, plant.q[8], float(plant.source[8] - plant.q[8])))

        plant.pump = sluggish
        targets = [(*self.q[:8], x, *self.q[9:]) for x in (.32, .66, 1.0)]
        with patch("motion.report") as log:
            p.follow(targets)
            actual = p.settled(targets[-1])
        events = [call for call in log.call_args_list if call.args[0] == "tracking_retimed"]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].kwargs["joint"], "openarm_right_joint2")
        self.assertFalse(any(call.args[0] == "tracking_catch_up" for call in log.call_args_list))
        self.assertAlmostEqual(actual[8], targets[-1][8], delta=.030)
        self.assertLess(max(error for _, _, error in samples), .066)
        self.assertEqual(task.request.call_count, 1)
        end = events[0].kwargs["start_s"]
        peak_before = max(error for seconds, _, error in samples if seconds < end)
        peak_after = max(error for seconds, _, error in samples if seconds > end + .4)
        self.assertLess(peak_after, peak_before * .88)
        self.assertTrue(all(x[1] <= y[1] for x, y in zip(samples, samples[1:])))

    def test_three_moving_offsets_repair_before_inspection_without_replacing_the_slot(
        self,
    ):
        plant, t, p = self.plant, self.t, self.p
        original = plant.pump

        def drift(dt):
            x = plant.q[8]
            plant.lag[7] = 0.042 if 0.08 < x < 0.41 or x > 0.77 else 0
            original(dt)

        plant.pump = drift

        def solve(op, **kw):
            if op == "validate":
                self.assertTrue(kw["loaded"])
                return {}
            self.assertEqual(op, "refine")
            self.assertEqual(kw["trim"], p.trim[:-1])
            return {"path": kw["path"]}

        t.request = Mock(side_effect=solve)
        with patch("motion.Profile", wraps=Profile) as profiles:
            p.follow([self.target])
            actual = p.settled(self.target)
            # A second follow() is how a full placement replan restarts streaming.
            p.follow([self.target])
        ops = [c.args[0] for c in t.request.call_args_list]
        self.assertEqual(ops.count("refine"), 3)
        self.assertTrue(
            all(ops[i + 1] == "validate" for i, op in enumerate(ops) if op == "refine")
        )
        self.assertIsNone(t.registered_epoch)
        self.assertLess(tip_error(plant.tip(actual), plant.tip(self.target))[0], 0.007)
        self.assertEqual(t.carry_slowdowns, 3)
        self.assertAlmostEqual(profiles.call_args.kwargs["arm_rate"], 5.25 * 0.75**3)
        self.assertEqual(t.carry_stalls, 0)

    def test_repeated_correction_without_progress_and_total_budget_are_bounded(self):
        self.t.carry_progress(self.q, [self.target])
        self.t.carry_progress(self.q, [self.target])
        with self.assertRaisesRegex(RuntimeError, "progress"):
            self.t.carry_progress(self.q, [self.target])
        for i in range(1, 4):
            self.t.carry_progress((*self.q[:8], 0.1 * i, *self.q[9:]), [self.target])
        with self.assertRaisesRegex(RuntimeError, "progress"):
            self.t.carry_progress((*self.q[:8], 0.4, *self.q[9:]), [self.target])

    def test_registered_trim_change_replaces_placement_but_existing_trim_does_not(self):
        t, p = self.t, self.p
        t.registered_epoch = 0
        p.trim[7] = 0.02
        p.settled = Mock(return_value=self.q)
        t.request = Mock(return_value={"path": [self.q[7:14], self.target[7:14]]})
        self.assertEqual(
            t.correct_tracking(self.q, [self.target], self.tool), [self.target]
        )
        t.request.assert_called_once()

        def adjust(*args, **kwargs):
            p.trim[7] += 0.01
            return self.q

        p.settled.side_effect = adjust
        with self.assertRaises(ReplanPlacement):
            t.correct_tracking(self.q, [self.target], self.tool)
        t.request.assert_called_once()

    def test_unsafe_reconnection_needs_full_plan_and_unstable_grip_stays_stopped(self):
        t, p = self.t, self.p
        p.settled = Mock(return_value=self.q)
        t.request = Mock(side_effect=ValueError("blocked"))
        with self.assertRaises(ReplanPlacement):
            t.correct_tracking(self.q, [self.target], self.tool)
        p.grip.lost = 0.1
        with self.assertRaisesRegex(RuntimeError, "contact"):
            t.correct_tracking(self.q, [self.target], self.tool)
        t.request.assert_called_once()

    def test_resume_during_repair_discards_local_result_and_checks_measured_connection(
        self,
    ):
        t, p = self.t, self.p
        p.settled = Mock(return_value=self.q)
        p.trim[8] = 0.02

        def solve(op, **kw):
            if op == "refine":
                p.scene_resumes += 1
                return {"path": [self.q[7:14], self.q[7:14]]}
            self.assertEqual(op, "connect")
            self.assertTrue(kw["replan"] and kw["loaded"])
            self.assertEqual(kw["trim"], p.trim[:-1])
            return {"strategy": "REPLAN", "path": [self.q[7:14], self.target[7:14]]}

        t.request = solve
        self.assertEqual(
            t.correct_tracking(self.q, [self.target], self.tool), [self.target]
        )

    def test_compensated_reconnection_checks_offset_and_restores_task_even_on_failure(
        self,
    ):
        task = Planning.__new__(Planning)
        task.q = dict.fromkeys(NAMES, 0.0)
        task.limits = np.tile([-2.0, 2.0], (16, 1))
        task.failure = "pouch"
        task.valid_state = Mock(side_effect=lambda side, q, bag, finger: q[0] < 0.115)
        task.plan = Mock(side_effect=ValueError("goal collision"))
        cmd = {
            "op": "refine",
            "q": self.q,
            "path": [[0.0] * 7, [0.1] + [0.0] * 6],
            "trim": [0.0] * 7 + [0.02] + [0.0] * 6,
        }
        with self.assertRaisesRegex(ValueError, "goal collision"):
            route(task, cmd)
        self.assertIsNone(task.command_trim)
        self.assertEqual(route(task, dict(cmd, trim=[0.0] * 14))["strategy"], "DIRECT")
        for bad in ([0.0] * 13, [0.11] * 14, [float("nan")] * 14):
            with self.assertRaisesRegex(ValueError, "compensation"):
                route(task, dict(cmd, trim=bad))

    def test_hint_only_prompts_camera_move_then_requires_both_fresh_forecasts(self):
        t, p = self.t, self.p
        t.loaded = False
        t.vision = Mock()
        t.coverage_hint = {"old": True}
        t.vision.carry_coverage.side_effect = [0.80, 0.64, 0.65]
        t.aim = Mock(return_value=True)
        t.confirm_view = Mock(return_value=True)
        t.request = Mock(return_value="pickup")
        t.transfer = Mock(return_value={"new": True})
        p.monitor = Mock(return_value=(self.q, self.q))
        self.assertEqual(t.prepare_pickup(np.zeros(7)), ("pickup", {"new": True}))
        t.aim.assert_called_once()
        t.request.assert_called_once_with("pickup")
        t.transfer.assert_called_once_with(preview=True)
        self.assertIsNone(t.coverage_hint)
        self.assertEqual(t.vision.carry_coverage.call_args.args[1], {"new": True})

    def test_real_rgb_difference_blocks_new_windows_until_stable_automatic_replan(self):
        t, p, plant = self.t, self.p, self.plant
        cam = t.vision = Cameras.__new__(Cameras)
        cam.enabled = cam.watch_wrist = cam.carrying = True
        cam.require_wrist = False
        cam.check_source = Mock()
        cam.last_stamp = 0
        cam.initial = cam.last_mask = np.zeros((180, 320), "u1")
        cam.project = Mock()
        cam.project.mask.return_value = cam.initial
        cam.released = cam.source_ms = None
        cam.errors, cam.arrivals, cam.intervals = {}, {}, {}
        image = np.zeros((180, 320, 3), "u1")
        image[:, :100] = 190
        cam.reference = small(image)
        cam.refresh = Mock()
        base = 2_000_000_000
        now = lambda: base + round(plant.clock.t * 1e9)
        original = plant.pump
        sent = []
        resume = []
        publish = p.send_window

        def window(*args):
            sent.append(plant.clock.t)
            return publish(*args)

        p.send_window = window

        def pump(dt):
            original(dt)
            frame = image.copy()
            if 0.6 <= plant.clock.t < 1.6:
                frame[70:110, 140:185] = 255
            cam.frames = {CHEST: (now(), frame), WRIST: (now(), image)}

        plant.pump = pump
        pump(0.001)

        def solve(op, **kwargs):
            if op == "validate":
                return {}
            self.assertEqual(op, "connect")
            self.assertTrue(kwargs["replan"])
            resume.append(plant.clock.t)
            return {"strategy": "REPLAN", "path": [plant.q[7:14], self.target[7:14]]}

        t.request = Mock(side_effect=solve)
        with patch("active.vision.time.time_ns", side_effect=now):
            p.follow([self.target])
        self.assertEqual(p.scene_resumes, 1)
        self.assertEqual(len(resume), 1)
        self.assertGreaterEqual(resume[0], 2.30)
        self.assertLess(resume[0], 2.50)
        self.assertIsNone(p.lease.resume)
        self.assertFalse(any(0.6 <= at < resume[0] for at in sent))
        self.assertTrue(any(at >= resume[0] for at in sent))
        self.assertEqual(
            [c.args[0] for c in t.request.call_args_list],
            ["validate", "connect", "validate"],
        )
        events = {call.args[0]: call.kwargs for call in self.events.call_args_list}
        self.assertIn("RGB change", events["active_obstruction_hold"]["reason"])
        self.assertIn("active_hold_low_velocity", events)
        self.assertLessEqual(cam.checked_count, plant.next_stamp)

    def test_mock_intrusion_timing_is_json_serializable(self):
        import json

        self.plant.mock = True
        self.t.checkpoint(self.p, self.target, np.zeros(15))
        events = {c.args[0]: c.kwargs for c in self.events.call_args_list}
        self.assertIs(events["active_hold_low_velocity"]["mock"], True)
        json.dumps(events, allow_nan=False)
