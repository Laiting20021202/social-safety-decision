"""Reproduce the four delayed wrist samples and verify autonomous observer changes."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

from active.session import Active, require_start
from active.vision import CHEST, WRIST, Cameras, RGBReader, small
from active.worker import route
from route import JOINTS
from single.planner import D415_OBSERVER, NAMES, Planning


class DelayedWristTests(unittest.TestCase):
    def setUp(self):
        self.ns = 2_000_000_000
        self.clock = NS(time_ns=lambda: self.ns, monotonic=lambda: self.ns * 1e-9)
        for name in ("active.session.time", "active.vision.time"):
            timer = patch(name, self.clock)
            timer.start()
            self.addCleanup(timer.stop)
        events = patch("active.session.report")
        self.events = events.start()
        self.addCleanup(events.stop)
        self.q = (0.0,) * 15
        self.trial = Active(NS(mock=False, pump=self.pump), self.q, [])
        self.trial.phase = "left_observe"
        self.trial.at_observer_stop = True
        self.player = Mock(grip=None, scene_resumes=0)
        self.player.feedback.return_value = self.q, self.q
        cam = self.cam = self.trial.vision = Cameras.__new__(Cameras)
        cam.enabled = cam.require_wrist = True
        cam.watch_wrist = cam.carrying = False
        cam.check_source = Mock()
        cam.refresh = Mock()
        self.image = np.zeros((180, 320, 3), "u1")
        self.image[:, :100] = 190
        cam.reference = small(self.image)
        cam.initial = cam.last_mask = np.zeros((180, 320), "u1")
        cam.project = Mock()
        cam.project.mask.return_value = cam.initial
        cam.last_stamp = 0
        cam.released = cam.source_ms = None
        cam.arrivals, cam.intervals, cam.errors = {}, {}, {}
        self.stream = "healthy"
        self.delay(92.1, 224.7)

    def delay(self, chest_ms, wrist_ms):
        self.ticks = 0
        self.cam.frames = {
            n: (self.ns - round(age * 1e6), self.image)
            for n, age in ((CHEST, chest_ms), (WRIST, wrist_ms))
        }
        self.assertTrue(self.cam.blocked(self.q))
        self.assertEqual(self.cam.reason, "stale RGB fixed_left")

    def pump(self, seconds):
        self.ticks += 1
        self.ns += round(seconds * 1e9)
        if self.ticks % 5 != 1:
            return
        stamp = self.ns - 72_000_000
        chest = self.image.copy()
        if self.stream == "intrusion":
            chest[60:100, 150:180] = 255
        self.cam.frames[CHEST] = stamp, chest
        if self.stream == "dropped":
            return
        if self.stream == "invalid":
            self.cam.errors[WRIST] = "invalid"
        elif self.stream == "frozen" and self.ticks > 1:
            return
        self.cam.frames[WRIST] = (
            stamp,
            self.image if self.stream != "covered" else np.zeros_like(chest),
        )

    def test_all_four_recorded_delays_recover_at_empty_stop_without_resume(self):
        for ages in ((92.1, 224.7), (103.3, 236.0), (158.6, 223.6), (92.4, 224.9)):
            self.delay(*ages)
            self.assertEqual(
                self.trial.checkpoint(self.player, self.q, self.q), (self.q, self.q)
            )
            self.assertGreaterEqual(self.ticks, 16)
            self.assertEqual(self.player.scene_resumes, 0)
        self.assertEqual(self.trial.wrist_refreshes, 4)
        self.assertEqual(
            [c.args[0] for c in self.events.call_args_list],
            ["wrist_refresh_wait", "wrist_refresh_clear"] * 4,
        )
        self.player.feedback.assert_called_with(observe=False)
        self.player.follow.assert_not_called()
        self.delay(95, 225)
        self.assertIsNone(self.trial.refresh_delayed_wrist(self.player, self.q, self.q))

    def test_no_auto_clear_for_obstruction_drop_bad_frame_frozen_or_covered(self):
        for problem in ("intrusion", "dropped", "invalid", "frozen", "covered"):
            with self.subTest(problem=problem):
                self.cam.errors.clear()
                self.ns += 1_000_000_000
                self.delay(100, 236)
                self.stream = problem
                self.assertIsNone(
                    self.trial.refresh_delayed_wrist(self.player, self.q, self.q)
                )
                if problem == "intrusion":
                    self.assertIn("RGB change", self.cam.reason)
        self.assertEqual(self.trial.wrist_refreshes, 0)

    def test_no_wait_while_moving_loaded_or_outside_observation_stop(self):
        velocity = (0.06,) + self.q[1:]
        t = self.trial
        self.assertIsNone(t.refresh_delayed_wrist(self.player, self.q, velocity))
        t.loaded = True
        self.assertIsNone(t.refresh_delayed_wrist(self.player, self.q, self.q))
        t.loaded = False
        t.at_observer_stop = False
        self.assertIsNone(t.refresh_delayed_wrist(self.player, self.q, self.q))
        t.at_observer_stop = True
        self.delay(83, 360)
        self.assertIsNone(t.refresh_delayed_wrist(self.player, self.q, self.q))
        self.player.feedback.assert_not_called()

    def test_encoder_drift_aborts_wait(self):
        self.player.feedback.return_value = ((0.006,) + self.q[1:], self.q)
        self.assertIsNone(self.trial.refresh_delayed_wrist(self.player, self.q, self.q))

    def test_delayed_wrist_cannot_hide_chest_intervention(self):
        self.stream = "intrusion"
        self.pump(0.012)
        self.cam.frames[WRIST] = (self.ns - 225_000_000, self.image)
        self.assertTrue(self.cam.blocked(self.q))
        self.assertIn("RGB change", self.cam.reason)
        self.assertIsNone(self.trial.refresh_delayed_wrist(self.player, self.q, self.q))

    def test_thread_fault_and_invalid_image_are_not_lost_between_reads(self):
        feed = RGBReader((180, 320))
        feed.thread = Mock()
        feed.thread.is_alive.return_value = True
        message = NS(
            header=NS(stamp=NS(sec=1, nanosec=920_000_000), frame_id="wrong"),
            data=cv2.imencode(".jpg", self.image)[1],
        )
        feed.receive(WRIST, message)
        message.header.frame_id = WRIST + "_color_optical_frame"
        feed.receive(WRIST, message)
        images, errors, *_ = feed.snapshot()
        self.assertIn(WRIST, errors)
        self.assertEqual(images[WRIST][0], 1_920_000_000)
        self.assertFalse(feed.snapshot()[1])
        feed.receive(WRIST, message)
        self.assertIn("reversed", feed.snapshot()[1][WRIST])
        feed.thread.is_alive.return_value = False
        with self.assertRaisesRegex(RuntimeError, "reader stopped"):
            feed.snapshot()


class ObserverPlanningTests(unittest.TestCase):
    def setUp(self):
        self.q = (0.0,) * 15
        self.trial = t = Active(NS(mock=False), self.q, [])
        t.anchor = self.q
        t.player = Mock(
            scene_resumes=0,
            command=self.q,
            trim=[0.0] * 15,
            grip=NS(hold=0.005, lost=None),
        )
        t.player.monitor.return_value = (self.q, self.q)
        t.vision = Mock(require_wrist=True, watch_wrist=False)
        t.vision.carry_coverage.return_value = 0.62
        events = patch("active.session.report")
        events.start()
        self.addCleanup(events.stop)

    def test_replan_only_for_bounded_supported_drift(self):
        req = {"joints": dict.fromkeys(JOINTS, 0.0), "stamp_ns": 100}
        for n in (0, 1, 3):
            q = list(self.q)
            q[n] = 0.05
            self.assertTrue(require_start(req, q, 101))
            q[n] = 0.081
            with self.assertRaises(RuntimeError):
                require_start(req, q, 101)
        for n in (2, 4, 8, 10, 14):
            q = list(self.q)
            q[n] = 0.03
            with self.assertRaises(RuntimeError):
                require_start(req, q, 101)

    def test_new_start_requires_complete_preview_and_restores_measurement(self):
        task = Mock(q=dict.fromkeys(NAMES, 0.0))
        task.record.return_value = {
            "precision": {"pickup": np.eye(4)},
            "feed_rotation": np.eye(3),
            "feed_center_m": [0.0] * 3,
        }
        task.view.return_value = {"path": [[0.0] * 7, D415_OBSERVER.tolist()]}
        task.pickup.return_value = {"checked": ["approach", "lift"]}
        cmd = {"op": "recheck_start", "rest": self.q, "q": self.q}
        with patch("active.worker.checked_transfer", return_value={}) as transfer:
            with self.assertRaisesRegex(ValueError, "complete placement"):
                route(task, cmd)
            self.assertTrue(all(q == 0 for q in task.q.values()))
            transfer.return_value = {
                "final_descent": {"waypoints": [1]},
                "withdraw": [1],
                "return_paths": {"left": [1], "right": [1]},
            }
            self.assertEqual(route(task, cmd), task.view.return_value)
            self.assertTrue(all(q == 0 for q in task.q.values()))
            task.view.return_value = {"hold": ["start collision"]}
            self.assertNotIn("path", route(task, cmd))
            self.assertEqual(transfer.call_count, 2)

    def test_blocked_nominal_goal_tries_checked_alternate_but_invalid_start_stays_blocked(
        self,
    ):
        task = Mock(
            req={"scene": {}, "active": True},
            limits=np.tile([-3.0, 3.0], (len(NAMES), 1)),
        )
        task.lift.side_effect = [
            {"hold": ["goal collision wrist_camera/shelf"]},
            {"path": [[0] * 7, [1] * 7]},
        ]
        task.valid.return_value = True
        self.assertIn("nominal_hold", Planning.view(task))
        self.assertAlmostEqual(task.lift.call_args.args[0][1], D415_OBSERVER[1] - 0.16)
        task.lift.reset_mock()
        task.lift.side_effect = [
            {"hold": ["start collision openarm_body_link0/wrist_camera"]}
        ]
        self.assertNotIn("path", Planning.view(task))
        task.lift.assert_called_once_with()

    def test_rebuild_both_forecasts_after_scene_change(self):
        t = self.trial
        t.request = Mock(side_effect=["old", "new"])

        def forecast(*, preview):
            t.player.scene_resumes = 1
            return "transfer"

        t.transfer = forecast
        self.assertEqual(t.prepare_pickup(np.zeros(7)), ("new", "transfer"))
        self.assertEqual(t.request.call_count, 2)

    def test_loaded_search_rechecks_bag_and_replaces_route(self):
        t = self.trial
        t.loaded = True
        t.vision.quality.side_effect = [0.1, 0.84]
        t.request = Mock(
            return_value={
                "strategy": "DIRECT",
                "path": [[0.0] * 7, [0.0] * 5 + [0.12, 0.0]],
            }
        )
        t.move = Mock()
        t.transfer = Mock(return_value={"slot_m": [0, 0, 0]})
        self.assertEqual(t.watch_after_lift(np.zeros(7), {}), t.transfer.return_value)
        self.assertTrue(t.request.call_args.kwargs["loaded"])
        self.assertEqual(t.request.call_args.kwargs["side"], "left")
        self.assertEqual(t.move.call_args.args[:2], ("left_aim", "left"))
        t.transfer.assert_called_once_with()

    def test_clear_view_does_not_move_and_lost_grip_prevents_adjustment(self):
        t = self.trial
        t.loaded = True
        t.vision.quality.return_value = 0.84
        t.aim = Mock()
        plan = {"slot_m": [0, 0, 0]}
        self.assertIs(t.watch_after_lift(np.zeros(7), plan), plan)
        t.player.grip.lost = "lost"
        with self.assertRaisesRegex(RuntimeError, "stable held pouch"):
            t.watch_after_lift(np.zeros(7), plan)
        t.aim.assert_not_called()

    def test_loaded_view_spline_never_moves_right_targets(self):
        t = self.trial
        t.loaded = t.raised = True
        t.request = Mock()
        other = [0.0] * 15
        other[8] = 0.0001
        with (
            patch("active.session.curve_samples", return_value=[self.q, other]),
            self.assertRaisesRegex(ValueError, "right arm"),
        ):
            t.validate(None)
        t.request.assert_not_called()
        t.player.trim[8] = 0.02
        left = t.targets("left", [[0] * 7], 0.005)[0]
        self.assertAlmostEqual(left[8] + t.player.trim[8], t.player.command[8])


class LiftExposureTests(unittest.TestCase):
    def test_interleaved_real_d415_stamps_wait_then_pair(self):
        from active.vision import matched_exposures

        a, b, c = 1796646544136473389, 1796646544188698730, 1796646544203664307
        history = {CHEST: (a,), WRIST: (b,)}
        self.assertIsNone(matched_exposures(history, 1796646544261347492))
        history[CHEST] = (a, c)
        self.assertEqual(matched_exposures(history, 1796646544274993279), (c, b))
        history[WRIST] = (b, b + 67_200_000)
        self.assertEqual(matched_exposures(history, b + 150_000_000), (c, b))
        self.assertIsNone(matched_exposures(history, b + 220_000_001))

    def test_detector_pair_uses_two_unseen_exposures(self):
        from active.vision import CHEST, WRIST, matched_exposures

        history = {CHEST: [100_000_000, 120_000_000], WRIST: [125_000_000, 141_000_000]}
        self.assertEqual(matched_exposures(history, 150_000_000), (120_000_000, 125_000_000))
        self.assertEqual(matched_exposures(history, 150_000_000, after=(100_000_000, 125_000_000)),
                         (120_000_000, 141_000_000))

    def test_current_fault_or_covered_wrist_cannot_be_hidden_by_history(self):
        camera = Cameras.__new__(Cameras)
        img = np.zeros((180, 320), "u1")
        camera.frames = {CHEST: (100, img), WRIST: (101, img)}
        camera.exposures = {CHEST: (99, 100), WRIST: (101,)}
        camera.require_wrist = False
        with patch("active.vision.time.time_ns", return_value=110):
            camera.errors = {WRIST: "bad optical frame"}
            self.assertIsNone(camera.fresh_pair(synchronized=True))
            camera.errors.clear()
            camera.require_wrist = True
            self.assertIsNone(camera.fresh_pair(synchronized=True))
            camera.require_wrist = False
            self.assertEqual(camera.fresh_pair(synchronized=True), (100, 101))
