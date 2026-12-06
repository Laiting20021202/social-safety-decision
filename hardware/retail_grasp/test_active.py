"""Tests for the attended mode. No device, network or running ROS graph is needed."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from active.client import curve_samples
from active.prepare import check_plan
from active.session import Active, require_start
from active.vision import candidate_views, check_time, foreground, visual_score
from active.worker import checked_transfer, route, validate
from route import FINGER, JOINTS
from single.planner import D415_OBSERVER, Planning, pose
from taught import load_route
from trajectory_profile import Profile


class ActivePlanningTests(unittest.TestCase):
    def setUp(self):
        task = self.task = Planning.__new__(Planning)
        task.q = {FINGER: 0.006}
        task.req = {
            "slots": [[0.2784, -0.1104, 0.21215]],
            "scene": {"occupied_front_m": 0.3684, "deck_z_m": 0.11215},
            "deck_cells": [[u, v] for u in range(20, 37) for v in range(-22, 1)],
        }
        task.valid = Mock(return_value=True)
        task.ik = Mock(return_value=np.zeros(7))
        task.plan = lambda side, start, goal, bag: np.array([start, goal])

    def test_startup_requires_descent_withdrawal_and_both_returns(self):
        path = [[0] * 7, [0.1] * 7]
        transfer = {
            "final_descent": {"waypoints": path},
            "withdraw": path,
            "return_paths": {"left": path, "right": path},
        }
        result = {"left_view": {}, "assisted_pickup": {}, "right_transfer": transfer}
        check_plan(result)
        for key, invalid in (
            ("withdraw", []),
            ("return_paths", {"right": path}),
            ("return_paths", {"left": path}),
            ("final_descent", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_plan(dict(result, right_transfer={**transfer, key: invalid}))
        transfer["final_descent"]["hold"] = ["unreachable IK (3.7 mm, 2.4 deg)"]
        with self.assertRaisesRegex(ValueError, "3.7 mm, 2.4 deg"):
            check_plan(result)
        transfer["hold"] = ["descent local IK branch changed"]
        with self.assertRaisesRegex(ValueError, "local IK branch changed"):
            check_plan(result)

    def test_alternate_yaw_and_rejected_withdrawal_restore_gripper(self):
        task = self.task

        def descend(end, bag, goal, *, steps):
            if goal[1, 0] > np.sin(-0.22):
                return {"hold": ["unreachable IK (3.7 mm, 2.4 deg)"]}
            return {"waypoints": [end.tolist()]}

        task.seating = descend
        seen = []

        def exit_path(task, seat, bag, rest):
            seen.append(task.q[FINGER])
            task.q[FINGER] = 0.028
            if len(seen) == 1:
                raise ValueError("withdrawal changed IK branch")
            return {"withdraw": [seat.tolist()]}

        with patch("active.worker.withdrawal", side_effect=exit_path):
            plan = checked_transfer(task, [0.0] * 15)
        self.assertEqual((plan["yaw_rad"], plan["tilt_rad"]), (-0.24, 0.21))
        self.assertIn("withdrawal changed IK branch", plan["rejected_candidates"][-1])
        self.assertEqual(seen, [0.006, 0.006])
        self.assertEqual(task.q[FINGER], 0.006)

    def test_bounded_subdivision_never_promotes_a_failed_descent(self):
        task = self.task
        task.seating = Mock(return_value={"hold": ["local IK branch changed"]})
        verify = Mock()
        answer = task.transfer(verify_exit=verify)
        self.assertIn("hold", answer)
        self.assertNotIn("carry", answer)
        counts = [call.kwargs["steps"] for call in task.seating.call_args_list]
        self.assertEqual(counts, [4] * 10 + [8] * 10)
        verify.assert_not_called()
        task.req["deck_cells"] = []
        task.seating.reset_mock()
        self.assertIn("hold", task.transfer(verify_exit=verify))
        task.seating.assert_not_called()

    def test_smaller_steps_preserve_collision_and_clearance_checks(self):
        task = self.task
        task.req["scene"]["deck_z_m"] = 0.0
        task.fk = lambda side, q, link: pose(np.eye(3), [0, 0, 0.12 - q[0] / 40])
        task.ik = lambda seed, frame: np.r_[(0.12 - frame[2, 3]) * 40, np.zeros(6)]
        args = (np.zeros(7), np.eye(4), pose(np.eye(3), [0, 0, 0.12]))
        self.assertIn("local IK branch changed", task.seating(*args)["hold"])
        self.assertEqual(task.seating(*args, steps=8)["modeled_gap_mm"], 4.0)
        task.valid.return_value = False
        task.failure = "shelf"
        self.assertIn(
            "near-shelf collision shelf", task.seating(*args, steps=8)["hold"]
        )
        task.valid.return_value = True
        task.fk = lambda *args: pose(np.eye(3), [0, 0, 0.101])
        self.assertIn(
            "insufficient modeled clearance", task.seating(*args, steps=8)["hold"][0]
        )

    def test_observer_detour_rechecks_both_spans_and_limits(self):
        task = self.task
        task.limits = np.tile([-2.0, 2.0], (16, 1))
        start = np.zeros(7)
        path = task.observer_bypass(start, D415_OBSERVER)
        np.testing.assert_allclose(path[[0, -1]], [start, D415_OBSERVER])
        self.assertGreater(task.valid.call_count, 500)
        for joint in (0.25, 1.25):
            task.valid.side_effect = lambda side, q, threshold=joint: (
                abs(q[3] - threshold) > 0.01
            )
            self.assertIsNone(task.observer_bypass(start, D415_OBSERVER))
        task.valid.reset_mock()
        task.limits[7, 1] = 0.30
        self.assertIsNone(task.observer_bypass(D415_OBSERVER, start))
        task.valid.assert_not_called()


class ActiveTests(unittest.TestCase):
    def test_cli_requires_package_terminal_lamp_and_fresh_handover(self):
        cli = Path(__file__).with_name("openarm-cod-test")
        for args in (
            [],
            ["--verify-led"],
            ["--site-ready", "--verify-led"],
            ["--verify-led", "--payload", "empty"],
        ):
            result = subprocess.run(
                [cli, "run", "--route", "active", *args],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=2,
            )
            self.assertEqual(result.returncode, 2, result.stderr)

    def test_measured_rest_and_recency(self):
        req = {"joints": dict.fromkeys(JOINTS, 0.0), "stamp_ns": 20}
        require_start(req, (0.0,) * 15, 21)
        for now in (20, 10, 181_000_000_020):
            with self.assertRaises(RuntimeError):
                require_start(req, (0.0,) * 15, now)
        for i, bad in ((2, 0.027), (14, 0.003), (4, np.nan)):
            q = np.zeros(15)
            q[i] = bad
            with self.assertRaises(RuntimeError):
                require_start(req, q, 22)

    def test_image_staleness_and_replay(self):
        check_time(10, 9, 100)
        for stamp, before, now in (
            (9, 9, 12),
            (8, 9, 12),
            (10, 9, 250_000_011),
            (30_000_000, 0, 1),
        ):
            with self.assertRaises(RuntimeError):
                check_time(stamp, before, now)

    def test_occluder_outside_robot_projection(self):
        ref = np.zeros((180, 320, 3), "u1")
        image = ref.copy()
        image[50:80, 66:104] = 200
        mask = np.zeros(ref.shape[:2], "u1")
        mask[10:35, 10:35] = 1
        self.assertGreater(foreground(ref, image, mask), 60)
        self.assertEqual(foreground(ref, ref, mask), 0)
        mask[50:80, 66:104] = 1
        self.assertEqual(foreground(ref, image, mask), 0)

    def test_blind_view_never_gets_credit(self):
        with patch("scene.printed_face", side_effect=ValueError("no match")):
            self.assertEqual(visual_score(np.zeros((20, 20, 3)), "unused"), 0)
        views = list(candidate_views(np.zeros(7)))
        self.assertEqual(len(views), 7)
        self.assertTrue(all(np.count_nonzero(v) == 1 for v in views[1:]))
        self.assertLessEqual(np.abs(views).max(), 0.20)

    def test_bad_view_budget_never_reaches_pickup(self):
        trial = Active(NS(mock=False), (0.0,) * 15, [])
        trial.player = Mock()
        trial.anchor = trial.rest
        trial.vision = Mock()
        trial.vision.quality.return_value = 0.0
        trial.request = Mock(side_effect=ValueError("blocked"))
        with patch("active.session.report"):
            self.assertFalse(trial.seek(np.zeros(7)))
        self.assertIsNone(trial.selected)
        self.assertEqual(trial.request.call_count, 6)
        self.assertTrue(
            all(x.kwargs["side"] == "left" for x in trial.request.call_args_list)
        )

    def test_left_motion_holds_right_and_right_holds_observer(self):
        rest = tuple(i / 100 for i in range(15))
        trial = Active(NS(mock=False), rest, [])
        trial.anchor = rest
        self.assertEqual(trial.targets("left", [[0.1] * 7], rest[-1])[0][7:], rest[7:])
        self.assertEqual(trial.targets("right", [[0.1] * 7], rest[-1])[0][:7], rest[:7])

    def test_stop_at_ompl_turn_stays_on_checked_spans(self):
        start = np.zeros(15)
        via = start.copy()
        via[7:9] = [0.20, 0.01]
        end = start.copy()
        end[7:9] = [0.23, 0.27]
        curve = Profile(start, [via, end], arm_rate=5.25, stop_at_knots=True)
        self.assertLess(np.max(abs(curve.velocity(curve.knots[1]))), 1e-8)
        samples = np.array(curve_samples(curve))
        self.assertLessEqual(np.max(abs(np.diff(samples, axis=0)).sum(1)), 0.012001)
        for q in samples:
            a, b = (start, via) if q[7] <= via[7] else (via, end)
            self.assertAlmostEqual(
                (q[7] - a[7]) * (b[8] - a[8]), (q[8] - a[8]) * (b[7] - a[7])
            )

    def test_live_carry_refinement_preserves_required_detour(self):
        def safe(side, p, *args):
            return not (0.35 < p[0] < 0.65 and p[1] < 0.15)

        task = NS(q={}, valid=safe, record=lambda: load_route()["packets"][0])
        start = np.zeros(7)
        via = np.array([0.5, 0.5, 0, 0, 0, 0, 0])
        goal = np.array([1.0, 0.0, 0, 0, 0, 0, 0])
        cmd = {"op": "refine", "q": [0.0] * 15, "path": [start, via, goal]}
        self.assertEqual(route(task, cmd)["strategy"], "REFINED")
        task.valid = lambda *args: True
        answer = route(task, cmd)
        self.assertEqual(answer["strategy"], "DIRECT")
        self.assertEqual(answer["path"][-1], goal.tolist())

    def test_unsafe_spline_raises_and_restores_buffer(self):
        task = NS(
            q={},
            valid=lambda *a: False,
            failure="backboard",
            update=Mock(),
            req={"scene": {}},
        )
        with self.assertRaisesRegex(ValueError, "backboard"):
            validate(task, np.zeros((2, 15)), "left_observe", None, raised=True)
        self.assertEqual(task.update.call_count, 2)
        with self.assertRaises(ValueError):
            validate(task, np.full((1, 15), np.nan), "carry", None)

    def test_release_waits_for_contact_and_seat(self):
        trial = Active(NS(mock=True), (0.0,) * 15, [])
        trial.player = Mock()
        trial.player.monitor.return_value = (trial.rest, trial.rest)
        trial.player.grip = None
        trial.move = Mock()
        with (
            patch("active.session.report"),
            self.assertRaisesRegex(RuntimeError, "grip"),
        ):
            trial.release({})
        trial.move.assert_not_called()
        trial.player.check_seat.assert_called_once()

    def test_rviz_rejects_old_plan_and_clears_on_hold(self):
        from map_viewer import active_trace

        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "events.log"
            item = {
                "event": "active_path",
                "capture_sha256": "one",
                "phase": "lift",
                "trace": [[0, 0, 0], [0, 0, 0.1]],
            }
            file.write_text(json.dumps(item) + "\n")
            self.assertEqual(active_trace(file, "one")[1], item["trace"])
            self.assertEqual(active_trace(file, "two")[1], [])
            with file.open("a") as stream:
                stream.write(json.dumps({"event": "active_obstruction_hold"}) + "\n")
            self.assertEqual(active_trace(file, "one")[1], [])
