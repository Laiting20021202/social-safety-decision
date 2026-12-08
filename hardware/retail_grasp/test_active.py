"""Tests for the attended mode. No device, network or running ROS graph is needed."""

import json
import subprocess
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from active.client import Planner, curve_samples
from active.prepare import check_plan
from active.session import Active, require_start
from active.vision import (
    WRIST,
    Cameras,
    candidate_views,
    check_time,
    foreground,
    visual_score,
)
from active.worker import checked_transfer, route, validate
from route import FINGER, JOINTS
from single.planner import D415_OBSERVER, IKResidual, Planning, pose
from taught import load_route
from tracking import ToolProgress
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

    def test_ik_miss_is_only_a_search_seed(self):
        task = self.task
        for mm, deg, recoverable in (
            (3.7, 2.4, True),
            (8.0, 5.0, True),
            (8.1, 2.4, False),
            (3.7, 5.1, False),
        ):
            with self.subTest(mm=mm, deg=deg):
                task.ik.side_effect = IKResidual(mm / 1000, np.deg2rad(deg))
                result = task.seating(np.zeros(7), np.eye(4), np.eye(4))
                self.assertEqual("recoverable_ik" in result, recoverable)
                self.assertNotIn("waypoints", result)
                self.assertIn("hold", result)

    def test_same_slot_is_refit_and_rechecked_before_fallback(self):
        task = self.task
        task.fit_angles = Mock(return_value=(0.21, -0.26))
        task.seating = Mock(
            side_effect=[
                {"hold": ["IK"], "recoverable_ik": {"mm": 3.7, "deg": 2.4}},
                {
                    "waypoints": [[0.0] * 7],
                    "tip_error_mm": 0.015,
                    "tip_error_deg": 0.01,
                },
            ]
        )
        verify = Mock(return_value={})
        out = task.transfer(verify_exit=verify)
        self.assertEqual(out["slot_m"], task.req["slots"][0])
        self.assertEqual(out["placement_adjustment"]["initial"]["mm"], 3.7)
        self.assertEqual(out["yaw_rad"], -0.26)
        self.assertEqual(
            [c.kwargs["steps"] for c in task.seating.call_args_list], [4, 8]
        )
        task.fit_angles.assert_called_once()
        verify.assert_called_once()

    def test_solved_seam_must_remain_over_observed_support(self):
        task = self.task
        task.req["active"] = True
        target = pose(np.eye(3), [0.2784, -0.1104, 0.23215])
        task.ik = lambda seed, frame: np.r_[frame[2, 3] - 0.23215, np.zeros(6)]
        task.fk = lambda side, q, link: pose(
            np.eye(3), [0.2804, -0.1104, 0.23215 + q[0]]
        )
        task.req["deck_cells"] = [c for c in task.req["deck_cells"] if c[0] != 30]
        self.assertTrue(
            task.supported_pose(target, set(map(tuple, task.req["deck_cells"])))
        )
        answer = task.seating(np.zeros(7), np.eye(4), target)
        self.assertIn("solved seam", answer["hold"][0])

    def test_transient_error_and_repeated_encoder_stamp_do_not_trigger_recovery(self):
        watch = ToolProgress("seat_on_shelf")

        def tip(x):
            return pose(np.eye(3), [x, 0, 0])

        for now, stamp, x in [
            (0.0, 1, 0.018),
            (0.15, 2, 0.014),
            (0.26, 2, 0.014),
            (0.35, 3, 0.009),
            (0.4, 4, 0.003),
        ]:
            self.assertFalse(watch.drifting(now, stamp, tip, x, 0.0))
        for now, stamp in [(0.6, 5), (0.74, 6), (0.96, 6)]:
            self.assertFalse(watch.drifting(now, stamp, tip, 0.012, 0.0))
        self.assertTrue(watch.drifting(1.0, 7, tip, 0.012, 0.0))

    def test_stop_refinement_preserves_seat_and_rolls_back_on_failure(self):
        goal = np.eye(4)
        trial = Active(
            NS(mock=True, tip=lambda q: np.eye(4), precision_frames={"seat": goal}),
            (0.0,) * 15,
            [],
        )
        trial.phase = "seat_on_shelf"
        trial.player = Mock(scene_resumes=0, trim=[0.02] * 14 + [0.0])
        trial.descent_steps = 2
        trial.player.settled.return_value = trial.rest
        trial.request = Mock()
        knots = [trial.rest, trial.rest]
        with patch("active.session.report"):
            self.assertIs(
                trial.correct_tracking(trial.rest, knots, ToolProgress(trial.phase)),
                knots,
            )
        trial.request.assert_not_called()
        trial.player.settled.side_effect = ValueError("collision")
        with self.assertRaisesRegex(ValueError, "collision"):
            trial.correct_tracking(trial.rest, knots, ToolProgress(trial.phase))
        self.assertIs(trial.node.precision_frames["seat"], goal)

    def test_persistent_tcp_offset_is_repaired_during_carry(self):
        from kinematics import tip_error
        from motion import Player
        from test_tracking import Plant

        start = np.r_[np.zeros(14), 0.012]
        plant = Plant(start, start * 0)
        plant.mock = False
        plant.stage = "bag1/carry_to_shelf"
        plant.tip = lambda q: pose(np.eye(3), [0.5 * q[7], 0.1 * q[8], 0])
        plant.precision_frames = {"pickup": np.eye(4)}
        plant.tip_error = lambda q, key: tip_error(
            plant.tip(q), plant.precision_frames[key]
        )
        pump = plant.pump

        def shifted(dt):
            if plant.clock.t > 0.8:
                plant.lag[7] = 0.042
            pump(dt)

        plant.pump = shifted
        trial = plant.active_control = Active(plant, tuple(start), [])
        trial.phase = "carry_to_shelf"
        trial.loaded = True
        trial.anchor = trial.rest

        def planning(op, **kwargs):
            if op == "validate":
                self.assertGreater(len(kwargs["points"]), 1)
                return {}
            self.assertEqual(op, "refine")
            return {"path": kwargs["path"]}

        trial.request = Mock(side_effect=planning)
        target = start.copy()
        target[8] = 0.49
        with (
            patch("motion.Heartbeat"),
            patch("motion.time.monotonic", side_effect=lambda: plant.clock.t),
            patch("motion.report"),
            patch("active.session.report") as logs,
        ):
            player = trial.player = Player(plant, trial.rest)
            player.taught = True
            player.follow([tuple(target)])
            actual = player.settled(tuple(target))
        events = [
            c.kwargs
            for c in logs.call_args_list
            if c.args[0] == "active_tracking_recovered"
        ]
        self.assertEqual(len(events), 1)
        self.assertGreater(events[0]["trigger_mm"], 14)
        self.assertLessEqual(events[0]["brake_error_mm"], 7)
        self.assertLessEqual(tip_error(plant.tip(actual), plant.tip(target))[0], 0.007)
        ops = [call.args[0] for call in trial.request.call_args_list]
        self.assertIn("refine", ops)
        self.assertEqual(ops[-1], "validate")
        self.assertEqual(player.trim[-1], 0.0)
        print(
            "Injected carry offset (mm)",
            21,
            "trigger and correction",
            events[0],
            "validation calls",
            ops.count("validate"),
        )

    def test_compensation_rechecks_both_arms_and_restores_the_scene(self):
        from single.planner import NAMES

        task = Planning.__new__(Planning)
        task.q = dict.fromkeys(NAMES, 0.0)
        saved = task.q
        task.limits = np.tile([-1.0, 1.0], (16, 1))
        task.command_trim = np.r_[0.03, np.zeros(6), -0.02, np.zeros(6)]
        seen = []

        def valid(side, q, bag, finger):
            seen.append((q[0], task.q[NAMES[7]]))
            return len(seen) == 1

        task.valid_state = valid
        self.assertFalse(task.valid("right", np.zeros(7)))
        self.assertEqual(seen, [(0.0, 0.0), (0.03, -0.02)])
        self.assertIs(task.q, saved)
        self.assertEqual(saved, dict.fromkeys(NAMES, 0.0))

    def test_transfer_rejects_invalid_trim_and_does_not_leak_previous_bias(self):
        task = self.task
        cmd = {"op": "transfer", "rest": [0.0] * 15, "q": [0.0] * 15}
        for vector in [[0.0] * 13, [0.106] * 14, [np.nan] * 14]:
            with self.assertRaisesRegex(ValueError, "invalid joint compensation"):
                route(task, {**cmd, "trim": vector})

        def check(task, rest, start, *, bag):
            np.testing.assert_allclose(
                task.command_trim, np.r_[np.zeros(7), 0.01, np.zeros(6)]
            )
            raise ValueError("no supported exit")

        with (
            patch("active.worker.checked_transfer", side_effect=check),
            self.assertRaisesRegex(ValueError, "no supported exit"),
        ):
            route(task, {**cmd, "trim": [0.01] + [0.0] * 13})
        self.assertIsNone(task.command_trim)

    def test_replanning_replaces_release_and_exit_and_has_a_retry_limit(self):
        from active.session import ReplanPlacement

        trial = Active(NS(mock=True), (0.0,) * 15, [])

        def plan(v):
            path = [[0.0] * 7, [v] * 7]
            return {
                "carry": path,
                "approach": path,
                "final_descent": {"waypoints": path},
                "withdraw": path,
            }

        old, new = plan(0.1), plan(0.2)
        trial.transfer = Mock(return_value=new)
        trial.move = Mock(side_effect=[ReplanPlacement(), None, None])
        with patch("active.session.report"):
            self.assertIs(trial.carry_and_seat(old), new)
            self.assertEqual(trial.move.call_args.args[2][-1], [0.2] * 7)
            trial.move.side_effect = ReplanPlacement
            with self.assertRaisesRegex(RuntimeError, "did not stabilize"):
                trial.carry_and_seat(old)
        self.assertEqual(trial.transfer.call_count, 3)
        self.assertIsNone(trial.descent_steps)


class ActiveRecoveryTests(unittest.TestCase):
    def setUp(self):
        node = NS(mock=False, limits=[(-3.0, 3.0)] * 15, pump=Mock())
        self.trial = trial = Active(node, (0.0,) * 15, [])
        trial.anchor = trial.rest
        trial.player = Mock(scene_resumes=0)
        trial.player.monitor.return_value = (trial.rest, trial.rest)
        report = patch("active.session.report")
        self.events = report.start()
        self.addCleanup(report.stop)

    def views(self, scores):
        t = self.trial
        t.vision = Mock(require_wrist=False)
        t.vision.quality.side_effect = scores

        def direct(op, *, side, goal):
            self.assertEqual((op, side), ("connect", "left"))
            return {"strategy": "DIRECT", "path": [t.anchor[:7], goal]}

        def move(phase, side, path):
            self.assertEqual((phase, side), ("left_aim", "left"))
            t.anchor = tuple(path[-1]) + t.anchor[7:]

        t.request = Mock(side_effect=direct)
        t.move = Mock(side_effect=move)
        return t.seek(np.zeros(7))

    def test_failed_confirmation_changes_view_before_retry(self):
        t = self.trial
        self.assertTrue(self.views([0.878, 0.0, 0.82, 0.8]))
        self.assertTrue(t.vision.require_wrist)
        t.move.assert_called_once()
        self.assertEqual(t.selected, (0.0,) * 5 + (0.16, 0.0))
        self.assertEqual(
            [
                (c.kwargs["index"], c.kwargs["check"])
                for c in self.events.call_args_list
                if c.args[0] == "wrist_view_score"
            ],
            [(0, "scan"), (0, "confirm"), (1, "scan"), (1, "confirm")],
        )

    def test_one_high_score_cannot_confirm_the_wrist_view(self):
        self.assertFalse(self.views([0.878, 0.0] + [0.0] * 6))
        self.assertIsNone(self.trial.selected)
        self.assertFalse(self.trial.vision.require_wrist)
        self.assertEqual(self.trial.move.call_count, 6)

    def test_weaker_view_is_reconfirmed_when_best_one_fails(self):
        self.assertTrue(self.views([0.58, 0.64] + [0.0] * 5 + [0.2, 0.55]))
        self.assertEqual(self.trial.selected, (0.0,) * 7)
        self.assertEqual(self.trial.vision.quality.call_count, 9)

    def test_restarted_scoring_requires_three_distinct_post_resume_frames(self):
        camera = Cameras.__new__(Cameras)
        camera.frames, camera.errors, camera.folder = {}, {}, Path(".")
        weights = iter([0.95, 0.12, 0.24, 0.1])

        def submit(*args):
            future = Mock()
            future.done.return_value = True
            future.result.return_value = {"score": next(weights)}
            return future

        camera.pool = NS(submit=submit)
        p = self.trial.player
        stamps = iter([1, 2, 3, 3, 4, 5])

        def update(_):
            stamp = next(stamps)
            if stamp == 2:
                p.scene_resumes += 1
            camera.frames[WRIST] = (stamp, None)

        p.wait.side_effect = update
        with (
            patch(
                "active.vision.time",
                NS(
                    time_ns=lambda: camera.frames.get(WRIST, (0,))[0],
                    monotonic=lambda: 0.0,
                ),
            ),
            patch("native.report") as report,
        ):
            self.assertEqual(camera.quality(p), 0.12)
        self.assertEqual(
            [f["stamp_ns"] for f in report.call_args.kwargs["frames"]], [3, 4, 5]
        )

    def test_resume_discards_old_success_or_rejection_and_remeasures(self):
        t = self.trial
        p = t.player
        changed = (0.12,) * 14 + (0.01,)
        for rejected in (False, True):
            with self.subTest(rejected=rejected):
                p.scene_resumes = 0

                def resume_once():
                    p.scene_resumes += 1
                    return (changed, ())

                readings = iter(
                    [lambda: (t.rest, ()), resume_once, lambda: (changed, ())]
                )
                p.monitor.side_effect = lambda readings=readings: next(readings)()

                def request(cmd, poll, rejected=rejected):
                    if not p.scene_resumes:
                        self.assertEqual(cmd["q"], list(t.rest))
                        self.assertTrue(poll())
                        if rejected:
                            raise ValueError("old scene")
                        return {"state_checks": 1, "path": ["stale"]}
                    self.assertEqual(cmd["q"], list(changed))
                    return {"state_checks": 2, "path": ["new"]}

                t.planner = Mock()
                t.planner.request.side_effect = request
                self.assertEqual(t.request("pickup")["path"], ["new"])
                self.assertEqual(t.planner.request.call_count, 2)

    def test_interrupted_validation_never_publishes_old_path(self):
        t = self.trial
        t.capture = "old"
        t.phase = "right_approach"

        def request(cmd, poll):
            t.player.scene_resumes += 1
            return {"state_checks": 1}

        t.planner = NS(request=request)
        end = (0.05,) * 14 + (0.01,)
        self.assertFalse(t.validate(Profile(t.rest, [end])))
        self.assertEqual(
            [c.args[0] for c in self.events.call_args_list], ["active_plan_discarded"]
        )
        for phase in ("right_approach", "lift", "seat_on_shelf", "withdraw_from_shelf"):
            t.phase = phase
            self.assertEqual(t.resume([t.rest, end]), [t.rest, end])

    def test_planning_timer_excludes_confirmed_hold_and_checks_ids(self):
        worker = Mock(
            stdin=StringIO(),
            stdout=StringIO(
                'ANSWER {"request_id":1,"state_checks":7}\nANSWER {"request_id":1,"state_checks":9}\n'
            ),
        )
        worker.poll.return_value = None
        server = Mock()
        server.poll.return_value = None
        planner = Planner(server, worker)
        clock = NS(t=0.0)

        def poll():
            if not clock.t:
                clock.t = 53.0
                return True

        ready = ([worker.stdout], [], [])
        with (
            patch("active.client.time", NS(monotonic=lambda: clock.t)),
            patch(
                "active.client.select.select", side_effect=[([], [], []), ready, ready]
            ),
        ):
            self.assertEqual(
                planner.request({"op": "validate"}, poll), {"state_checks": 7}
            )
            with self.assertRaisesRegex(RuntimeError, "match request"):
                planner.request({"op": "validate"}, poll)
        self.assertEqual(
            [json.loads(s)["request_id"] for s in worker.stdin.getvalue().splitlines()],
            [1, 2],
        )

    def test_resume_during_place_requires_a_fresh_operator_code(self):
        t = self.trial
        t.node.tip_error = Mock(return_value=(0.0, 0.0))
        p = t.player
        p.grip = NS(hold=0.006, lost=None)

        def answer(_):
            if not p.scene_resumes:
                p.lease.place = b"PLACE-ABCD"
                p.scene_resumes += 1
            else:
                self.assertIsNone(p.lease.place)
                p.lease.place = b"PLACE-EF12"

        p.wait.side_effect = answer
        t.move = Mock(return_value=(*t.rest[:-1], 0.028))
        with (
            patch("active.session.secrets.token_hex", side_effect=["abcd", "ef12"]),
            patch("builtins.print"),
        ):
            t.release({})
        self.assertEqual(p.wait.call_count, 2)
        self.assertEqual(p.check_seat.call_count, 2)
        t.move.assert_called_once()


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

    def test_bad_view_budget_does_not_move_the_right_arm_during_search(self):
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
        self.assertEqual(answer["strategy"], "REFINED")
        self.assertEqual(answer["path"], [start.tolist(), via.tolist(), goal.tolist()])
        self.assertEqual(answer["repaired_spans"], [])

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
