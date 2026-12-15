"""Offline in-hand registration, assisted feed, visibility and replanning tests."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

from active.pouch import (
    HALF_THICKNESS,
    HeldPrint,
    consensus,
    corrected_grasp,
    fit_print,
    print_scale,
)
from active.session import Active
from active.vision import Cameras
from active.worker import grasp_transform, route
from single.planner import Planning

WIDTH, LENGTH = 0.15, 0.20


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        # Camera looks at the -x face. Bag +y points to image left and +z up.
        self.camera = np.array(
            [
                [0.0, -1.0, 0.0, 0.025],
                [0.0, 0.0, -1.0, 0.015],
                [1.0, 0.0, 0.0, 0.45],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        self.K = np.array([[455.0, 0.0, 320.0], [0.0, 455.0, 180.0], [0.0, 0.0, 1.0]])
        self.target = [0.004, -0.002, 0.018]

    def pixels(self, yz, delta):
        points = np.column_stack(
            [np.full(len(yz), -HALF_THICKNESS), yz, np.ones(len(yz))]
        )
        xyz = corrected_grasp(self.camera, delta) @ points.T
        xyz = self.K @ xyz[:3]
        return (xyz[:2] / xyz[2]).T

    def test_held_label_changes_only_after_a_new_print_measurement(self):
        show = Mock()
        vision = NS(project=NS(nominal=np.eye(4)), held_pouch=Mock(side_effect=[None, self.target, None]))
        task = NS(stage=Mock(), phase="inspect_pouch", grasp_test=True, vision=vision,
                  node=NS(mock=False, show_grip=show), pouch_adjustment=None, metric=None,
                  auto_shelf=None, player=NS(scene_resumes=0, grip=NS(hold=.006, lost=None),
                                            monitor=lambda: (np.zeros(15), np.zeros(15))))
        with patch("active.session.report"):
            Active.register_pouch(task)
            show.assert_not_called()
            Active.register_pouch(task)
            self.assertTrue(show.call_args.kwargs["rgb_corrected"])
            np.testing.assert_allclose(show.call_args.args[0], corrected_grasp(np.eye(4), self.target, jaw_plane=True))
            Active.register_pouch(task)
            show.assert_called_once()

    def test_reject_partial_print_and_ignore_outliers(self):
        yz = np.mgrid[-0.05:0.05:7j, -0.08:0.08:7j].reshape(2, -1).T
        pixels = self.pixels(yz, self.target)
        pixels[::5] += 14.0
        sample = fit_print(yz, pixels, self.camera, self.K)
        np.testing.assert_allclose(sample["adjustment"], self.target, atol=1e-5)
        mask = yz[:, 1] > 0.0
        with self.assertRaisesRegex(ValueError, "both ends"):
            fit_print(yz[mask], pixels[mask], self.camera, self.K)

    def test_changed_held_print_against_identical_stationary_artwork(self):
        # Generate a textured test card. No private photograph or live stream required.
        rng = np.random.default_rng(13)
        tiles = rng.integers(0, 2, (85, 85), dtype=np.uint8) * 255
        photo = cv2.cvtColor(
            cv2.resize(tiles, (340, 340), interpolation=cv2.INTER_NEAREST),
            cv2.COLOR_GRAY2BGR,
        )
        src = (
            np.array(
                [[0.198, 0.039], [0.808, 0.039], [0.808, 0.962], [0.198, 0.962]], "f4"
            )
            * 340
        )
        yz = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [WIDTH / 2, LENGTH / 2]

        def render(offset):
            dst = self.pixels(yz, offset).astype("f4")
            return cv2.warpPerspective(
                photo, cv2.getPerspectiveTransform(src, dst), (640, 360)
            )

        background = render([0.0, 0.0, 0.0])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "card.png"
            self.assertTrue(cv2.imwrite(str(path), photo))
            corners = self.pixels(yz, [0.0, 0.0, 0.0]).astype("f4")
            depth = np.full(background.shape[:2], self.camera[2, 3] - HALF_THICKNESS)
            scale = print_scale((background, depth, self.K), corners, path)
            np.testing.assert_allclose(scale, [WIDTH, LENGTH], atol=0.002)
            with self.assertRaisesRegex(ValueError, "t0 reference"):
                print_scale((background, depth * 0, self.K), corners, path)
            tracker = HeldPrint(
                path,
                background,
                {
                    "K": self.K,
                    "base_from_chest": np.eye(4),
                    "print_scale_m": [WIDTH, LENGTH],
                },
            )
        with self.assertRaises(ValueError):
            tracker.measure(background, self.camera)
        current = render(self.target)
        current[175:211, 240:415] = 64
        sample = tracker.measure(current, self.camera)
        np.testing.assert_allclose(sample["adjustment"], self.target, atol=0.0035)

    def test_corrections_are_local_and_bounded(self):
        measured = corrected_grasp(self.camera, self.target)
        np.testing.assert_allclose(
            (np.linalg.inv(self.camera) @ measured)[:3, 3], [0.0, 0.004, -0.002]
        )
        for bad in (
            [0.013, 0, 0],
            [0.009, 0.009, 0],
            [0.0, 0.0, 0.1],
            [0.0, np.nan, 0.0],
            [0.0, 0.0],
        ):
            with self.assertRaises(ValueError):
                corrected_grasp(self.camera, bad)

    def test_one_missing_print_never_counts_as_an_observation(self):
        from active.pouch import PrintWindow

        for delay, drift, count in ((100, 0., 1), (200, 0., 1), (100, .006, 1), (60, 0., 2)):
            win = PrintWindow()
            q = np.zeros(15)
            match = dict(adjustment=self.target)
            for i, sample in enumerate([match, match] + [None] * count):
                self.assertIsNone(win.observe(i * delay * 1_000_000, q, sample))
            result = win.observe((i + 1) * delay * 1_000_000, q + drift, match)
            self.assertEqual(result, self.target if (delay, drift, count) == (100, 0., 1) else None)

    def test_require_consistent_unique_observations(self):
        data = [{"stamp_ns": i, "adjustment": self.target} for i in range(3)]
        self.assertEqual(consensus(data), self.target)
        for bad in (
            data[:2],
            data + [data[-1]],
            [*data[:2], {"stamp_ns": 2, "adjustment": [-0.004, 0.0, 0.0]}],
        ):
            with self.assertRaises(ValueError):
                consensus(bad)

    def test_worker_uses_identical_grasp_for_new_plan_and_spline_validation(self):
        task = Planning.__new__(Planning)
        task.q = {}
        task.transfer = Mock(return_value={"final_descent": {"waypoints": [[]]}})
        cmd = {"q": [0.0] * 15, "rest": [0.0] * 15, "pouch_adjustment": self.target}
        route(task, dict(cmd, op="transfer"))
        expected = corrected_grasp(grasp_transform(task.record()), self.target)
        np.testing.assert_allclose(
            task.transfer.call_args.kwargs["tip_from_bag"], expected
        )
        with patch("active.worker.validate") as validate:
            route(
                task,
                dict(
                    cmd,
                    op="validate",
                    phase="seat_on_shelf",
                    points=[cmd["q"]],
                    raised=False,
                    loaded=True,
                ),
            )
        np.testing.assert_allclose(validate.call_args.args[3], expected)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.t = t = Active(NS(mock=False), (0.0,) * 15, [])
        t.anchor = t.rest
        t.vision = Mock(
            require_wrist=False, watch_wrist=False, project=NS(nominal=np.eye(4))
        )
        t.player = Mock(
            scene_resumes=0, grip=NS(hold=0.005, lost=None), trim=[0.0] * 15
        )
        t.player.monitor.return_value = (t.rest, t.rest)
        report = patch("active.session.report")
        self.events = report.start()
        self.addCleanup(report.stop)

    @patch("active.shelf_stop.check_reference")
    def test_open_gripper_withdraws_and_returns_without_planning_a_second_push(self, _):
        t = self.t
        t.grasp_test = t.shelf_stop = True
        t.node.hand_guard = None
        t.node.tip = Mock(return_value=np.eye(4))
        t.node.current_pouch_track = Mock(return_value=None)
        t.vision.project.bag = np.eye(4)
        t.vision.project.bag[0, 3] = .35
        t.pickup = {name: NS(targets=[t.rest]) for name in ("right_approach", "lift")}
        t.check_closure = t.stage = Mock()
        t.player.close_at_pickup.return_value = .009
        t.placement_camera = Mock()
        t.transfer = Mock(return_value={"carry": []})
        t.refine_carry = Mock(return_value=[])
        t.carry_and_seat = Mock(return_value={})
        t.press = Mock(return_value={"withdraw": [t.rest[7:14], t.rest[7:14]]})
        path = [t.rest[:7], t.rest[:7]]
        placed = [[.33, -.08, .11], [.37, .08, .31]]
        operations = Mock()
        t.move, t.release, t.request = operations.move, operations.release, operations.request
        t.request.side_effect = [{"entry": path}, {"placed": placed, "return_paths": {"right": path, "left": path}}]
        t.pick_and_place(None)
        self.assertEqual([(call[0], call.args[0] if call[0] != "release" else None)
                          for call in operations.mock_calls[-5:]], [
            ("release", None), ("move", "withdraw_from_shelf"), ("request", "finish_seam"),
            ("move", "return_wrist"), ("move", "natural_rest")])
        t.request.assert_called_with("finish_seam", frame=t.vision.project.bag.tolist(), rest=t.rest)
        t.placement_camera.assert_called_once()
        np.testing.assert_array_equal(t.vision.released, placed)

    def test_rejected_return_replans_to_the_original_rest_from_feedback(self):
        t = self.t
        t.grasp_test = True
        rest = (0.,) * 7
        old_knot = (.1,) * 7
        new_knot = (.4,) * 7
        t.move = Mock(side_effect=[ValueError("return_wrist collision: finger/price_rail"), None])
        t.request = Mock(return_value={"path": [(0.2,) * 7, new_knot, rest]})

        t.move_return("return_wrist", "right", [old_knot, rest], .028)

        t.request.assert_called_once_with("connect", side="right", goal=list(rest), replan=True, return_replan=True)
        self.assertEqual(t.move.call_args_list[0].args, ("return_wrist", "right", [rest], .028))
        t.move.assert_called_with("return_wrist", "right", [new_knot, rest], .028)

    def test_failed_return_replan_preserves_the_next_collision(self):
        t = self.t
        t.grasp_test = True
        rest = (0.,) * 7
        error = "natural_rest collision: adjacent_hooks/wrist_camera"
        t.move = Mock(side_effect=ValueError(error))
        t.request = Mock(return_value={"path": [(.2,) * 7, rest]})

        with self.assertRaisesRegex(ValueError, "adjacent_hooks"):
            t.move_return("natural_rest", "left", [(.1,) * 7, rest])
        self.assertEqual(t.move.call_count, 2)
        t.request.assert_called_once_with("connect", side="left", goal=list(rest), replan=True, return_replan=True)

    def test_shelf_contact_selects_higher_crossing_and_keeps_it_after_registration(self):
        t = self.t
        t.grasp_test = t.loaded = True
        raised = {"raised_crossing": {"rise_m": .010}, "final_descent": {"modeled_gap_mm": 4.}}
        t.request = Mock(side_effect=[ValueError("descent collision shelf/carried_pouch"),
                                      ValueError("no supported transfer: IK"), raised, raised])
        self.assertIs(t.transfer(preview=True), raised)
        self.assertIs(t.transfer(), raised)
        self.assertEqual([c.kwargs.get("rise_m", 0.) for c in t.request.call_args_list], [0., .005, .010, .010])
        self.assertEqual(t.player.grip.hold, .005)
        self.assertFalse(t.request.call_args.kwargs["preview"])

    def test_unreachable_crossings_keep_grip_and_service_feedback_until_one_is_clear(self):
        t = self.t
        t.grasp_test = t.loaded = True
        t.placement_rise = .03
        raised = {"raised_crossing": {"rise_m": .05}, "final_descent": {"modeled_gap_mm": 4.}}
        t.request = Mock(side_effect=[ValueError("raised carry collision carried_pouch/shelf"),
                                      ValueError("no supported transfer: IK"), raised])
        self.assertIs(t.transfer(higher=True), raised)
        self.assertEqual([c.kwargs["rise_m"] for c in t.request.call_args_list], [.05, .07, .05])
        t.player.wait.assert_called_once()
        self.assertEqual(t.player.grip.hold, .005)
        t.request = Mock(side_effect=ValueError("invalid joint compensation"))
        with self.assertRaisesRegex(ValueError, "invalid joint compensation"):
            t.transfer()

    def test_standoff_resets_carry_bias_for_reference_landing(self):
        t = self.t
        t.grasp_test = t.loaded = True
        t.placement_rise = .03
        t.player.trim[8] = .049
        plan = dict(carry=[[0.]*7, [.1]*7], approach=[[.1]*7, [.04]*7],
                    raised_crossing={"rise_m": .03}, final_descent={"waypoints": [[.04]*7, [.03]*7]})
        t.move = Mock()

        def reference_landing(reference):
            self.assertEqual(t.player.trim[7:14], [0.]*7)
            return reference

        t.reference_landing = reference_landing
        self.assertIs(t.carry_and_seat(plan), plan)
        self.assertEqual(t.move.call_args.args[2], plan["approach"] + [[.03]*7])

    def test_profile_collision_replans_gripped_and_seats_without_a_visual_wait(self):
        t = self.t
        t.grasp_test = t.loaded = True
        t.registered_epoch = 0
        t.player.trim[7] = .047
        old = dict(carry=[[0.]*7, [.1]*7], approach=[[.1]*7, [.04]*7],
                   final_descent={"waypoints": [[.04]*7, [.03]*7]})
        new = {**old, "raised_crossing": {"rise_m": .03}, "approach": [[.2]*7, [.15]*7, [.04]*7]}
        seen = []

        def move(phase, side, path, **opts):
            t.phase = phase
            seen.append((phase, path, t.player.trim[7]))
            if phase == "seat_on_shelf" and len(seen) == 2:
                raise ValueError("seat_on_shelf collision: shelf/carried_pouch")

        t.move = move
        t.transfer = Mock(return_value=new)
        t.reference_landing = Mock(side_effect=lambda reference: reference)
        t.measured_placement = Mock()
        self.assertIs(t.carry_and_seat(old), new)
        t.transfer.assert_called_once_with(higher=True)
        t.measured_placement.assert_not_called()
        self.assertEqual(seen[-1], ("seat_on_shelf", new["approach"] + [[.03]*7], 0.))
        self.assertEqual(t.player.grip.hold, .005)

    def test_wrist_search_exhaustion_uses_taught_feed(self):
        t = self.t
        t.vision.quality.return_value = 0.0
        t.request = Mock(side_effect=ValueError("blocked"))
        t.pick_and_place = Mock()
        t.observe_then_pick(np.zeros(7))
        self.assertEqual(t.request.call_count, 6)
        self.assertTrue(t.vision.watch_wrist)
        self.assertFalse(t.vision.require_wrist)
        t.pick_and_place.assert_called_once()

    def test_move_observer_and_replace_previews_when_carry_blocks_chest(self):
        t = self.t
        t.request = Mock(side_effect=["old pickup", "new pickup"])
        t.transfer = Mock(side_effect=["old plan", "new plan"])
        t.vision.carry_coverage.side_effect = [0.79, 0.65, 0.64, 0.66]
        t.vision.quality.side_effect = [0.0, 0.82]
        t.aim = Mock(return_value=True)
        self.assertEqual(t.prepare_pickup(np.zeros(7)), ("new pickup", "new plan"))
        self.assertAlmostEqual(t.aim.call_args.args[1][1], -0.16)
        self.assertTrue(t.vision.watch_wrist)
        self.assertTrue(t.vision.require_wrist)
        self.assertEqual(t.aim.call_count, 2)
        self.assertAlmostEqual(t.aim.call_args.args[1][5], 0.16)
        t.vision.carry_coverage.side_effect = None
        t.vision.carry_coverage.return_value = 0.79
        t.request.side_effect = None
        t.transfer.side_effect = None
        with self.assertRaisesRegex(ValueError, "chest coverage"):
            t.prepare_pickup(np.zeros(7))

    def test_projection_includes_previous_mask_and_rechecks_inputs(self):
        t = self.t
        cam = Cameras.__new__(Cameras)
        cam.initial = np.zeros((10, 10), dtype="u1")
        cam.project = Mock()
        cam.project.mask.side_effect = [
            np.zeros_like(cam.initial),
            np.ones_like(cam.initial),
            np.zeros_like(cam.initial),
            np.zeros_like(cam.initial),
        ]
        a = [0.0] * 7
        path = {
            "carry": [a, a],
            "approach": [a, a],
            "final_descent": {"waypoints": [a]},
        }
        self.assertEqual(cam.carry_coverage(a, path, t.player), 1.0)
        self.assertTrue(
            all(x.kwargs["carrying"] for x in cam.project.mask.call_args_list)
        )

    def test_unresolved_measurement_requires_reobservation_before_motion(self):
        t = self.t
        t.vision.held_pouch.side_effect = [None, [0.003, 0.0, 0.01]]

        def resume(*args, retry_print):
            self.assertTrue(retry_print)
            t.move.assert_not_called()
            t.transfer.assert_not_called()
            t.player.scene_resumes += 1

        t.checkpoint = Mock(side_effect=resume)
        t.transfer = Mock(return_value={"carry": [[0.0] * 7, [0.1] * 7]})
        t.move = Mock()
        t.measured_placement()
        t.checkpoint.assert_called_once()
        t.transfer.assert_called_once()
        t.move.assert_called_once()
        self.assertEqual(t.registered_epoch, 1)
        self.assertAlmostEqual(t.vision.project.bag[1, 3], 0.003)

    def test_resume_during_registration_plan_reacquires_before_using_a_new_exit(self):
        t = self.t
        t.vision.held_pouch.side_effect = [[0.003, 0.0, 0.0], [-0.003, 0.0, 0.0]]

        def solve():
            if not t.player.scene_resumes:
                t.player.scene_resumes += 1
                return {"carry": [[0.0] * 7, [0.9] * 7], "withdraw": "old"}
            return {"carry": [[0.0] * 7, [0.1] * 7], "withdraw": "new"}

        t.transfer = Mock(side_effect=solve)
        t.move = Mock()
        self.assertEqual(t.measured_placement()["withdraw"], "new")
        self.assertEqual(t.vision.held_pouch.call_count, 2)
        t.move.assert_called_once_with("carry_to_shelf", "right", [[0.1] * 7])
        self.assertEqual(t.pouch_adjustment, [-0.003, 0.0, 0.0])

    def test_chest_scoring_uses_new_frames_and_discards_interrupted_burst(self):
        from active.vision import CHEST
        from route import SHELF

        t = self.t
        p = t.player
        cam = Cameras.__new__(Cameras)
        cam.node = NS(
            model=NS(
                frames=lambda _: {
                    "openarm_body_link0": np.eye(4),
                    SHELF["tip_link"]: np.eye(4),
                }
            )
        )
        cam.project = t.vision.project
        cam.project.lf = 0.0
        cam.frames = {}
        stamp = 0

        def pump(_):
            nonlocal stamp
            stamp += 1
            p.last_stamp = stamp
            cam.frames[CHEST] = (stamp, None)
            if stamp == 2:
                p.scene_resumes += 1

        p.wait.side_effect = pump

        def score(*_):
            f = Mock()
            f.done.return_value = True
            f.result.return_value = {"adjustment": [0.001 * stamp, 0.0, 0.0]}
            return f

        cam.pool = NS(submit=score)
        with (
            patch(
                "active.vision.time", NS(time_ns=lambda: stamp, monotonic=lambda: 0.0)
            ),
            patch("native.report"),
        ):
            self.assertIsNone(cam.held_pouch(p))
            self.assertEqual(cam.held_pouch(p), [0.004, 0.0, 0.0])
        self.assertEqual(stamp, 5)

    def test_full_placement_uses_new_descent_and_new_withdrawal(self):
        t = self.t
        t.loaded = True

        def plan(x):
            path = [[0.0] * 7, [x] * 7]
            return {
                "carry": path,
                "approach": path,
                "final_descent": {"waypoints": path},
                "withdraw": path,
            }

        old = plan(0.1)
        new = plan(0.2)
        t.vision.held_pouch.return_value = [0.003, 0.0, 0.01]
        t.transfer = Mock(return_value=new)
        t.move = Mock()
        selected = t.carry_and_seat(old)
        self.assertIs(selected, new)
        self.assertEqual(
            [c.args[0] for c in t.move.call_args_list],
            ["carry_to_shelf", "carry_to_shelf", "seat_on_shelf"],
        )
        self.assertEqual(t.move.call_args.args[2], [[0.2] * 7, [0.2] * 7])
        self.assertEqual(selected["withdraw"][-1], [0.2] * 7)

    def test_failed_grip_never_reaches_correction(self):
        t = self.t
        t.player.grip = None
        with self.assertRaisesRegex(RuntimeError, "verified grip"):
            t.measured_placement()
        t.vision.held_pouch.assert_not_called()
