"""Fail closed on uncertain RGB motion and exercise automatic observation recovery."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

from active.background import chest_change
from active.obstacle import ObservationWindow, Region, pouch_check, volumes
from active.review import summarize
from active.session import Active
from active.vision import CHEST, WRIST, Cameras
from active.worker import route


def scene():
    # Distributed corners for motion consensus, a plain wall and a sharp shelf edge.
    rng = np.random.default_rng(389)
    ref = cv2.GaussianBlur(rng.integers(40, 160, (180, 320, 3), "u1"), (5, 5), 0)
    ref[40:133, 80:176] = 80
    ref[10:18, 215:275] = 245
    ref[18:35, 215:275] = 30
    return cv2.GaussianBlur(ref, (5, 5), 0)


def shift(ref, amount):
    return cv2.warpAffine(
        ref,
        np.array([[1.0, 0, 0], [0, 1, amount]]),
        (320, 180),
        borderMode=cv2.BORDER_REPLICATE,
    )


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.ref = scene()
        self.mask = np.zeros((180, 320), "u1")

    def test_move_reference_only_for_small_correlated_camera_shift(self):
        ref = self.ref.copy()
        frame = shift(ref, -1.2)
        original = frame.copy()
        result, fit = chest_change(ref, frame, self.mask)
        self.assertGreaterEqual(fit["raw_px"], 60)
        self.assertTrue(fit["corrected"])
        self.assertLess(result[0], 60)
        np.testing.assert_array_equal(self.ref, ref)
        np.testing.assert_array_equal(frame, original)

    def test_new_intrusion_detected_in_first_frame_and_never_learned_away(self):
        for shape in [(20, 3), (12, 5), (20, 25), (60, 65)]:
            im = shift(self.ref, -1.2)
            w, h = shape
            im[60 : 60 + h, 100 : 100 + w] = 160
            for _ in range(4):
                (area, _, _), info = chest_change(self.ref, im, self.mask)
                self.assertGreaterEqual(area, 60)
                self.assertFalse(info["corrected"])

    def test_small_camera_roll_does_not_absorb_a_new_foreground_object(self):
        transform = cv2.getRotationMatrix2D((160, 90), .65, 1.)
        image = cv2.warpAffine(self.ref, transform, (320, 180), borderMode=cv2.BORDER_REPLICATE)
        _, fit = chest_change(self.ref, image, self.mask)
        self.assertTrue(fit["corrected"])
        self.assertAlmostEqual(fit["roll_deg"], -.65, delta=.04)
        image[85:105, 105:135] = 200
        (area, _, _), fit = chest_change(self.ref, image, self.mask)
        self.assertGreaterEqual(area, 60)
        self.assertFalse(fit["corrected"])

    def test_local_change_large_or_ambiguous_motion_cannot_clear(self):
        local = self.ref.copy()
        local[:40, 200:295] = shift(self.ref, -1.2)[:40, 200:295]
        for im in (local, shift(self.ref, -3), self.ref // 2):
            result, fit = chest_change(self.ref, im, self.mask)
            self.assertGreaterEqual(result[0], 60)
            self.assertFalse(fit["corrected"])
        with patch(
            "active.background.cv2.calcOpticalFlowPyrLK",
            side_effect=cv2.error("tracker"),
        ):
            result, fit = chest_change(self.ref, shift(self.ref, -1.2), self.mask)
            self.assertGreaterEqual(result[0], 60)
            self.assertTrue(fit["fit_error"])


def region(x=135, y=60, w=16, h=10, *, second=False, occluded=False):
    mask = np.zeros((180, 320), "u1")
    image = np.zeros((180, 320, 3), "u1")
    pixels = mask.copy()
    pixels[y : y + h, x : x + w] = 1
    image[y : y + h, x : x + w] = 180
    if second:
        pixels[130:150, 200:215] = 1
    if occluded:
        mask[y, x - 5] = 1
    return Region.observe(
        (
            {"bbox_xywh": [x, y, w, h], "area_px": w * h},
            [None, image, None, mask, pixels],
        )
    )


class ObstacleTests(unittest.TestCase):
    def test_review_separates_proposed_and_validated_bypasses(self):
        def event(name, **fields):
            return json.dumps(dict(event=name, phase="return_wrist", **fields)) + "\n"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log = root / "events.log"
            plan = (
                event("active_obstruction_hold")
                + event("active_obstacle_replan")
                + event("active_resume", strategy="REPLAN")
            )
            log.write_text(plan)
            self.assertNotIn("resumed", summarize(root)["observation_holds"][0])
            log.write_text(plan + event("active_plan", op="validate", checks=801))
            hold = summarize(root)["observation_holds"][0]
            self.assertTrue(hold["resumed"])
            self.assertEqual(hold["validated_checks"], 801)
            self.assertEqual(hold["recovery"], "obstacle")
            self.assertFalse(summarize(root)["cycle_complete"])

    def test_edges_self_occlusion_and_disjoint_changes_wait(self):
        self.assertIsNone(region(x=4))
        self.assertIsNone(region(h=3, w=25))
        self.assertIsNone(region(occluded=True))
        self.assertIsNone(region(second=True))
        self.assertIsNone(region(w=90, h=88))
        self.assertFalse(region().matches(region(x=140)))
        self.assertTrue(region().matches(region()))

    def test_frozen_frame_or_change_cannot_complete_window(self):
        interval = 100_000_000
        roi = region()
        win = ObservationWindow()
        for i in range(20):
            self.assertFalse(win.add((interval * i, 0), roi))
        for i in range(10):
            self.assertFalse(win.add((interval * i, interval * i), roi))
        self.assertFalse(win.add((10 * interval, 10 * interval), region(x=148)))
        for i in range(11, 21):
            ready = win.add((interval * i, interval * i), region(x=148))
        self.assertTrue(ready)
        self.assertFalse(win.add(None, None))
        self.assertEqual(win.count, 0)

    def test_boxes_enclose_rays_not_a_guessed_depth(self):
        tf = np.eye(4)
        tf[:3, :3] = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
        tf[:3, 3] = [0.05, 0.01, 0.52]
        chest = {
            "K": [[460.0, 0.0, 320.0], [0.0, 460.0, 180.0], [0.0, 0.0, 1.0]],
            "size": [360, 640],
            "base_from_chest": tf,
        }
        slabs = list(volumes(chest, (200, 60, 12, 20)))
        for z in np.linspace(0, 2, 101):
            for x, y in [(192, 52), (220, 88), (206, 70)]:
                pt = tf[:3, 3] + tf[:3, :3] @ (
                    z * np.array([(x - 160) / 230, (y - 90) / 230, 1])
                )
                self.assertTrue(
                    any(
                        np.all(np.abs(rot.T @ (pt - center)) <= size / 2 + 1e-9)
                        for center, size, rot in slabs
                    )
                )
        for box in (
            (-1, 0, 2, 3),
            (10, 10, 20, 0),
            (312, 90, 20, 10),
            (20, 20, np.nan, 6),
        ):
            with self.assertRaises(ValueError):
                list(volumes(chest, box))

    def test_pickup_reconnection_preserves_every_target_and_restores_trim(self):
        t = Mock(q={}, command_trim=None)
        t.record.return_value = {
            "precision": {"pickup": np.eye(4)},
            "feed_center_m": [0, 0, 0],
            "feed_rotation": np.eye(3),
        }
        points = [[0.1] * 7, [0.4] * 7, [0.8] * 7]

        def segment(task, side, start, end):
            self.assertEqual(side, "right")
            return np.array([start, (np.asarray(start) + end) / 2, end])

        with patch("active.worker.planned_connection", side_effect=segment):
            out = route(
                t,
                {
                    "op": "approach",
                    "q": [0.0] * 15,
                    "path": points,
                    "trim": [0.01] * 14,
                },
            )
        self.assertEqual(out["strategy"], "REPLAN")
        np.testing.assert_allclose(np.array(out["path"])[2::2], points)
        self.assertIsNone(t.command_trim)


class AutonomousStopTests(unittest.TestCase):
    def setUp(self):
        self.q = (0.0,) * 15
        self.ns = 4_000_000_000
        self.t = t = Active(NS(mock=False, pump=self.pump), self.q, [])
        t.node.limits = [(-3, 3)] * 15
        t.phase = "return_wrist"
        t.transit = True
        t.anchor = self.q
        t.player = self.p = Mock(
            grip=None, scene_resumes=0, command=self.q, trim=list(self.q)
        )
        self.p.feedback.return_value = (self.q, self.q)
        self.p.monitor.side_effect = lambda: t.checkpoint(self.p, self.q, self.q)
        self.cam = cam = t.vision = Cameras.__new__(Cameras)
        cam.enabled = cam.watch_wrist = True
        cam.carrying = cam.require_wrist = False
        cam.last_stamp = 0
        cam.reference = np.zeros((180, 320, 3), "u1")
        cam.last_mask = cam.initial = np.zeros((180, 320), "u1")
        cam.project = Mock()
        cam.project.mask.return_value = cam.initial
        cam.check_source = cam.refresh = Mock()
        cam.released = cam.source_ms = None
        cam.errors, cam.intervals, cam.arrivals = {}, {}, {}
        self.mode = "still"
        self.clear_at = None
        self.pump(0)
        clock = NS(monotonic=lambda: self.ns / 1e9, time_ns=lambda: self.ns)
        for part in (
            "active.session.time",
            "active.vision.time",
            "active.session.report",
        ):
            handle = patch(part, clock) if part.endswith("time") else patch(part)
            self.events = handle.start()
            self.addCleanup(handle.stop)

    def pump(self, _):
        self.ns += 100_000_000
        im = self.cam.reference.copy()
        if self.clear_at is None or self.ns < self.clear_at:
            x = 148 if self.mode == "shifted" else 120
            im[60:73, x : x + 17] = 190
        self.cam.frames = {CHEST: (self.ns, im), WRIST: (self.ns, self.cam.reference)}

    def test_stationary_obstacle_is_passed_to_worker_then_invalidation_on_motion(self):
        t, p = self.t, self.p
        self.assertEqual(t.checkpoint(p, self.q, self.q), (self.q, self.q))
        self.assertEqual(p.scene_resumes, 1)
        self.assertIsNotNone(t.obstacle)
        t.planner = Mock()
        t.planner.request.return_value = {
            "strategy": "REPLAN",
            "path": [self.q[7:14], [0.1] * 7],
            "state_checks": 15,
        }
        target = (*self.q[:7], *([0.1] * 7), 0.0)
        t.resume([target])
        cmd = t.planner.request.call_args.args[0]
        self.assertEqual(cmd["rgb_obstacle"], t.obstacle.box)
        self.assertEqual(cmd["op"], "connect")
        self.mode = "shifted"
        self.pump(0)
        self.clear_at = self.ns + 400_000_000
        t.checkpoint(p, self.q, self.q)
        self.assertIsNone(t.obstacle)
        self.assertEqual(p.scene_resumes, 2)
        t.request("validate", points=[self.q])
        self.assertIsNone(t.planner.request.call_args.args[0]["rgb_obstacle"])
        p.send_window.assert_not_called()
        json.dumps([c.kwargs for c in self.events.call_args_list], allow_nan=False)

    def test_no_path_waits_for_clear_before_rebuilding_and_never_prompts(self):
        t, p = self.t, self.p
        t.checkpoint(p, self.q, self.q)
        self.clear_at = self.ns + 1_800_000_000
        t.planner = Mock()
        t.planner.request.side_effect = ValueError("collision")
        self.assertIsNone(t.request("validate", points=[self.q]))
        self.assertGreaterEqual(self.ns, self.clear_at + 700_000_000)
        self.assertIsNone(t.obstacle)
        p.send_window.assert_not_called()
        self.assertEqual(p.scene_resumes, 2)
        self.assertNotIn(
            "active_resume_ready", [c.args[0] for c in self.events.call_args_list]
        )

    def test_contact_and_lift_do_not_detour(self):
        t, p = self.t, self.p
        t.phase = "lift"
        t.transit = False
        self.clear_at = self.ns + 2_000_000_000
        t.checkpoint(p, self.q, self.q)
        self.assertIsNone(t.obstacle)
        self.assertGreaterEqual(self.ns, self.clear_at + 700_000_000)
        self.assertEqual(p.scene_resumes, 1)

    def test_occluded_or_partial_previous_object_cannot_be_retired(self):
        t, p = self.t, self.p
        t.checkpoint(p, self.q, self.q)
        old = t.obstacle
        self.clear_at = self.ns
        visible_at = self.ns + 1_500_000_000

        def cover(*args):
            mask = self.cam.initial.copy()
            if self.ns < visible_at:
                mask[60:73, 120:137] = 1
            return mask

        self.cam.project.mask.side_effect = cover
        self.pump(0)
        t.checkpoint(p, self.q, self.q)
        self.assertGreaterEqual(self.ns, visible_at + 700_000_000)
        self.assertIsNone(t.obstacle)
        self.cam.observed_changes[63:67, 120:126] = 1
        self.assertFalse(old.observable(self.cam, clearing=True))
        p.send_window.assert_not_called()

    def test_stationary_known_object_requires_sweep_before_grasp_and_stays_modelled(
        self,
    ):
        t, p = self.t, self.p
        t.checkpoint(p, self.q, self.q)
        old = t.obstacle
        t.transit = False
        t.phase = "grasp"
        p.command = (*self.q[:-1], 0.028)
        t.planner = Mock()
        t.planner.request.return_value = {"state_checks": 58}
        t.check_closure()
        cmd = t.planner.request.call_args.args[0]
        self.assertEqual(cmd["rgb_obstacle"], old.box)
        self.assertEqual(cmd["phase"], "grasp")
        self.assertEqual(cmd["op"], "validate")
        self.assertEqual(len(cmd["points"]), 58)
        self.assertLessEqual(max(abs(np.diff(np.array(cmd["points"])[:29, -1]))), 0.001)
        for t.phase in (
            "lift",
            "inspect_pouch",
            "seat_on_shelf",
            "confirm_placement",
            "release_on_shelf",
            "withdraw_from_shelf",
        ):
            self.pump(0)
            t.checkpoint(p, self.q, self.q)
            self.assertIs(t.obstacle, old)
        self.assertEqual(p.scene_resumes, 1)
        p.send_window.assert_not_called()

    def test_pouch_still_on_table_is_checked_against_complete_rgb_volume(self):
        pose = np.eye(4)
        pose[:3, 3] = [0.4, 0.2, 0.6]
        pose[:3, :3] = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]
        chest = {
            "K": [[230.0, 0.0, 160.0], [0.0, 230.0, 90.0], [0.0, 0.0, 1.0]],
            "size": [180, 320],
            "base_from_chest": pose,
        }
        clear = pouch_check(chest, (155, 85, 10, 10))
        bag = np.eye(4)
        for z in (0.15, 0.9, 1.8):
            bag[:3, 3] = pose[:3, 3] + [z, 0, 0]
            self.assertFalse(clear(bag))
            bag[1, 3] += 0.58
            self.assertTrue(clear(bag))
