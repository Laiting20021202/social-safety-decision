"""Regress the 17:30 wrist sweep, RGB hold evidence and assisted feed."""

import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import cv2
import numpy as np

from active.review import summarize
from active.session import Active, initial_coverage
from active.vision import CHEST, Cameras, change_region, small
from trial_records import download


class ChestChangeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.zero = np.zeros((180, 320, 3), "u1")
        self.mask = np.zeros((180, 320), "u1")
        self.mask[:, :15] = 1
        cam = self.cam = Cameras.__new__(Cameras)
        cam.folder = self.root / "active-data"
        cam.reference = small(self.zero)
        cam.reader = cam.pool = Mock()
        cam.resources = ExitStack()
        cam.resources.callback(cam.pool.shutdown, wait=False, cancel_futures=True)
        cam.resources.callback(cam.reader.close)
        cam.enabled = True
        cam.carrying = cam.watch_wrist = cam.require_wrist = False
        cam.check_source = cam.refresh = Mock()
        cam.initial = cam.last_mask = self.mask
        cam.project = Mock()
        cam.project.mask.return_value = self.mask
        cam.last_stamp = 0
        cam.released = cam.source_ms = None
        cam.errors, cam.arrivals, cam.intervals = {}, {}, {}
        self.q = (0.0,) * 15

    def frame(self, stamp, image):
        self.cam.frames = {CHEST: (stamp, image)}
        with patch("active.vision.time.time_ns", return_value=stamp + 86_000_000):
            return self.cam.blocked(self.q)

    def test_hand_guard_ignores_foreground_but_preserves_coverage_and_faults(self):
        change = self.zero.copy()
        change[42:75,159:244] = 255
        self.assertTrue(self.frame(100,change))
        self.assertIn("RGB change",self.cam.reason)
        self.cam.hand_guard = Mock()
        with patch("active.vision.chest_change",side_effect=AssertionError):
            self.assertFalse(self.frame(200,change))
            self.cam.watch_wrist = True
            self.assertTrue(self.frame(300, change))
            self.assertIn("invalid RGB",self.cam.reason)
            self.cam.watch_wrist = False
            self.cam.project.mask.return_value = np.ones_like(self.mask)
            self.assertTrue(self.frame(400,change))
            self.assertEqual(self.cam.reason, "insufficient visible area")
            self.cam.hand_guard.check.side_effect=RuntimeError("hand veto")
            with self.assertRaisesRegex(RuntimeError,"hand veto"):
                self.frame(500,change)

    def test_119_px_component_and_robot_mask(self):
        raw = self.zero.copy()
        raw[3:110, :12] = 255
        raw[39:46, 180:197] = 27
        raw[20:26, 51:61] = 26
        area, box, clean = change_region(self.zero, raw, self.mask)
        self.assertEqual((area, box), (119, [180, 39, 17, 7]))
        self.assertEqual(clean.sum(), 119)

    def test_before_trigger_after_and_exact_masks_are_saved_once_on_exit(self):
        cam = self.cam
        trigger = self.zero.copy()
        trigger[39:46, 180:197] = 255
        after = self.zero + 12
        self.assertFalse(self.frame(100, self.zero))
        self.assertTrue(self.frame(200, trigger))
        data = cam.record_change()
        self.assertEqual(
            (data["previous_ns"], data["stamp_ns"], data["panel"]), (100, 200, 1)
        )
        self.assertTrue(self.frame(200, trigger))
        self.assertFalse(self.frame(300, after))
        self.assertFalse(self.frame(400, self.zero))
        self.assertIsNone(cam.record_change())
        path = self.root / "rgb-holds.png"
        self.assertFalse(path.exists())
        cam.__exit__(RuntimeError, RuntimeError("expired"), None)
        sheet = cv2.imread(str(path))
        self.assertEqual(sheet.shape, (360, 960, 3))
        for i, frame in enumerate((self.zero, trigger, after)):
            np.testing.assert_array_equal(
                sheet[:180, i * 320 : (i + 1) * 320], small(frame)
            )
        np.testing.assert_array_equal(sheet[180:, 320:640, 0], self.mask * 255)
        self.assertEqual(np.count_nonzero(sheet[180:, 640:, 0]), data["area_px"])
        self.assertEqual(
            data["bbox_xywh"], list(cv2.boundingRect(sheet[180:, 640:, 0]))
        )
        records = [
            {"event": "active_obstruction_hold", "rgb_change": data},
            {"event": "active_hold_status", "moving": False, "reason": "RGB change"},
            {"event": "active_resume_ready", "elapsed_ms": 1600},
            {"event": "active_clear_stationary"},
        ]
        (self.root / "nuc-events.log").write_text("\n".join(map(json.dumps, records)))
        summary = summarize(self.root)
        self.assertEqual(summary["rgb_hold_image"], path.name)
        (hold,) = summary["observation_holds"]
        self.assertEqual(hold["rgb_change"]["panel"], 1)
        self.assertEqual(hold["last_status"]["reason"], "RGB change")
        self.assertTrue(hold["resumed"])
        self.assertEqual(hold["resume_ready_ms"], 1600)

    def test_guard_still_trips_at_60_and_evidence_is_bounded(self):
        with patch("active.vision.small", side_effect=lambda image: image):
            raw = self.zero.copy()
            raw[39:44, 180:191] = 27
            self.assertFalse(self.frame(1, raw))
            raw = raw.copy()
            raw[39:44, 191] = 27
            for i in range(9):
                self.assertTrue(self.frame(i + 2, raw))
                self.assertEqual(self.cam.reason, "RGB change 60 px")
                data = self.cam.record_change()
                self.assertEqual(data["panel"], i + 1 if i < 8 else None)
        self.assertEqual(len(self.cam.evidence), 8)

    def test_collect_only_the_named_diagnostic_image(self):
        source = self.root / "remote"
        source.mkdir()
        (source / "nuc-events.log").write_text("STOP: timeout")
        (source / "rgb-holds.png").write_bytes(b"diagnostic image")
        (source / "other.png").write_bytes(b"unrelated")
        self.assertEqual(download(self.root, str(source), ["bash", "-c"]), 2)
        self.assertEqual(
            (self.root / "rgb-holds.png").read_bytes(), b"diagnostic image"
        )
        self.assertFalse((self.root / "other.png").exists())

    def test_hold_expiry_reports_moving_and_blocked_without_resume(self):
        clock = NS(now=0.0)

        def pump(_):
            clock.now += 0.5

        t = Active(NS(mock=False, pump=pump), self.q, [])
        t.phase = "left_aim"
        t.vision = Mock(reason="RGB change 119 px")
        t.vision.blocked.side_effect = lambda _: clock.now < 5.0
        p = Mock(grip=None, scene_resumes=0)
        p.feedback.return_value = (self.q, (0.06,) + self.q[1:])
        with (
            patch("active.session.time.monotonic", side_effect=lambda: clock.now),
            patch("active.session.report") as events,
            self.assertRaisesRegex(RuntimeError, "obstruction hold expired"),
        ):
            t.checkpoint(p, self.q, self.q)
        statuses = [
            c.kwargs for c in events.call_args_list if c.args[0] == "active_hold_status"
        ]
        self.assertEqual(statuses[0]["reason"], "RGB change 119 px")
        self.assertIsNone(statuses[-1]["reason"])
        self.assertTrue(statuses[-1]["moving"])
        self.assertGreater(
            statuses[-1]["moving_samples"], statuses[-1]["blocked_samples"]
        )
        self.assertNotIn(
            "active_resume_ready", [c.args[0] for c in events.call_args_list]
        )
        self.assertEqual(p.scene_resumes, 0)


class ObservationCenterTests(unittest.TestCase):
    def test_hint_matches_capture_and_only_includes_preview_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(initial_coverage(root, "abc"))
            path = [[0.0] * 7] * 2
            plan = {
                "carry": path,
                "approach": path,
                "final_descent": {"waypoints": path},
                "placed": "stale",
            }

            def write():
                (root / "plan.json").write_text(
                    json.dumps({"capture_sha256": "abc", "right_transfer": plan})
                )

            write()
            self.assertIsNone(initial_coverage(root, "different"))
            self.assertEqual(
                set(initial_coverage(root, "abc")),
                {"carry", "approach", "final_descent"},
            )
            for bad in (
                [[float("nan")] * 7],
                [[0.0] * 8],
                [["0"] * 7],
                [[1e31] * 7],
                [],
                None,
            ):
                plan["carry"] = bad
                write()
                self.assertIsNone(initial_coverage(root, "abc"))

    @patch("active.session.report")
    def test_visibility_shift_before_scoring_and_fresh_pickup_afterward(self, report):
        t = Active(NS(mock=False), (0.0,) * 15, [])
        t.anchor = t.rest
        t.player = Mock(scene_resumes=0)
        t.player.monitor.side_effect = lambda: (t.anchor, t.rest)
        t.vision = Mock()
        t.coverage_hint = {"preview": True}
        t.vision.carry_coverage.side_effect = [0.8126, 0.6837, 0.6456, 0.6456, 0.6348]
        sequence = []

        def move(phase, side, path):
            self.assertEqual((phase, side), ("left_aim", "left"))
            sequence.append("left")
            t.anchor = (*path[-1], *t.rest[7:])

        t.move = move

        def request(op, **kw):
            sequence.append(op)
            if op == "connect":
                return {"strategy": "DIRECT", "path": [t.rest[:7], kw["goal"]]}
            self.assertEqual(op, "pickup")
            return "new pickup"

        t.request = request
        t.transfer = Mock(return_value={"new": True})
        t.vision.quality.side_effect = lambda player: sequence.append("score") or 0.82
        t.pick_and_place = lambda observer: self.assertEqual(
            t.prepare_pickup(observer), ("new pickup", {"new": True})
        )
        t.observe_then_pick(np.zeros(7))
        self.assertEqual(
            sequence, ["connect", "left", "score", "score", "pickup", "score"]
        )
        self.assertAlmostEqual(t.anchor[1], -0.20)
        self.assertEqual(t.anchor[7:], t.rest[7:])
        self.assertIsNone(t.coverage_hint)
        t.transfer.assert_called_once_with(preview=True)

    @patch("active.session.report")
    def test_rejected_shoulder_never_moves_and_no_print_keeps_the_taught_feed(
        self, report
    ):
        t = Active(NS(mock=False), (0.0,) * 15, [])
        t.anchor = t.rest
        t.player = Mock(scene_resumes=0)
        t.player.monitor.return_value = (t.rest, t.rest)
        t.coverage_hint = {"preview": True}
        t.vision = Mock()
        t.vision.quality.return_value = 0.0
        t.vision.carry_coverage.side_effect = [0.81] + [0.63] * 5 + [0.75] * 6
        t.request = Mock(return_value={"strategy": "REPLAN"})
        t.move = Mock()
        t.pick_and_place = Mock()
        t.observe_then_pick(np.zeros(7))
        self.assertEqual(t.request.call_count, 5)
        t.move.assert_not_called()
        t.pick_and_place.assert_called_once()
        self.assertTrue(t.vision.watch_wrist)
