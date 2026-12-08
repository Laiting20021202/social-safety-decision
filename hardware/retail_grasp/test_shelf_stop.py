"""Offline scope and launch checks for the attended depth snapshot route."""

import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from active.shelf_stop import TRIAL, verify
from active.worker import route


class ShelfStop(unittest.TestCase):
    def test_requires_a_bound_current_depth_scan_and_packet_one(self):
        req = dict(active=True, shelf_stop=TRIAL, fixed_reference_matches=201,
                   slots=[[.30, -.08, .21]], deck_cells=[[30, -8]],
                   stamp_ns=50000000, depth_stamp_ns=50000001, capture_sha256="test")
        ref = dict(packet=1, knots=22, kept=22)
        plan = dict(capture_sha256="test", right_transfer=dict(carry_reference=ref))
        verify(req, plan)
        for change in (dict(rgb_only=True), dict(planning_only=True), dict(lift_only=True),
                       dict(depth_stamp_ns=1), dict(capture_sha256="stale"), dict(slots=[]),
                       dict(wrist_rgb={}), dict(fixed_reference_matches=0)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify({**req, **change}, plan)
        for change in (dict(packet=2), dict(kept=18), dict(knots=21)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify(req, dict(plan, right_transfer=dict(carry_reference={**ref, **change})))
        with self.assertRaisesRegex(ValueError, "No hand detour"):
            route(SimpleNamespace(req=req), dict(op="hand_detour"))

    def test_launch_rejects_unattended_or_mixed_flags(self):
        cli = Path(__file__).resolve().with_name("openarm-cod-test")
        for flags in ([], ["--verify-led"], ["--hand-stop"], ["--verify-led", "--hand-stop"],
                      ["--verify-led", "--hand-stop", "--site-ready"]):
            for mode in ("shelf-stop", "shelf-auto"):
                result = subprocess.run([cli, mode, *flags], stdin=subprocess.DEVNULL,
                                        capture_output=True, timeout=4)
                self.assertEqual(result.returncode, 2)
                self.assertNotIn(b"READY", result.stdout)

    def test_auto_policy_requires_both_launch_and_capture(self):
        with self.assertRaisesRegex(ValueError, "policy mismatch"):
            verify({"shelf_auto": True}, {})
        with self.assertRaisesRegex(ValueError, "policy mismatch"):
            verify({}, {}, auto=True)

    def test_automatic_release_requires_fresh_print_and_measured_bottom_support(self):
        import numpy as np
        from unittest.mock import Mock, patch
        from active.session import Active
        from route import SHELF

        q = (0.,) * 15
        node = Mock(mock=False)
        node.hand_guard = SimpleNamespace(auto_resume=True, present=False, paused=False, check=Mock())
        frame = np.eye(4)
        frame[:3, 3] = [.3, 0, .204]
        node.model.frames.return_value = {"openarm_body_link0": np.eye(4), SHELF["tip_link"]: frame}
        t = Active(node, q, [])
        t.loaded = True
        t.auto_shelf = dict(scene=dict(deck_z_m=.1, occupied_front_m=.36),
                            deck_cells=[[i, j] for i in range(30, 34) for j in range(-9, 9)])
        t.registered_epoch = 1
        t.player = Mock(scene_resumes=1, grip=SimpleNamespace(hold=.009, lost=None))
        t.player.monitor.return_value = q, q
        t.vision = Mock()
        t.vision.project.nominal = np.eye(4)
        t.vision.project.lf = 0.
        t.vision.held_pouch.return_value = [0., 0., 0.]
        t.open_at_shelf = Mock()
        t.operator_release = Mock(side_effect=AssertionError("PLACE prompt"))
        plan = dict(placed=[[.28, -.075, .104], [.32, .075, .304]])
        with patch("active.session.report"):
            t.release(plan)
            t.open_at_shelf.assert_called_once_with(t.player, plan, q)
            t.open_at_shelf.reset_mock()
            for target, key, bad in ((t.vision.held_pouch, "return_value", None),
                                     (t.vision.held_pouch, "return_value", [0., .008, 0.]),
                                     (t.vision.fresh_pair, "return_value", None),
                                     (t.player, "scene_resumes", 2),
                                     (node.hand_guard, "present", True),
                                     (t.player.grip, "lost", "slip")):
                before = getattr(target, key)
                setattr(target, key, bad)
                with self.assertRaises((ValueError, RuntimeError)):
                    t.release(plan)
                setattr(target, key, before)
            t.auto_shelf["deck_cells"] = []
            with self.assertRaises(ValueError):
                t.release(plan)
            t.open_at_shelf.assert_not_called()
            t.operator_release.assert_not_called()

    def test_auto_clearance_rebuilds_without_detour(self):
        from unittest.mock import Mock, patch
        from active.hand_stop import Guard, HandStop
        from active.hand_pause import wait_clear
        guard = Guard("/tmp/openarm-hand-rgb-12345678")
        guard.stop_only = guard.auto_resume = guard.polling_transit = True
        guard.route, guard.pose = Mock(), (0.,) * 15
        guard.interrupt(("planned", "carried_pouch", (1, 2, 3, 4)), "planned")
        self.assertTrue(guard.paused)
        with self.assertRaises(HandStop):
            guard.interrupt(("measured", "arm", None), "current")
        guard.interrupt("unknown wrist", "wrist")
        task = Mock(phase="carry_to_shelf", sweep=guard.route)
        task.vision.blocked.return_value = False
        p = Mock(grip=None, scene_resumes=0, command=guard.pose)
        p.feedback.return_value = guard.pose, guard.pose
        def clock():
            clock.t += 200_000_000
            guard.last = [clock.t] * 2
            guard.present = clock.t <= 1_400_000_000
            guard.conflict = False
            guard.sam_stamp = clock.t - 100_000_000
            return clock.t
        clock.t = 0
        with patch("active.hand_pause.time.time_ns", side_effect=clock), patch.object(guard, "check"):
            wait_clear(task, p, guard, Mock())
        self.assertGreaterEqual(clock.t, 2_600_000_000)
        self.assertFalse(guard.paused)
        self.assertEqual(p.scene_resumes, 1)
        self.assertIsNone(task.sweep)
        task.plan_hand_detour.assert_not_called()
