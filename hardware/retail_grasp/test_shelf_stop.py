"""Offline scope and launch checks for the attended depth snapshot route."""

import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace

from active.shelf_stop import TRIAL, verify
from active.worker import route


class ShelfStop(unittest.TestCase):
    def test_chest_rotation_uses_separate_background_and_shelf_evidence(self):
        import cv2
        import numpy as np
        from active.shelf_stop import chest_rotation
        from active.observer_trial import zone_count

        k = np.array([[400., 0, 320], [0, 400., 180], [0, 0, 1]])
        chest = dict(size=[360, 640])
        bg = [(x, y) for x in (*range(20, 140, 16), *range(500, 622, 16))
              for y in range(25, 340, 22)]
        rim = [(x, y) for x in range(210, 440, 18) for y in range(80, 290, 24)]
        a = np.array(bg + rim, float)
        background = np.arange(len(a)) < len(bg)
        reference = (None, np.full((360, 640), .55), k)
        old = np.c_[a, np.ones(len(a))] @ np.linalg.inv(k).T * .55
        def sample(degrees, *, shelf_px=0., depth_error=0., missing=False):
            r = cv2.Rodrigues(np.array([0., np.deg2rad(degrees), 0.]))[0]
            xyz = old @ r
            uv = xyz @ k.T
            b = uv[:, :2] / uv[:, 2:]
            b[~background, 1] += shelf_px
            depth = np.zeros((360, 640))
            x, y = np.rint(b).astype(int).T
            if not missing:
                depth[y, x] = xyz[:, 2] + (~background) * depth_error
            return (None, depth, k), (a, b, background, ~background), r

        current, pairs, expected = sample(.61)
        with self.assertRaisesRegex(ValueError, "胸鏡背景"):
            zone_count(a, pairs[1], background, chest)
        zone_count(a, pairs[1], ~background, chest, shelf=True)
        correction, count, info = chest_rotation(reference, current, pairs, chest)
        np.testing.assert_allclose(correction[:3, :3], expected, atol=1e-8)
        np.testing.assert_array_equal(correction[:3, 3], 0.)
        self.assertGreaterEqual(count, 90)
        self.assertLess(count, len(a))
        self.assertAlmostEqual(info["angle_deg"], .61)
        for angle, change in ((1.2, {}), (.61, dict(shelf_px=12)),
                              (.61, dict(depth_error=.012)), (.61, dict(missing=True))):
            with self.subTest(angle=angle, change=change), self.assertRaises(ValueError):
                current, pairs, _ = sample(angle, **change)
                chest_rotation(reference, current, pairs, chest)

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
        from active.hand_stop import Guard
        node.hand_guard = Guard("/tmp/openarm-hand-rgb-12345678")
        node.hand_guard.stop_only = node.hand_guard.auto_resume = True
        node.hand_guard.check = Mock()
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
            # A visible hand may remain off to the side only if the fresh
            # stationary projection includes both the gripper and the pouch.
            from test_active_sweep import SweptVolume
            fixture = SweptVolume()
            fixture.setUp()
            fixture.project.nominal = np.eye(4)
            t.vision.project, t.vision.chest = fixture.project, fixture.chest
            t.vision.carrying = True
            t.player.command = q
            node.limits = [(-3, 3)] * 14 + [(0, .04)]
            guard = node.hand_guard
            guard.pose = q
            guard.check.side_effect = lambda: guard.assess([[10, 10, 8, 10]])
            t.release(plan)
            t.open_at_shelf.assert_called_once_with(t.player, plan, q)
            t.open_at_shelf.reset_mock()
            guard.check.side_effect = lambda: guard.assess([[245, 85, 10, 10]])
            with self.assertRaisesRegex(RuntimeError, "carried_pouch"):
                t.release(plan)
            guard.check.side_effect = lambda: guard.assess([])
            t.auto_shelf["deck_cells"] = []
            with self.assertRaises(ValueError):
                t.release(plan)
            t.open_at_shelf.assert_not_called()
            t.operator_release.assert_not_called()

    def test_visible_hand_requires_matching_pose_progress_and_loaded_boundary(self):
        from unittest.mock import Mock, patch
        from active.hand_stop import Guard, HandStop
        from active.session import Active
        from active.sweep import RouteSweep
        from test_active_sweep import SweptVolume, at

        fixture = SweptVolume()
        fixture.setUp()
        g = Guard("/tmp/openarm-hand-rgb-12345678")
        g.stop_only = g.auto_resume = True
        g.pose = tuple(at(0))
        node = SimpleNamespace(mock=False, hand_guard=g, limits=[(-3, 3)] * 14 + [(0, .04)])
        task = Active(node, g.pose, [])
        task.auto_shelf = {}
        task.player = Mock(command=g.pose)
        task.vision = SimpleNamespace(project=fixture.project, chest=fixture.chest, carrying=False)
        side = [[245, 85, 10, 10]]
        with patch("active.session.report"):
            task.stage("left_aim")
            before = g.route
            g.assess(side)
            self.assertTrue(g.visible_clear(before))
            self.assertIsNone(task.sweep)
            g.pose = tuple(at(.01))
            self.assertFalse(g.visible_clear(before))
            g.pose = tuple(at(0))
            before.sent_time = .1
            self.assertFalse(g.visible_clear(before))
            g.route = RouteSweep(fixture.project, fixture.chest, [at(0), at(.39)], False)
            g.polling_transit = True
            g.assess(side)
            self.assertTrue(g.paused and g.conflict)
            self.assertFalse(g.visible_clear(g.route))
            g.assess([[10, 10, 8, 10]])
            self.assertTrue(g.visible_clear(g.route))
            self.assertTrue(g.paused)
            self.assertFalse(g.visible_clear(before))
            g.paused = g.polling_transit = False
            task.vision.carrying = task.loaded = True
            task.stage("confirm_placement")
            self.assertFalse(g.visible_clear(before))
            g.assess([[10, 10, 8, 10]])
            self.assertTrue(g.visible_clear(g.route))
            with self.assertRaisesRegex(HandStop, "carried_pouch"):
                g.assess(side)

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
