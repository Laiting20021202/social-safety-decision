"""Offline scope and launch checks for the attended depth snapshot route."""

import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from active.shelf_stop import TRIAL, verify
from active.worker import route


class ShelfStop(unittest.TestCase):
    def test_background_only_rotation_uses_bidirectional_tracks(self):
        import json
        from tempfile import TemporaryDirectory

        import numpy as np
        from active import shelf_stop

        with TemporaryDirectory() as tmp:
            home = Path(tmp)
            archive = home / ".local/state/openarm-cod-grasp" / TRIAL / "active-data"
            archive.mkdir(parents=True)
            (archive / "request.json").write_text(json.dumps({
                "chest": {"base_from_chest": np.eye(4).tolist()}, "scene": {},
                "capture_sha256": "reference",
            }))
            np.savez(archive / "data.npz")
            current = (None, None, np.eye(3))
            with (patch("pathlib.Path.home", return_value=home),
                  patch("station.digest", side_effect=lambda p: shelf_stop.FILES.get(p.name, "reference")),
                  patch("cv2.imread"), patch("geometry.decode", return_value=current),
                  patch.object(shelf_stop, "fixture_pairs", return_value="raw"),
                  patch.object(shelf_stop, "fixture_gate", return_value=(None, False)),
                  patch.object(shelf_stop, "background_tracks", return_value="augmented") as tracks,
                  patch.object(shelf_stop, "chest_rotation", return_value=(np.eye(4), 90, {"angle_deg": .6})) as rotate):
                _, _, mode = shelf_stop.measure_shelf(home, {"camera1_stamps": [1, 1, 1]}, auto=True)

        tracks.assert_called_once()
        self.assertEqual(rotate.call_args.args[2], "augmented")
        self.assertFalse(rotate.call_args.kwargs["shared"])
        self.assertEqual(mode["fixed_reference_matches"], 90)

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

    def test_shared_shift_requires_both_regions_and_auto(self):
        import numpy as np
        from active.shelf_stop import fixture_gate

        camera = dict(size=[360, 640])
        a = np.array([(x, y) for x in range(20, 630, 30) for y in range(20, 340, 30)], float)
        bg = (a[:, 0] < 200) | (a[:, 0] > 440)

        def gate(dbg, dshelf, auto=True):
            b = a.copy()
            b[bg] += dbg
            b[~bg] += dshelf
            return fixture_gate((a, b, bg, ~bg), camera, auto=auto)

        self.assertEqual(gate([1, -5.5], [.9, -5.1]), (None, True))
        self.assertEqual(gate([1, -5.5], [0, 0]), (None, False))
        self.assertEqual(gate([0, 0], [0, 0]), (len(a), False))
        for args in (([0, 0], [0, -6]), ([1, -5.5], [1, 6]),
                     ([0, -8], [0, -8]), ([0, -6], [0, -6], False)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                gate(*args)

    def test_tracks_cannot_supply_shelf_matches_or_duplicate_fit_points(self):
        import cv2
        import numpy as np
        from active.shelf_stop import background_tracks
        from active.observer_trial import image_hull, observer_keepout

        k = np.array([[260., 0, 160], [0, 260., 120], [0, 0, 1]])
        camera = dict(base_from_chest=np.eye(4))
        scene = dict(occupied_center_m=[0, 0, 1], deck_z_m=1, occupied_front_m=-.1, board_x_m=.1)
        hull = image_hull(observer_keepout(scene), k, np.eye(4))
        old = np.random.default_rng(1).integers(0, 256, (240, 320, 3), dtype=np.uint8)
        new = np.roll(old, -5, axis=0)
        a = np.array([[25., 35.], [160., 120.]])
        bg = np.array([True, False])
        u, v, background, shelf = background_tracks(
            (old, None, k), (new, None, k), (a, a - [0, 5], bg, ~bg), camera, scene)
        self.assertGreater(len(u), 60)
        self.assertEqual(shelf.sum(), 1)
        self.assertTrue(background[2:].all())
        self.assertGreater(np.linalg.norm(u[2:, None] - a, axis=2).min(), 6)
        for xy in np.vstack((u[2:], v[2:])):
            self.assertLess(cv2.pointPolygonTest(hull, tuple(xy), True), -12)
        np.testing.assert_allclose(np.median(v[2:] - u[2:], axis=0), [0, -5], atol=.1)

    def test_camera_shift_still_requires_held_depth_and_stationary_shelf(self):
        import cv2
        import numpy as np
        from active.shelf_stop import chest_rotation, fixture_gate

        k = np.array([[455., 0, 320], [0, 455., 180], [0, 0, 1]])
        a = np.array([(x, y) for x in range(30, 620, 20) for y in range(30, 340, 20)], float)
        bg = (a[:, 0] < 200) | (a[:, 0] > 440)
        old = np.c_[a, np.ones(len(a))] @ np.linalg.inv(k).T * .55
        camera = dict(size=[360, 640])
        ref = (None, np.full((360, 640), .55), k)
        for angle, drift, missing, camera_z in ((.70, 0, False, 0), (.80, 0, False, 0),
                                                (.70, .012, False, 0), (.70, 0, True, 0),
                                                (.70, 0, False, .005), (.70, 0, False, .010)):
            r = cv2.Rodrigues(np.array([np.deg2rad(angle), 0., 0.]))[0]
            xyz = old @ r + [0., 0., camera_z]
            uv = xyz @ k.T
            b = uv[:, :2] / uv[:, 2:]
            depth = np.zeros((360, 640))
            x, y = np.rint(b).astype(int).T
            depth[y, x] = xyz[:, 2] + (~bg) * drift
            if missing:
                depth[y[bg], x[bg]] = 0.
            pairs = (a, b, bg, ~bg)
            self.assertEqual(fixture_gate(pairs, camera, auto=True), (None, True))
            args = ref, (None, depth, k), pairs, camera
            if camera_z == .005:
                correction, _, info = chest_rotation(*args, shared=True)
                self.assertAlmostEqual(info["translation_mm"], 5)
                np.testing.assert_allclose(xyz @ correction[:3, :3].T + correction[:3, 3], old, atol=1e-7)
            elif drift or missing or camera_z:
                with self.subTest(drift=drift, missing=missing, camera_z=camera_z), self.assertRaises(ValueError):
                    chest_rotation(*args, shared=True)
            else:
                correction, count, info = chest_rotation(*args, shared=True)
                np.testing.assert_allclose(correction[:3, :3], r, atol=1e-8)
                self.assertAlmostEqual(info["angle_deg"], angle)
                self.assertEqual(info["shelf"]["inliers"], int((~bg).sum()))
                self.assertEqual(count, len(a) - info["fit_points"])

    def test_requires_a_bound_current_depth_scan_and_packet_one(self):
        req = dict(active=True, shelf_stop=TRIAL, fixed_reference_matches=201,
                   slots=[[.30, -.08, .21]], deck_cells=[[30, -8]],
                   stamp_ns=50000000, depth_stamp_ns=50000001, capture_sha256="test")
        ref = dict(packet=1, knots=22, kept=22)
        plan = dict(capture_sha256="test", right_transfer=dict(carry_reference=ref))
        verify(req, plan)
        temporal = dict(req, shelf_auto=True, perception='temporal3d')
        verify(temporal, plan, auto=True)
        for mode in (None, 'rgb', 'relative', 'unknown'):
            with self.subTest(perception=mode), self.assertRaisesRegex(ValueError, 'perception'):
                verify(dict(temporal, perception=mode), plan, auto=True)
        with self.assertRaisesRegex(ValueError, 'perception'):
            verify(dict(req, perception='temporal3d'), plan)
        for change in (dict(rgb_only=True), dict(wrist_rgb={}), dict(depth_stamp_ns=1), dict(capture_sha256='other')):
            with self.subTest(temporal_change=change), self.assertRaises(ValueError):
                verify({**temporal, **change}, plan, auto=True)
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
def test_only_an_observed_box_beneath_the_seam_counts_as_a_jam():
    import numpy as np
    from active.shelf_stop import bottom_obstruction

    frame = np.eye(4)
    frame[:3, 3] = [.3, .05, .204]
    on_deck = [[.299, .03, .100], [.305, .06, .103]]
    side = [[.34, .03, .100], [.36, .06, .105]]
    above = [[.299, .03, .15], [.305, .06, .16]]
    assert bottom_obstruction(frame, [], .1) is None
    assert bottom_obstruction(frame, [side, above], .1) is None
    assert bottom_obstruction(frame, [on_deck], .1) == on_deck


def test_direct_release_uses_carried_pose_on_a_missing_bottom_view():
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    import numpy as np
    from active.shelf_stop import confirm_release
    from route import SHELF

    task = Mock(grasp_test=True, loaded=True, pouch_adjustment=[0., .003, 0.])
    eye = np.eye(4)
    task.node.model.frames.return_value = {"openarm_body_link0": eye, SHELF["tip_link"]: eye}
    task.auto_shelf = {"scene": {"deck_z_m": .1}, "obstacles": []}
    task.node.current_shelf_boxes.return_value = []
    task.node.hand_guard.paused = task.node.hand_guard.present = False
    task.node.hand_guard.auto_resume = True
    q = [0.] * 15
    task.player.monitor.return_value = (q, q)
    task.player.scene_resumes = 1
    task.player.grip = SimpleNamespace(hold=True, lost=None)
    task.vision.project.lf = 0.
    task.vision.project.bag = eye.copy()
    task.vision.project.bag[2, 3] = .204
    task.vision.held_pouch.return_value = None
    log = Mock()
    with patch("active.shelf_stop.release_gap", return_value=.004) as check:
        assert confirm_release(task, {"placed": []}, log) == q
    np.testing.assert_array_equal(check.call_args.args[1], task.vision.project.bag)
    task.vision.held_pouch.assert_not_called()
    assert log.call_args.kwargs["pose_source"] == "carried_pose"
