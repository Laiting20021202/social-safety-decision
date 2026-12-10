"""No ROS graph or physical commands. Test the handoff across two independent runs."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from active.auto_pick import cached_mount, verified_mount
from active.hand_stop import Guard
from active.session import Active


class AutoPick(unittest.TestCase):
    def test_only_this_successful_survey_can_start_another_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            data = run / "active-data"
            poses = [data / "rgb-poses" / f"pose-{i}" for i in range(6)]
            for folder in poses:
                folder.mkdir(parents=True)
                (folder / "data.npz").write_bytes(b'anchor')
            (data / "survey-rgb").touch()
            (run / "after_native.json").touch()
            (run / "host-exit").write_text("0")
            event = dict(event="observer_complete", returned_to_rest=True, payload="empty", grasps=0)
            (run / "nuc-events.log").write_text(json.dumps(event))
            pointer, actual = run / "link", run / "mount.json"
            pointer.symlink_to(actual)
            meta = dict(captures=list(map(str, poses)), method="rgb_fk_multiview_pnp",
                        held_out=2, anchor_sha256=hashlib.sha256(b'anchor').hexdigest())
            actual.write_text(json.dumps(meta))
            self.assertEqual(verified_mount(run, pointer), actual)
            self.assertEqual(cached_mount(pointer), actual)
            for captures in (poses[:5], [*poses[:5], poses[0]], [*poses[:5], run]):
                actual.write_text(json.dumps(dict(meta, captures=list(map(str, captures)))))
                with self.assertRaises(ValueError):
                    verified_mount(run, pointer)
            actual.write_text(json.dumps(meta))
            (run / "host-exit").write_text("1")
            with self.assertRaises(ValueError):
                cached_mount(pointer)
            with self.assertRaises(ValueError):
                verified_mount(run, pointer)
            (run / "host-exit").write_text("0")
            (run / "nuc-events.log").write_text(json.dumps(dict(event, returned_to_rest=False)))
            with self.assertRaises(ValueError):
                verified_mount(run, pointer)

    def test_visible_off_path_hand_no_longer_blocks_clearance(self):
        guard = Guard("/tmp/openarm-hand-rgb-12345678")
        guard.route, guard.pose, guard.polling_transit = Mock(), (0.,)*15, True
        guard.route.hand_intersection.side_effect = [("planned", "arm", None), None]
        guard.assess([[1, 2, 3, 4]])
        self.assertTrue(guard.conflict and guard.paused)
        guard.assess([[100, 2, 3, 4]])
        self.assertTrue(guard.present and guard.paused)
        self.assertFalse(guard.conflict)

    def test_pickup_reconnects_every_remaining_knot_with_current_trim(self):
        q = (0.,)*15
        task = Active(NS(mock=False, hand_guard=Mock()), q, [])
        task.phase, task.anchor = "right_approach", q
        task.player = NS(trim=[.01]*14+[0.])
        goals = [q[:7] + (x,)*7 + (.04,) for x in (.1, .2)]
        path = [list(goal[7:14]) for goal in goals]
        task.request = Mock(return_value=dict(strategy='REPLAN', path=[[0.]*7]+path))
        with patch('active.session.report'):
            self.assertEqual(task.resume(goals), goals)
        task.request.assert_called_once_with('approach', path=path, trim=[.01]*14)

    def test_failed_wrist_response_names_the_axis_without_more_trim(self):
        import numpy as np
        from motion import Player, TrackingLag
        from test_tracking import Plant
        target = np.zeros(15)
        target[6] = .10852979324025291
        actual = target.copy()
        actual[6] = .1417181658655675
        plant = Plant(actual, target - actual)
        plant.frozen = True
        with patch("motion.time.monotonic", side_effect=lambda: plant.clock.t), patch("motion.report") as log:
            player = Player(plant, tuple(target))
            with self.assertRaisesRegex(TrackingLag, "openarm_left_joint7"):
                player.settled(tuple(target))
        self.assertEqual(sum(c.args[0] == 'endpoint_trim' for c in log.call_args_list), 1)
        self.assertAlmostEqual(player.trim[6], -.02)

    def test_stationary_print_recovers_one_missing_scale_only_with_strict_support(self):
        import cv2
        import numpy as np
        from single import scene

        image = np.zeros((240, 240, 3), np.uint8)
        frame = cv2.imencode(".jpg", image)[1]
        data = dict(camera1_K=np.eye(3), camera1_D=np.zeros(5), camera1_rgb_ns=np.arange(8))
        data.update({f"camera1_rgb_{i}": frame for i in range(8)})
        poly = np.float32([[5, 5], [155, 5], [155, 205], [5, 205]])
        initial = [(poly, 83), (poly + np.float32([4, 17]), 78)]
        follow = [(poly + 6, 93)] * 8

        def detect(extra, *, first=initial, later=follow, moving=False):
            err = ValueError("inconsistent pouch candidates")
            with patch.object(scene, "rgb_guard", return_value=dict(hold=moving)), \
                 patch.object(scene, "print_candidates", side_effect=[first, extra]) as candidates, \
                 patch.object(scene, "printed_face", side_effect=[err, *later]):
                found, count = scene.stationary_print(image, data)
                candidates.assert_called_with(image, None, widths=(305, 390))
                return found, count

        found, count = detect([(poly + 2, 80)])
        self.assertIs(found, poly)
        self.assertEqual(count, 83)
        with self.assertRaisesRegex(ValueError, "insufficient"):
            detect([(poly, 39)])
        with self.assertRaisesRegex(ValueError, "insufficient"):
            detect([(poly, 80)], first=[initial[0], (poly + 17, 39)])
        with self.assertRaisesRegex(ValueError, "multiple stationary"):
            detect([(poly + 70, 81)])
        with self.assertRaisesRegex(ValueError, "no repeated"):
            detect([(poly, 80)], later=follow[:2] + [ValueError("occluded")] * 6)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            detect([(poly, 80)], moving=True)
        with self.assertRaisesRegex(RuntimeError, "multiple chest prints"):
            detect(RuntimeError("multiple chest prints"))

    def test_stationary_print_tries_intermediate_scales_on_the_depth_exposure(self):
        import cv2
        import numpy as np
        from single import scene

        image = np.zeros((240, 240, 3), np.uint8)
        frame = cv2.imencode(".jpg", image)[1]
        data = dict(camera1_K=np.eye(3), camera1_D=np.zeros(5), camera1_rgb_ns=np.arange(8))
        data.update({f"camera1_rgb_{i}": frame for i in range(8)})
        poly = np.float32([[5, 5], [155, 5], [155, 205], [5, 205]])
        unmatched = scene.UnmatchedPouchPrint("ambiguous or occluded pouch print")
        later = [(poly + 1, 80)] * 8
        candidates = [(poly, 87), (poly + 2, 92), (poly + 3, 95)]
        with patch.object(scene, "rgb_guard", return_value=dict(hold=False)), \
             patch.object(scene, "printed_face", side_effect=[unmatched, *later]), \
             patch.object(scene, "print_candidates", return_value=candidates) as detect:
            found, count = scene.stationary_print(image, data)
            detect.assert_called_once_with(image, None, widths=(305, 355, 390))
            self.assertIs(found, candidates[-1][0])
            self.assertEqual(count, 95)
        with patch.object(scene, "rgb_guard", return_value=dict(hold=False)), \
             patch.object(scene, "printed_face", side_effect=[unmatched, *later]), \
             patch.object(scene, "print_candidates", return_value=candidates[:2]):
            with self.assertRaisesRegex(ValueError, "insufficient print consensus"):
                scene.stationary_print(image, data)

    def test_consensus_keeps_original_coordinates_and_rejects_a_second_instance(self):
        import cv2
        import numpy as np
        from single import scene
        image = np.zeros((240, 240, 3), np.uint8)
        frame = cv2.imencode(".jpg", image)[1]
        data = dict(camera1_K=np.eye(3), camera1_D=np.zeros(5),
                    camera1_rgb_ns=np.arange(8))
        data.update({f"camera1_rgb_{i}":frame for i in range(8)})
        poly = np.float32([[5, 5], [155, 5], [155, 205], [5, 205]])
        candidates = [(poly + [20, 0], 70), (poly + 3, 80), (poly, 90)]
        candidates[0] = (candidates[0][0].astype('f4'), 70)
        err = ValueError("inconsistent pouch candidates")
        with patch.object(scene, "rgb_guard", return_value=dict(hold=False)), \
             patch.object(scene, "print_candidates", return_value=candidates), \
             patch.object(scene, "printed_face", side_effect=[err]+[(poly + 1, 80)]*8):
            found, count = scene.stationary_print(image, data)
            self.assertIs(found, poly)
            self.assertEqual(count, 90)
        with patch.object(scene, "rgb_guard", return_value=dict(hold=False)), \
             patch.object(scene, "print_candidates", return_value=candidates), \
             patch.object(scene, "printed_face", side_effect=[err, RuntimeError("multiple chest prints")]):
            with self.assertRaisesRegex(RuntimeError, "multiple"):
                scene.stationary_print(image, data)


class NoImplicitSurvey(unittest.TestCase):
    def test_missing_cache_exits_before_hardware_or_survey(self):
        import subprocess
        with tempfile.TemporaryDirectory() as home:
            command = Path(__file__).with_name("openarm-cod-test")
            result = subprocess.run([command, "auto-pick", "--verify-led", "--hand-stop"],
                                    env={"HOME": home, "PATH": "/usr/bin:/bin"},
                                    capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 1)
            self.assertIn("未自動抬臂", result.stderr)
            self.assertNotIn("READY", result.stdout)
            self.assertFalse(list(Path(home).iterdir()))
