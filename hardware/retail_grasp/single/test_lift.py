"""Left-arm-only mock, perception handoff and RViz replay regression checks."""

import base64
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET
import zlib

import cv2
import numpy as np

from left_rehearsal import LEFT, mock_description
from planner import ARM, D415_OBSERVER, Planning, pose, sequence
from map_viewer import GRID, read_map, receive, trace_for


class Lift(unittest.TestCase):
    def task(self):
        task = Mock(q=dict.fromkeys(ARM["left"], 0.0), req={"scene": {}}, failure="shelf/wrist_camera")
        task.fk.side_effect = lambda side, q, link: pose(np.eye(3), [0, 0, q[3] * 0.15])
        task.view_coverage.return_value = {"hand_visible": 0}
        return task

    def test_lift_only_never_plans_the_right_arm(self):
        task = self.task()
        task.count = 2
        task.req["lift_only"] = True
        task.view.return_value = {"path": [[0.0] * 7, D415_OBSERVER.tolist()]}
        result = sequence(task)
        self.assertEqual(result["stages"], ["left_view", "observe_again"])
        self.assertNotIn("right_transfer", result)
        self.assertFalse(result["motion_authority"])
        task.align.assert_not_called()
        task.pickup.assert_not_called()
        task.transfer.assert_not_called()

    def test_lift_only_rejects_bad_options_before_ssh(self):
        from preview import main

        with patch("station.acquire") as acquire, patch("sys.stderr"):
            for flags in (
                ["scan", "--lift-only"],
                ["scan", "--encoders", "--lift-only", "--challenge"],
                ["scan", "--encoders", "--lift-only", "--mount", "other.json"],
                ["survey", "--lift-only"],
            ):
                with patch("sys.argv", ["single-pouch", *flags]), self.assertRaises(SystemExit):
                    main()
            acquire.assert_not_called()

    def test_unpaired_chest_has_no_wrist_dependency(self):
        from geometry import decode
        from capture import CAMERAS

        sample = dict(
            camera1_serial=CAMERAS["camera1"],
            camera1_stamps=np.full(3, 10**9),
            camera1_size=[8, 10],
            camera1_K=np.eye(3),
            camera1_D=np.zeros(5),
            camera1_model="plumb_bob",
            camera1_jpeg=cv2.imencode(".jpg", np.zeros((8, 10, 3), "u1"))[1],
            camera1_depth=cv2.imencode(".png", np.full((8, 10), 400, "u2"))[1],
        )
        self.assertAlmostEqual(decode(sample, "camera1", paired=False)[1][0, 0], 0.4)
        with self.assertRaises(KeyError):
            decode(sample, "camera1")

    def test_direct_uses_exact_posture(self):
        task = self.task()
        task.valid.return_value = True
        result = Planning.lift(task)
        self.assertEqual(result["strategy"], "DIRECT")
        self.assertTrue(result["aim_requires_new_frame"])
        self.assertGreater(result["validated_samples"], 500)
        np.testing.assert_allclose(result["path"][-1], D415_OBSERVER)
        task.plan.assert_not_called()

    def test_obstruction_uses_same_goal_or_holds(self):
        task = self.task()
        task.valid.side_effect = lambda side, q: not (0.7 < q[3] < 0.8 and q[0] < 0.23)
        middle = D415_OBSERVER.copy()
        middle[3] = 0.5
        task.plan.return_value = np.asarray([np.zeros(7), middle, D415_OBSERVER])
        result = Planning.lift(task)
        self.assertEqual(result["strategy"], "REPLAN")
        self.assertGreater(result["direct_blocked"], 0)
        task.plan.return_value = np.asarray([np.zeros(7), D415_OBSERVER])
        result = Planning.lift(task)
        self.assertEqual(result["strategy"], "HOLD")
        self.assertNotIn("path", result)

    def test_restore_scene_on_unavailable_plan(self):
        task = self.task()
        task.lift.side_effect = RuntimeError("unavailable")
        with self.assertRaises(RuntimeError):
            Planning.view(task)
        self.assertEqual(task.update.call_count, 2)
        task.update.assert_called_with({})

    def test_alignment_needs_raised_print_and_verified_mount(self):
        task = self.task()
        task.req["raised_target_ray"] = [0.2, 0.0, 1.0]
        self.assertEqual(Planning.align(task)["strategy"], "HOLD")
        task.req["raised_target_ray"] = [0.01, 0.0, 1.0]
        self.assertEqual(Planning.align(task)["strategy"], "KEEP")
        task.ik.assert_not_called()
        task.req.update(
            raised_target_ray=[0.2, 0.0, 1.0],
            hand_from_wrist=np.eye(4).tolist(),
            measured_raised_view={"hand_lift_m": 0.18},
        )
        task.ik.return_value = np.zeros(7)
        task.valid.return_value = True
        result = Planning.align(task)
        self.assertEqual(result["strategy"], "RECHECK")
        self.assertGreater(task.ik.call_args.args[1][0, 2], 0)
        task.align.return_value = result
        seq = sequence(task)
        task.pickup.assert_not_called()
        self.assertIn("hold", seq["left_view"])
        task.valid.return_value = False
        self.assertNotIn("path", Planning.align(task))

    def test_mock_keeps_left_only_and_measured_start(self):
        joints = "".join(
            f'<joint name="{j}"><state_interface name="position"><param name="initial_value">0</param></state_interface></joint>'
            for j in LEFT
        )
        xml = f"""<robot><ros2_control name="openarm_left_hardware_interface"><hardware><plugin>native</plugin><param name="arm_prefix">left_</param><param name="can_interface">can1</param></hardware>{joints}</ros2_control><ros2_control name="openarm_right_hardware_interface"><hardware><plugin>native</plugin></hardware></ros2_control></robot>"""
        initial = dict.fromkeys(LEFT, 0.015)
        out = mock_description(xml, initial)
        self.assertNotIn("native", out)
        self.assertNotIn("right", out)
        self.assertNotIn("can1", out)
        self.assertIn("mock_components/GenericSystem", out)
        self.assertEqual([float(x.text) for x in ET.fromstring(out).findall(".//param")], [0.015] * 8)
        with self.assertRaises(ValueError):
            mock_description(xml.replace("can1", "can0"), initial)


class Viewer(unittest.TestCase):
    def test_unmatched_or_blocked_trace_hidden(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "plan.json"
            pts = [[0.1, 0.2, 0.3], [0.1, 0.2, 0.4]]
            view = {"hand_trace_m": pts}
            info = dict(motion_authority=False, capture_sha256="a", left_view=view)
            file.write_text(json.dumps(info))
            self.assertEqual(trace_for(file, "a"), pts)
            self.assertEqual(trace_for(file, "another"), [])
            view["hold"] = ["invalid pose"]
            file.write_text(json.dumps(info))
            self.assertEqual(trace_for(file, "a"), [])
            file.write_text("{")
            self.assertEqual(trace_for(file, "a"), [])

    def test_rgb_packet_and_disconnect(self):
        frames = [None, None]
        jpg = cv2.imencode(".jpg", np.zeros((8, 10, 3), "u1"))[1].tobytes()

        def packet(i, t):
            return struct.pack("!BQI", i, t, len(jpg)) + jpg

        receive(io.BytesIO(packet(1, 501) + packet(1, 500)), frames)
        self.assertIsNone(frames[0])
        self.assertEqual(frames[1][1], 501)
        self.assertEqual(frames[1][2].shape, (8, 10, 3))
        with self.assertRaises(ValueError):
            receive(io.BytesIO(packet(2, 502)), frames)

    def test_different_capture_or_invalid_volume_rejected(self):
        with tempfile.TemporaryDirectory() as root, patch("map_viewer.station.digest", return_value="a"):
            folder = Path(root)
            for capture, n in [("b", int(np.prod(GRID))), ("a", 2), ("a", int(np.prod(GRID)) + 1)]:
                labels = base64.b64encode(zlib.compress(bytes(n))).decode()
                info = json.dumps(dict(shape=GRID, capture_sha256=capture))
                (folder / "gpu.log").write_text(f"TEMPORAL_LABELS {labels}\nTEMPORAL_RESULT {info}\n")
                with self.assertRaises(ValueError):
                    read_map(folder)


class PlacementView(unittest.TestCase):
    def test_prefers_valid_visible_endpoint_and_checks_lift(self):
        task = Mock()
        task.req = dict(active=True, slots=[[0, 0, .5]], scene={"occupied_center_m": [.02, 0, .5]},
                        wrist_rgb=dict(K=[[80, 0, 320], [0, 80, 180], [0, 0, 1]],
                                       size=[360, 640], hand_from_wrist=np.eye(4)))
        task.limits = np.tile([-3., 3.], (14, 1))
        task.fk.side_effect = lambda side, q, link: pose(np.eye(3), [q[0], q[1], 0.])
        task.valid.side_effect = lambda side, q: q[0] <= .41
        task.placement_view.side_effect = lambda: Planning.placement_view(task)
        task.lift.return_value = {"path": [[0] * 7]}
        view = Planning.view(task)
        goal, = task.lift.call_args.args
        self.assertAlmostEqual(goal[0], D415_OBSERVER[0] + .12)
        self.assertGreater(view["projection"]["edge_px"], 0)
        task.req["slots"] = [[0, 0, -.5]]
        self.assertIsNone(Planning.placement_view(task))

    def test_shifted_scene_cannot_certify_fixed_shelf(self):
        from placement_replay import compare_deck

        for bottom, overlap in ((.204, False), (.181, True)):
            trial = {}
            compare_deck(trial, {"right_transfer": {"placed": [[0., 0., bottom]]}}, .2)
            self.assertEqual(trial["fixed_deck_overlap"], overlap)
            self.assertAlmostEqual(trial["fixed_deck_gap_mm"], (bottom - .2) * 1000)
