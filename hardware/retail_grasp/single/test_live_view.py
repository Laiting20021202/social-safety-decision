"""ROS-free checks of stream provenance, calibrated geometry and display state."""

import base64
import io
import json
import struct
import tempfile
import time
import unittest
import zlib
from pathlib import Path

import numpy as np
from live_view import (
    GRID,
    ControlFeed,
    OnlineMap,
    decode_map,
    nearest_joints,
    positions,
)
from map_viewer import receive
from route_view import Scene, hand_boxes, overlap, wireframe

from route import JOINTS, LEFT_FINGER


def encode(a):
    return base64.b64encode(zlib.compress(a.tobytes())).decode()


class Stream(unittest.TestCase):
    def test_grasp_test_rviz_status_matches_published_boolean(self):
        scene = Scene("this-run")
        self.assertIsNone(scene.hand_stop)
        for state in (False, True, False):
            scene.update({"event": "grasp_test_hand_stop", "stopped": state})
            self.assertIs(scene.hand_stop, state)

    def test_invalid_display_uv_cannot_prevent_a_control_scene_publication(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from live_view import display_map

        xyz = np.array([[.2,.1,.3],[.3,.1,.4]])
        robot = SimpleNamespace(ownership=lambda points,*_: [np.zeros(len(points),bool)]*4)
        world = SimpleNamespace(origin=np.zeros(3),update=Mock(return_value=dict(scale=1.,boxes_mm=[])))
        with tempfile.TemporaryDirectory() as directory:
            feed = ControlFeed(Path(directory),'this-run')
            for invalid in (None,'invalid base64',encode(np.array([1],dtype='<i2'))):
                decoded = dict(surface=(xyz,np.zeros_like(xyz,dtype='u1')),
                               fixtures=(xyz[:0],None),pouches=(xyz[:0],None))
                with patch('live_view.decode_map',return_value=decoded):
                    result = display_map({'source_uv':invalid},42,None,[0.]*16,robot,world,
                                         controlled=True,context=(1,None,None),export_geometry=True)
                feed.publish(1,result['metric'])
                self.assertEqual(json.loads((Path(directory)/'control-scene.json').read_text())['context'],1)
                self.assertEqual(result['display_geometry'][1],invalid)

    def test_preview_bridges_gpu_interval_only_for_current_matching_track(self):
        from relative_boxes import preview_objects
        obj = (0, 1, [0, 0, 0], [.2, .1, .1])
        ids = [[0, 1, 370, 152]]
        latest = (10., 1_000_000_000, dict(objects=[obj], centers=ids), 651.)
        labels = dict(arrival=11.5, stamps=[2_500_000_000], ids=ids)
        self.assertEqual(preview_objects(latest, labels, 11.6), [obj])
        for change in (dict(ids=[]), dict(ids=[[0, 2, 370, 152]]),
                       dict(ids=[[0, 1, 390, 152]]), dict(arrival=11.),
                       dict(stamps=[999_999_999])):
            self.assertFalse(preview_objects(latest, {**labels, **change}, 11.6))
        self.assertFalse(preview_objects(latest, {**labels, "arrival": 12.5}, 12.5))

    def test_held_pouch_replaces_only_the_projected_detection(self):
        from relative_boxes import draw, held_track
        from visualization_msgs.msg import MarkerArray
        scene = Scene("this-run")
        pose = np.eye(4)
        pose[2, 3] = .6
        event = dict(event="held_pouch_pose", capture_sha256="old", tip_from_pouch=pose.tolist())
        scene.update(event)
        self.assertIsNone(scene.held)
        scene.update(dict(event, capture_sha256="this-run"))
        scene.update(dict(event="reached", name="lift"))
        self.assertTrue(scene.picked_up)
        chest = dict(K=[[300,0,320],[0,300,180],[0,0,1]], size=[360,640], base_from_chest=np.eye(4))
        labels = dict(rectangles=[[0,0,7,300,165,40,30], [0,0,8,500,150,30,40]])
        track = held_track(scene.held, chest, labels)
        self.assertEqual(track, 7)
        markers = MarkerArray()
        objects = [(0, i, np.zeros(3), np.ones(3)) for i in (7, 8)]
        draw(markers, objects, held=scene.held, track_id=track)
        self.assertEqual([m.text for m in markers.markers if m.text], ["Pouch P8", "HELD / FK P7"])
        labels["rectangles"].append([0,0,9,290,164,42,40])
        self.assertIsNone(held_track(scene.held, chest, labels))
        cropped = pose.copy()
        cropped[0, 3] = .66
        edge = dict(rectangles=[[0,0,8,300,165,40,30], [0,0,7,560,90,80,180]])
        self.assertEqual(held_track(cropped, chest, edge), 7)
        scene.update(dict(event="hand_route_hold"))
        self.assertIn("PAUSED", scene.label)
        scene.update(dict(event="hand_route_recheck"))
        self.assertIn("revalidating", scene.label)
        scene.update(dict(event="held_pouch_pose", capture_sha256="this-run", time=1., tip_from_pouch=pose.tolist()))
        self.assertIsNone(scene.pouch_pose(np.eye(4), 900_000_000))
        np.testing.assert_allclose(scene.pouch_pose(np.eye(4), 1_100_000_000), pose)
        scene.update(dict(event="interrupted"))
        np.testing.assert_allclose(scene.pouch_pose(cropped, 1_200_000_000), pose)
        scene.update(dict(event="gripper_open_verified"))
        self.assertIsNone(scene.held)

    def test_control_feed_binds_payload_to_capture_and_exposure(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "active-data"
            folder.mkdir()
            control = ControlFeed(folder, "this-run")
            self.assertIsNone(control.state(2_000_000_000))
            log = folder.parent / "events.log"
            with log.open("w") as stream:
                stream.write(
                    json.dumps(
                        {
                            "event": "temporal_context",
                            "capture_sha256": "other-run",
                            "context": 5,
                            "time": 1.0,
                            "bag": None,
                        }
                    )
                    + "\n"
                )
                stream.write(
                    json.dumps(
                        {
                            "event": "temporal_context",
                            "capture_sha256": "this-run",
                            "context": 1,
                            "time": 1.0,
                            "bag": np.eye(4).tolist(),
                        }
                    )
                )
            self.assertIsNone(control.state(2_000_000_000))
            with log.open("a") as stream:
                stream.write("\n")
            self.assertIsNone(control.state(999_999_999))
            context, bag, _ = control.state(1_000_000_001)
            np.testing.assert_array_equal(bag, np.eye(4))
            control.publish(context, {"stamp_ns": 1_000_000_001, "boxes_mm": []})
            item = json.loads((folder / "control-scene.json").read_text())
            self.assertEqual((item["context"], item["capture_sha256"]), (1, "this-run"))

    def test_filter_matches_the_exposure_instead_of_the_latest_pose(self):
        history = [
            (1.0, 100_000_000, dict.fromkeys((*JOINTS, LEFT_FINGER), 0.1)),
            (2.0, 400_000_000, dict.fromkeys((*JOINTS, LEFT_FINGER), 0.5)),
        ]
        self.assertEqual(nearest_joints(history, 125_000_000), [0.1] * 16)
        self.assertIsNone(nearest_joints(history, 200_000_000))

    def test_fresh_map_requires_matched_inference_and_exact_volume(self):
        item = {
            "stamp_ns": 123,
            "xyz_mm": encode(np.array([[140, 20, 310]], "<i2")),
            "rgb": encode(np.array([1, 2, 3], "u1")),
            "labels": encode(np.zeros(GRID, "u1")),
        }
        live = decode_map(item, 123)
        np.testing.assert_allclose(live["surface"][0], [[0.14, 0.02, 0.31]])
        with self.assertRaises(ValueError):
            decode_map(item, 124)
        for size in (-1, 1):
            item["labels"] = encode(np.zeros(int(np.prod(GRID)) + size, "u1"))
            with self.assertRaises(ValueError):
                decode_map(item, 123)
        obj = OnlineMap.__new__(OnlineMap)
        obj.latest = (time.monotonic() - 2, 123, live, 240.0)
        self.assertIsNone(obj.fresh())
        obj.latest = (time.monotonic(), 124, live, 240.0)
        self.assertEqual(obj.fresh()[1], 124)

    def test_joints_are_optional_complete_finite_and_monotonic(self):
        q = dict.fromkeys((*JOINTS, LEFT_FINGER), 0.1)
        frames = [None] * 3
        data = json.dumps(q).encode()

        def packet(ns):
            return struct.pack("!BQI", 2, ns, len(data)) + data

        receive(io.BytesIO(packet(17) + packet(16) + packet(18)[:-1]), frames)
        self.assertEqual(frames[2][1:], (17, q))
        for value in (None, float("inf"), "0.2"):
            with self.assertRaises(ValueError):
                positions({**q, LEFT_FINGER: value})
        del q[LEFT_FINGER]
        with self.assertRaises(ValueError):
            positions(q)

    def test_world_observations_and_optical_sweep_share_the_same_transform(self):
        pose = np.eye(4)
        pose[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        pose[:3, 3] = [0.1, 0, 0.3]
        chest = {"base_from_chest": pose}
        boxes = [[-50, -30, 390, 50, 30, 410]]
        surface = np.array([[0.5, 0, 0.30], [0.34, 0, 0.3], [0.5, 0.18, 0.3]])
        np.testing.assert_allclose(overlap(chest, boxes, surface), surface[:1])
        self.assertEqual(len(wireframe(hand_boxes(chest, boxes))), 24)
        with self.assertRaises(ValueError):
            list(hand_boxes(chest, [[2, 0, 0, 1, 1, 1]]))

    def test_live_path_obstacle_then_checked_detour_and_cleanup(self):
        scene = Scene("a")
        path = {
            "event": "active_path",
            "capture_sha256": "a",
            "trace": [[0, 0, 0], [0, 0, 0.1]],
            "phase": "carry",
        }
        with tempfile.TemporaryDirectory() as temp:
            events = Path(temp) / "events.log"
            events.write_text(json.dumps(path))
            self.assertEqual(scene.read(events)[1], [])
            with events.open("a") as log:
                log.write("\n")
            self.assertEqual(scene.read(events)[1], path["trace"])
            restarted = Scene("a")
            restarted.attach(events)
            self.assertEqual(restarted.read(events)[1], [])
            self.assertEqual(scene.read(events)[1], path["trace"])
            box = [210, 50, 10, 20]
            scene.update(
                {"event": "active_obstruction_hold", "rgb_change": {"bbox_xywh": box}}
            )
            self.assertFalse(scene.trace)
            self.assertEqual(scene.region, box)
            scene.update({"event": "active_obstacle_replan", "bbox_xywh": box})
            detour = [[0, 0, 0], [0.1, 0.1, 0.05], [0, 0, 0.1]]
            scene.update({**path, "trace": detour, "keepout": box})
            self.assertEqual(scene.trace, detour)
            self.assertEqual(scene.keepout, box)
            scene.update({"event": "interrupted"})
            self.assertFalse(scene.trace)
            self.assertIsNone(scene.keepout)
            scene.update({**path, "capture_sha256": "old"})
            self.assertFalse(scene.trace)
