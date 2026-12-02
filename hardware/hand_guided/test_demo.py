"""Offline regression tests, including real ROS 2 traffic in a loopback test domain."""
import json
import hashlib
import os
from pathlib import Path
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import rclpy
from controller_manager_msgs.msg import ControllerState, HardwareComponentState, HardwareInterface
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
from lifecycle_msgs.msg import State
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import String
from xml.etree import ElementTree as ET

from dataset import BASE, JOINTS, TIP, VIEWS, Session, accepted_bags, review_video, training_pairs
import motor_watch
from motor_watch import decode_reply
from observe import Model, MotorWatch, Observer, arm_poses, images, measured_positions, verify_inventory
from record import preview_status, rgbd_preview, run
from site_capture import copy_session, finish_copy


def model_xml():
    robot = ET.Element("robot", name="fixture")
    ET.SubElement(robot, "link", name="world")
    def joint(name, parent, child, kind, xyz):
        ET.SubElement(robot, "link", name=child)
        j = ET.SubElement(robot, "joint", name=name, type=kind)
        ET.SubElement(j, "parent", link=parent)
        ET.SubElement(j, "child", link=child)
        ET.SubElement(j, "origin", xyz=xyz)
        ET.SubElement(j, "axis", xyz="0 0 1")
    joint("base", "world", BASE, "fixed", "1 2 3")
    for side, y in (("left", ".2"), ("right", "-.2")):
        prefix = "openarm_" + side + "_"
        parent = prefix + "link0"
        joint(prefix + "mount", BASE, parent, "fixed", "0 " + y + " 0")
        for i in range(1, 8):
            child = prefix + f"link{i}"
            joint(prefix + f"joint{i}", parent, child, "revolute", ".1 0 0")
            parent = child
        joint(prefix + "tip", parent, TIP[side], "fixed", ".1 0 0")
        joint(prefix + "finger_joint1", parent, prefix + "left_finger", "prismatic", "0 0 0")
    return ET.tostring(robot, encoding="unicode")


def camera_messages(stamp, view="left"):
    pixel = [200, 30, 5] if view == "left" else [40, 90, 170]
    rgb = Image(height=12, width=16, step=48, encoding="rgb8", data=bytes(pixel) * 192)
    depth = Image(height=12, width=16, step=32, encoding="16UC1", is_bigendian=1,
                  data=struct.pack(">H", 975 if view == "left" else 820) * 192)
    info = CameraInfo(height=12, width=16, k=[30., 0., 8., 0., 30., 6., 0., 0., 1.])
    info.distortion_model = "plumb_bob"
    for m in (rgb, depth, info):
        m.header.stamp = stamp
        m.header.frame_id = view + "_color_optical_frame"
    return rgb, depth, info


def inventory():
    controllers = [ControllerState(name="joint_state_broadcaster", state="active",
                                   type="joint_state_broadcaster/JointStateBroadcaster"),
                   ControllerState(name="right_joint_trajectory_controller", state="inactive")]
    hardware = []
    for side in ("left", "right"):
        position = [HardwareInterface(name=j + "/position", is_available=True)
                    for j in JOINTS if j.startswith("openarm_" + side)]
        hardware.append(HardwareComponentState(name=f"openarm_{side}_hardware",
                        class_type="openarm_right_curl/RightArm", state=State(label="active"),
                        state_interfaces=position + [HardwareInterface(name=n + "/" + channel, is_available=True)
                        for n in JOINTS if n.startswith("openarm_" + side + "_joint") for channel in ("velocity", "effort")],
                        command_interfaces=position[:1]))
    return controllers, hardware


class Signals(unittest.TestCase):
    def test_known_camera_writer_survives_lost_ros_graph_names(self):
        from camera_domains import CameraRelay
        read, write = MagicMock(), MagicMock()
        write.get_name.return_value = 'teach_rgbd_d415'
        read.get_name.return_value = 'teach_read_camera1'
        sensor = SimpleNamespace(node_name='camera1',node_namespace='/camera',endpoint_gid=[1,2,3])
        out = SimpleNamespace(node_name='teach_rgbd_d415',node_namespace='/',endpoint_gid=[4,5,6])
        read.get_publishers_info_by_topic.return_value = [sensor]
        write.get_publishers_info_by_topic.return_value = [out]
        relay = CameraRelay(read,write,'camera1','d415')
        relay.check()
        self.assertTrue(relay.good)
        sensor.node_name, sensor.node_namespace = '_NODE_NAME_UNKNOWN_', '_NODE_NAMESPACE_UNKNOWN_'
        relay.check()
        self.assertTrue(relay.good)
        sensor.endpoint_gid = [8,9,1]
        relay.check()
        self.assertFalse(relay.good)
        read.get_publishers_info_by_topic.return_value = [sensor,sensor]
        relay.check()
        self.assertFalse(relay.good)

    def test_depth_assist_preserves_raw_images_and_handles_missing_depth(self):
        color = np.zeros((40, 60, 3), np.uint8)
        chest = np.zeros((40, 60), np.uint16)
        left = np.full_like(chest, 487)
        with patch("record.tile", wraps=__import__("dataset").tile) as draw:
            output = rgbd_preview({"chest": (color, chest, {}), "left": (color, left, {})})
            labels = [call.args[1] for call in draw.call_args_list]
            self.assertTrue(any("no depth" in name for name in labels))
            self.assertTrue(any("0.487 m" in name for name in labels))
            self.assertGreater(output.shape[0], 500)
        self.assertFalse(color.any())
        self.assertFalse(chest.any())
        self.assertTrue((left == 487).all())

    def test_preview_distinguishes_waiting_from_saved_frames(self):
        image = np.zeros((34, 300, 3), np.uint8)
        session = SimpleNamespace(continuous=False, stream=None, phase="carry", meta={"completed_bags": 0, "frames": 17})
        with patch("record.cv2.putText") as label:
            out = preview_status(image, session, False)
            self.assertIn("PREVIEW ONLY", label.call_args.args[1])
            self.assertGreater(out.shape[0], image.shape[0])
            preview_status(image, session, True)
            self.assertIn("0 frames saved", label.call_args.args[1])
            session.stream = object()
            preview_status(image, session, True)
            self.assertIn("17 frames saved", label.call_args.args[1])
            self.assertIn("placed and released", label.call_args.args[1])

    def test_local_manifest_is_copied_only_after_the_rgbd_files(self):
        with patch("site_capture.subprocess.run") as invoke:
            copy_session("can-host", ".local/state/round", Path("/saved/round"), "record")
            commands = [call.args[0] for call in invoke.call_args_list]
            self.assertIn("--exclude=/session.json", commands[-2])
            self.assertIn("--include=/session.json", commands[-1])
            self.assertIn("--exclude=*", commands[-1])
            self.assertEqual(commands[-1][-2:], commands[-2][-2:])

    def test_interrupting_copy_leaves_the_transfer_worker_alive(self):
        with tempfile.TemporaryDirectory() as tmp, patch("site_capture.subprocess.Popen") as spawn:
            worker = spawn.return_value
            worker.wait.side_effect = KeyboardInterrupt()
            self.assertFalse(finish_copy("can-host", "session", Path(tmp), "record"))
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])
            worker.terminate.assert_not_called()
            worker.kill.assert_not_called()

    def test_motor_frames_and_deadline(self):
        packet = bytearray(72)
        struct.pack_into("=IB", packet, 0, 0x17, 8)
        packet[8] = 7
        self.assertEqual(decode_reply(packet), (0x17, 0))
        packet[10] = 0x33
        self.assertIsNone(decode_reply(packet))
        packet[8] = 0x17
        self.assertEqual(decode_reply(packet[:16]), (0x17, 1))
        packet[8] = 9
        with self.assertRaises(ValueError):
            decode_reply(packet)
        watch = SimpleNamespace(last=(time.time_ns(), time.monotonic()), error=None)
        self.assertTrue(MotorWatch.ready(watch))
        watch.last = (time.time_ns() - 2_000_000_000, time.monotonic())
        with self.assertRaisesRegex(RuntimeError, "stale"):
            MotorWatch.ready(watch)

    def test_receive_only_watcher_rejects_enabled_motor(self):
        # Both sockets consume eight disabled replies, then the right gripper reports enabled.
        def fake_bus(enabled):
            sock = MagicMock()
            sock.__enter__.return_value = sock
            ids = list(range(0x11, 0x19))
            def receive(*_):
                i = ids.pop(0) if ids else 0x18
                status = int(enabled and sock.recvmsg.call_count > 8)
                packet = struct.pack("=IB3xB7x", i, 8, status * 16 + i - 0x10)
                ts = motor_watch.TIMESPEC.pack(*divmod(time.time_ns(), 10**9))
                return packet, [(motor_watch.socket.SOL_SOCKET, motor_watch.TIMESTAMPNS, ts)], 0, None
            sock.recvmsg.side_effect = receive
            return sock
        buses = [fake_bus(True), fake_bus(False)]
        with patch("motor_watch.socket.socket", side_effect=buses), patch(
                "motor_watch.select.select", return_value=(buses, [], [])), patch("builtins.print") as emitted:
            with self.assertRaisesRegex(ValueError, "can0 0x18: drive status 1"):
                motor_watch.watch()
        self.assertTrue("oldest_motor_stamp_ns" in json.loads(emitted.call_args.args[0]))
        for sock in buses:
            expected_filters = b"".join(struct.pack("=II", i, 0xC00007FF) for i in range(0x11, 0x19))
            sock.setsockopt.assert_any_call(motor_watch.socket.SOL_CAN_RAW,
                                            motor_watch.socket.CAN_RAW_FILTER, expected_filters)
            sock.send.assert_not_called()
            sock.sendto.assert_not_called()

    def test_controller_discovery_timeout_only_retries_before_first_inventory(self):
        clients, futures = [MagicMock(), MagicMock()], [MagicMock(), MagicMock()]
        for future in futures:
            future.done.return_value = False
        sent = time.monotonic() - 1.2
        node = SimpleNamespace(pending=(sent, futures), last_inventory=None, started=sent,
                               inventory_clients=clients)
        Observer.inspect(node)
        self.assertIsNone(node.pending)
        for client, future in zip(clients, futures):
            client.remove_pending_request.assert_called_once_with(future)
            future.cancel.assert_called_once_with()
        node.pending, node.last_inventory = (sent, futures), sent
        with self.assertRaisesRegex(RuntimeError, "inventory service timed out"):
            Observer.inspect(node)

    def test_spatial_frames_and_raw_rgbd(self):
        model = Model(model_xml())
        poses = arm_poses(model, [0.] * 16)
        np.testing.assert_allclose(poses["links_in_base"][TIP["right"]], [.8, -.2, 0, 0, 0, 0, 1], atol=1e-10)
        np.testing.assert_allclose(poses["right_tip_in_left_tip"], [0, -.4, 0, 0, 0, 0, 1], atol=1e-10)
        rotated = arm_poses(model, [np.pi / 2] + [0.] * 15)
        np.testing.assert_allclose(rotated["links_in_base"][TIP["right"]][:3], [.1, .5, 0], atol=1e-10)
        rgb, z16, info = camera_messages(Image().header.stamp)
        bgr, depth, _ = images(rgb, z16, info)
        np.testing.assert_array_equal(bgr[0, 0], [5, 30, 200])
        self.assertEqual(depth[0, 0], 975)
        z16.header.frame_id = "other"
        with self.assertRaises(ValueError):
            images(rgb, z16, info)

    def test_reject_claims_mock_and_missing_joints(self):
        cs, hs = inventory()
        verify_inventory(cs, hs)
        hs[1].command_interfaces[0].is_claimed = True
        with self.assertRaises(RuntimeError):
            verify_inventory(cs, hs)
        hs[1].command_interfaces[0].is_claimed = False
        hs[0].class_type = "mock_components/GenericSystem"
        with self.assertRaises(RuntimeError):
            verify_inventory(cs, hs)
        js = JointState(name=JOINTS[::-1], position=[float(i) for i in range(16)])
        self.assertEqual(measured_positions(js), list(reversed(range(16))))
        js.name[-1] = js.name[0]
        with self.assertRaises(ValueError):
            measured_positions(js)

    def test_no_training_for_missing_motion_or_interrupted_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            s = Session(folder, {"left": "/left", "chest": "/chest"}, {})
            rgb = np.zeros((3, 4, 3), np.uint8)
            depth = np.ones((3, 4), np.uint16)
            state = dict(q=[0.] * 16, **arm_poses(Model(model_xml()), [0.] * 16))
            def capture(t):
                s.capture({"left_rgb_ns": t, "joint_ns": t}, state, {v: (rgb, depth, {}) for v in VIEWS})
            for i in range(10):
                stamp = 1_000_000_000 + i * 50_000_000
                if i in (0, 3, 6, 9):
                    s.command("", stamp)
                capture(stamp)
            self.assertEqual(s.meta["attempts"][-1]["status"], "rejected")
            self.assertEqual(s.meta["completed_bags"], 0)
            stamp += 50_000_000
            s.command("start", stamp)
            capture(stamp)
            with self.assertRaisesRegex(RuntimeError, "frame gap"):
                capture(stamp + 800_000_000)
            s.close("interrupted")
            with self.assertRaises(ValueError):
                list(accepted_bags(folder))


class DemoGraph(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, ROS_DOMAIN_ID="178", ROS_LOCALHOST_ONLY="1",
                         RMW_IMPLEMENTATION="rmw_fastrtps_cpp")
        env.start()
        os.environ.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
        os.environ.pop("CYCLONEDDS_URI", None)
        self.addCleanup(env.stop)
        rclpy.init(domain_id=178)
        self.addCleanup(rclpy.try_shutdown)
        self.cameras = {v: Node(v, namespace="/camera") for v in VIEWS}
        self.robot_model = Node("robot_state_publisher")
        self.encoders = Node("joint_state_broadcaster")
        self.manager = Node("test_manager")
        self.executor = SingleThreadedExecutor()
        for node in (*self.cameras.values(), self.encoders, self.manager, self.robot_model):
            self.executor.add_node(node)
        self.ctrl, self.hw = inventory()

        def list_controllers(req, res):
            res.controller = self.ctrl
            return res

        def list_components(req, res):
            res.component = self.hw
            return res

        self.manager.create_service(ListControllers, "/controller_manager/list_controllers", list_controllers)
        self.manager.create_service(ListHardwareComponents, "/controller_manager/list_hardware_components", list_components)
        model_pub = self.robot_model.create_publisher(String, "/robot_description",
                          QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        model_pub.publish(String(data=model_xml()))
        self.publishers = {v: [node.create_publisher(typ, f"/camera/{v}/" + suffix, qos_profile_sensor_data)
                           for typ, suffix in zip((CompressedImage, CompressedImage, CameraInfo),
                           ("color/image_raw/compressed", "aligned_depth_to_color/image_raw/compressedDepth", "color/camera_info"))]
                           for v, node in self.cameras.items()}
        self.joints = self.encoders.create_publisher(JointState, "/joint_states", qos_profile_sensor_data)
        self.finger = .04
        self.angle = 0.
        self.send_joints = True
        self.drop_view = None
        self.cameras["left"].create_timer(.04, self.tick)
        self.encoders.create_timer(.012, self.tick_joints)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_graph)

    def tick(self):
        for v in VIEWS:
            if v == self.drop_view:
                continue
            stamp = self.cameras[v].get_clock().now().to_msg()
            rgb, depth, info = camera_messages(stamp, v)
            bgr, z16, _ = images(rgb, depth, info)
            color_packet = CompressedImage(header=rgb.header, format="rgb8; jpeg compressed bgr8",
                                           data=cv2.imencode(".jpg", bgr)[1].tobytes())
            depth_packet = CompressedImage(header=depth.header, format="16UC1; compressedDepth png",
                                           data=b"\0" * 12 + cv2.imencode(".png", z16)[1].tobytes())
            for pub, msg in zip(self.publishers[v], (color_packet, depth_packet, info)):
                pub.publish(msg)

    def tick_joints(self):
        if self.send_joints:
            q = [self.angle] + [0.] * 6 + [self.finger] + [0.] * 8
            js = JointState(name=JOINTS[::-1], position=q[::-1], velocity=[.031] * 16, effort=[.24] * 16)
            js.header.stamp = self.encoders.get_clock().now().to_msg()
            self.joints.publish(js)

    def close_graph(self):
        self.executor.shutdown()
        self.thread.join(2)
        for node in (*self.cameras.values(), self.encoders, self.manager, self.robot_model):
            node.destroy_node()

    def record_with_operator(self, folder, scenario, before_support=None, per_bag_marks=True):
        reader, writer = os.pipe()
        failures = []

        def await_condition(predicate):
            end = time.monotonic() + 8
            while not predicate():
                if time.monotonic() > end:
                    raise TimeoutError("Test operator timed out")
                time.sleep(.015)

        def operator():
            try:
                with os.fdopen(writer, "w", buffering=1) as pipe:
                    await_condition(lambda: (folder / "preview.jpg").is_file())
                    if before_support:
                        before_support(lambda cmd: print(cmd, file=pipe))
                    print("SUPPORTED", file=pipe)
                    await_condition(lambda: "onsite_support_confirmed_ns" in json.loads((folder / "session.json").read_text()))
                    scenario(lambda cmd: print(cmd, file=pipe), await_condition)
            except Exception as exc:
                failures.append(exc)

        script = threading.Thread(target=operator, daemon=True)
        script.start()
        args = SimpleNamespace(mode="record", chest_camera="/camera/chest", left_camera="/camera/left",
                               left_serial="left fixture", chest_serial="chest fixture", preview=False,
                               transport="compressed", can_host="offline-fixture", per_bag_marks=per_bag_marks)
        try:
            with os.fdopen(reader) as input_stream, patch("record.sys.stdin", input_stream):
                run(args, folder, SimpleNamespace(ready=lambda: True, confirmed_after=lambda stamp: True))
        finally:
            script.join(9)
            if failures:
                raise failures[0]

    def test_waiting_operator_can_resume_after_preview_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def gap(mark):
                self.drop_view = "chest"
                time.sleep(.75)
                mark("SUPPORTED")
                time.sleep(.12)
                self.assertNotIn("onsite_support_confirmed_ns", json.loads((folder / "session.json").read_text()))
                self.drop_view = None
                time.sleep(.25)
            with self.assertRaisesRegex(RuntimeError, "operator ended"):
                self.record_with_operator(folder, lambda mark, wait: mark("quit"), before_support=gap)

    def test_single_continuous_three_bag_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def scenario(mark, wait):
                path = folder / "frames.jsonl"
                wait(lambda: path.is_file() and len(path.read_text().splitlines()) >= 3)
                for index in range(3):
                    self.finger, self.angle = .01, .2 + index * .05
                    wait(lambda: json.loads(path.read_text().splitlines()[-1])["q"][7] == .01)
                    self.finger = .04
                    wait(lambda: json.loads(path.read_text().splitlines()[-1])["q"][7] == .04)
                mark("")
            self.record_with_operator(folder, scenario, per_bag_marks=False)
            manifest = json.loads((folder / "session.json").read_text())
            self.assertEqual((manifest["version"], manifest["status"], manifest["completed_bags"]), (3, "complete", 3))
            self.assertEqual([e["mark"] for e in manifest["attempts"][0]["events"]], ["start", "finish"])
            pairs = list(training_pairs(folder))
            self.assertEqual(len(pairs), manifest["frames"] - 1)
            self.assertTrue(all(p["bag"] is None and p["phase"] == "continuous" for p in pairs))
            self.assertTrue((folder / "review.jpg").is_file())
            review_video(folder)
            self.assertTrue((folder / "review.mp4").is_file())

    def test_three_bags_and_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def scenario(mark, wait):
                def manifest():
                    return json.loads((folder / "session.json").read_text())
                mark("start")
                wait(lambda: len(manifest()["attempts"]) == 1 and manifest()["attempts"][-1]["events"])
                mark("redo")
                wait(lambda: manifest()["attempts"][-1]["status"] == "rejected")
                for bag in (1, 2, 3):
                    mark("start")
                    path = folder / "frames.jsonl"
                    wait(lambda: len(manifest()["attempts"]) == bag + 1 and manifest()["attempts"][-1]["events"])
                    start = manifest()["attempts"][-1]["start_frame"]
                    wait(lambda: len(path.read_text().splitlines()) >= start + 4)
                    self.finger, self.angle = .01, .20
                    wait(lambda: json.loads(path.read_text().splitlines()[-1])["q"][7] == .01)
                    mark("grasp")
                    wait(lambda: manifest()["attempts"][-1]["events"][-1]["mark"] == "grasp")
                    self.angle = .38
                    time.sleep(.15)
                    self.finger = .04
                    wait(lambda: json.loads(path.read_text().splitlines()[-1])["q"][7] == .04)
                    mark("place")
                    wait(lambda: manifest()["attempts"][-1]["events"][-1]["mark"] == "place")
                    self.angle = 0.
                    time.sleep(.16)
                    mark("done")
                    wait(lambda: manifest()["completed_bags"] == bag)
                    if bag < 3:
                        time.sleep(.14)
            self.record_with_operator(folder, scenario)
            bags = list(accepted_bags(folder))
            self.assertEqual(len(bags), 3)
            pairs = list(training_pairs(folder))
            self.assertEqual(len(pairs), sum(len(rows) - 1 for _, _, rows in bags))
            for pair in pairs:
                for view, expected_depth, expected_bgr in (("left", 975, [5, 30, 200]), ("chest", 820, [170, 90, 40])):
                    files = pair["views"][view]
                    self.assertEqual(cv2.imread(str(files["depth"]), -1)[0, 0], expected_depth)
                    np.testing.assert_allclose(cv2.imread(str(files["rgb"]))[0, 0], expected_bgr, atol=5)
                self.assertEqual((pair["q"].shape, pair["action_next_right_q"].shape), ((16,), (8,)))
                self.assertTrue(0 < pair["dt_s"] <= .4)
                self.assertEqual(pair["effort"][0], .24)
                self.assertIsNone(pair["effort"][7])
                self.assertIn(TIP["right"], pair["links_in_base"])
            raw = [json.loads(line) for line in (folder / "joints.jsonl").read_text().splitlines()]
            meta = json.loads((folder / "session.json").read_text())
            timeline = [json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()]
            self.assertEqual(meta["frames"], len(timeline))
            self.assertTrue(any(r["phase"] == "between_bags" and r["bag"] is None for r in timeline))
            self.assertEqual(len(raw), meta["raw_joint_messages"])
            self.assertGreater(len(raw), len(pairs))
            self.assertEqual(meta["robot_description_sha256"], hashlib.sha256((folder / "robot.urdf").read_bytes()).hexdigest())
            self.assertTrue((folder / "review.jpg").is_file())
            review_video(folder)
            video = cv2.VideoCapture(str(folder / "review.mp4"))
            try:
                self.assertTrue(video.read()[0])
                expected_frames = round((timeline[-1]["stamps"]["left_rgb_ns"] - timeline[0]["stamps"]["left_rgb_ns"]) * 15e-9) + 1
                self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), expected_frames)
            finally:
                video.release()

    def check_interruption(self, failure, expected):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def scenario(mark, wait):
                mark("start")
                wait(lambda: (folder / "frames.jsonl").is_file())
                failure()
                time.sleep(.8)
            with self.assertRaisesRegex(RuntimeError, expected):
                self.record_with_operator(folder, scenario)
            self.assertEqual(json.loads((folder / "session.json").read_text())["status"], "incomplete")
            with self.assertRaises(ValueError):
                list(training_pairs(folder))

    def test_controller_takes_ownership(self):
        self.check_interruption(lambda: setattr(self.ctrl[1], "state", "active"), "Controller")

    def test_missing_chest_view(self):
        self.check_interruption(lambda: setattr(self, "drop_view", "chest"), "Lost synchronized")

    def test_sensor_outage(self):
        self.check_interruption(lambda: setattr(self, "send_joints", False), "Lost synchronized")


if __name__ == "__main__":
    unittest.main()
