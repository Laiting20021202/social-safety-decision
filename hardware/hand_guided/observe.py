"""Read existing CAN evidence, ROS control inventory and synchronized RGB-D/encoders."""
import json
import math
from pathlib import Path
import hashlib
import re
import subprocess
import sys
import threading
import time
from typing import NamedTuple

import message_filters
import numpy as np
from controller_manager_msgs.srv import ListControllers, ListHardwareComponents
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import String
from scipy.spatial.transform import Rotation

from dataset import BASE, JOINTS, TIP, VIEWS, write_json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from hardware.guarded_curl.frames import decode as decode_compressed
from hardware.retail_grasp.kinematics import Model

CAMERA_SLOP = .012
SLOP = .040
MAX_SAMPLE_AGE = .45


def python_on(host):
    if host == "local":
        return [sys.executable, "-u", "-"]
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.@-]*", host):
        raise ValueError("Invalid CAN host alias")
    return ["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
            "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2", host, "python3 -u -"]


def preflight(host, folder):
    collector = HERE.parents[1] / ".agents/skills/openarm-can-diagnostics/scripts/can_preflight.py"
    # Stream the repository collector to the CAN host. Leave the evidence on the recorder host.
    program = ("import json\nmod = {'__name__': 'can_preflight'}\n"
               f"exec({collector.read_text()!r}, mod)\n"
               "names = mod['run'](['docker','ps','--format','{{.Names}}'])['stdout'].splitlines()\n"
               "gateway = 'laiting-openarm-gateway' if 'laiting-openarm-gateway' in names else None\n"
               "print(json.dumps(mod['collect'](['can0', 'can1'], .6, container=gateway)))\n")
    output = subprocess.run(python_on(host), input=program, capture_output=True, text=True, timeout=55)
    if output.returncode:
        raise RuntimeError(f"CAN host {host}: {output.stderr.strip()}")
    report = json.loads(output.stdout)
    write_json(folder / "can-preflight.json", report)
    print(f"CAN host {report['host']} · {report['summary']['assessment']}", flush=True)
    if report["summary"]["exit_code"]:
        issues = [(f["interface"], f["code"]) for f in report["summary"]["findings"] if f["level"] != "info"]
        raise RuntimeError(f"CAN preflight: {issues}. Check the existing encoder gateway on {host}.")


class MotorWatch:
    def __init__(self, host):
        self.last = None
        self.error = None
        self.proc = subprocess.Popen(python_on(host), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            self.proc.stdin.write((HERE / "motor_watch.py").read_text())
            self.proc.stdin.close()
        except BaseException:
            self.close()
            raise
        self.thread = threading.Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        try:
            for line in self.proc.stdout:
                data = json.loads(line)
                if "error" in data:
                    self.error = data["error"]
                    return
                self.last = (int(data["oldest_motor_stamp_ns"]), time.monotonic())
            self.error = "CAN feedback monitor disconnected"
        except (OSError, ValueError, KeyError) as exc:
            self.error = str(exc)

    def ready(self):
        if self.error:
            raise RuntimeError(self.error)
        if self.last is None:
            return False
        stamp, arrival = self.last
        if not -.05 <= (time.time_ns() - stamp) / 1e9 <= .5 or time.monotonic() - arrival > .35:
            raise RuntimeError("CAN heartbeat stale or NUC/recorder clocks disagree")
        return True

    def confirmed_after(self, stamp_ns):
        return self.ready() and self.last[0] > stamp_ns

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if hasattr(self, "thread"):
            self.thread.join(1)
        self.proc.stdout.close()


def verify_inventory(controllers, components):
    broadcaster = "joint_state_broadcaster"
    if not any(c.name == broadcaster and c.type == "joint_state_broadcaster/JointStateBroadcaster"
               and c.state == "active" for c in controllers):
        raise RuntimeError("The physical joint_state_broadcaster must be active")
    for c in controllers:
        if c.claimed_interfaces or (c.name != broadcaster and c.state not in ("inactive", "unconfigured")):
            raise RuntimeError(f"Controller {c.name} is {c.state}, claims {list(c.claimed_interfaces)}")
    sides = {f"openarm_{s}_hardware" for s in ("left", "right")}
    if {h.name for h in components} != sides or len(components) != 2:
        raise RuntimeError("Expected both project encoder hardware components")
    available = set()
    for h in components:
        if (h.class_type != "openarm_right_curl/RightArm" or h.state.label != "active"
                or any(i.is_claimed for i in h.command_interfaces)):
            raise RuntimeError(f"{h.name} is not an active, unclaimed project encoder component")
        expected = {n + "/position" for n in JOINTS if n.startswith(h.name.removesuffix("hardware"))}
        exported = {i.name for i in h.state_interfaces if i.is_available}
        if not expected <= exported:
            raise RuntimeError(f"Missing measured positions on {h.name}: {sorted(expected - exported)}")
        available.update(exported)
    return available


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 10**9 + stamp.nanosec


def measured_positions(msg):
    if len(msg.name) != len(msg.position) or len(set(msg.name)) != len(msg.name):
        raise ValueError("JointState has duplicate names or inconsistent array lengths")
    values = dict(zip(msg.name, msg.position))
    if not all(math.isfinite(values.get(n, math.nan)) for n in JOINTS):
        raise ValueError("Fresh positions required for both seven-axis arms and both grippers")
    return [values[n] for n in JOINTS]


def joint_state(msg, available):
    q = measured_positions(msg)

    def channel(name):
        values = getattr(msg, name)
        if values and len(values) != len(msg.name):
            raise ValueError(f"Malformed JointState {name} array")
        by_name = dict(zip(msg.name, values))
        return [by_name[n] if f"{n}/{name}" in available and math.isfinite(by_name.get(n, math.nan))
                else None for n in JOINTS]

    return dict(q=q, velocity=channel("velocity"), effort=channel("effort"))


def pose7(matrix):
    return [*matrix[:3, 3].tolist(), *Rotation.from_matrix(matrix[:3, :3]).as_quat().tolist()]


def arm_poses(model, q):
    frames = model.frames(dict(zip(JOINTS, q)))
    base_from_world = np.linalg.inv(frames[BASE])
    links = {name: pose7(base_from_world @ mat) for name, mat in frames.items()
             if name.startswith(("openarm_left_", "openarm_right_"))}
    for side in ("left", "right"):
        required = [f"openarm_{side}_link{i}" for i in range(8)] + [TIP[side]]
        if not all(name in links for name in required):
            raise ValueError(f"Live URDF lacks required {side} arm or fingertip frames")
    relative = np.linalg.solve(frames[TIP["left"]], frames[TIP["right"]])
    return dict(links_in_base=links, right_tip_in_left_tip=pose7(relative))


def images(color, depth, info):
    h, w = info.height, info.width
    frame = info.header.frame_id
    if not frame or not h or not w or any(m.header.frame_id != frame for m in (color, depth)):
        raise ValueError("Aligned RGB, depth and CameraInfo need the same optical frame")
    if isinstance(color, CompressedImage):
        rgb, z16 = decode_compressed(color, depth, info)
        bgr = rgb[:, :, ::-1]
    else:
        if any((m.height, m.width) != (h, w) for m in (color, depth)):
            raise ValueError("RGB, depth and calibration sizes disagree")
        if color.encoding not in ("rgb8", "bgr8") or depth.encoding != "16UC1":
            raise ValueError(f"Expected RGB8/BGR8 and RealSense 16UC1 depth, saw {color.encoding}/{depth.encoding}")
        for msg, pixel_bytes in ((color, 3), (depth, 2)):
            if msg.step < w * pixel_bytes or len(msg.data) != h * msg.step:
                raise ValueError("Image byte stride or payload does not match its dimensions")
        bgr = np.ndarray((h, w, 3), np.uint8, buffer=color.data, strides=(color.step, 3, 1))
        if color.encoding == "rgb8":
            bgr = bgr[:, :, ::-1]
        z16 = np.ndarray((h, w), ">u2" if depth.is_bigendian else "<u2",
                         buffer=depth.data, strides=(depth.step, 2))
    roi = info.roi
    calibration = dict(frame_id=frame, width=w, height=h, distortion_model=info.distortion_model,
                       k=list(info.k), d=list(info.d), r=list(info.r), p=list(info.p),
                       binning=[info.binning_x, info.binning_y],
                       roi=[roi.x_offset, roi.y_offset, roi.width, roi.height, roi.do_rectify])
    if (info.k[0] <= 0 or info.k[4] <= 0
            or not all(math.isfinite(x) for field in ("k", "d", "r", "p") for x in calibration[field])):
        raise ValueError("Color camera intrinsics unavailable")
    return np.ascontiguousarray(bgr), np.ascontiguousarray(z16, dtype=np.uint16), calibration


class CameraFrame(NamedTuple):
    color: Image | CompressedImage
    depth: Image | CompressedImage
    info: CameraInfo

    @property
    def header(self):
        return self.color.header


class Observer(Node):
    def __init__(self, cameras, transport, on_sample, on_joints):
        super().__init__("cod_hand_guided_recorder")
        self.on_sample = on_sample
        self.on_joints = on_joints
        self.available = None
        self.model = self.model_xml = self.model_hash = None
        self.create_subscription(String, "/robot_description", self.description,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.last_sample = None
        self.last_stamp = 0
        self.last_joint_stamp = 0
        self.last_inventory = None
        self.inventory_requested = 0.0
        self.pending = None
        self.started = time.monotonic()
        self.inventory_clients = [self.create_client(kind, "/controller_manager/" + name) for kind, name in
                         ((ListControllers, "list_controllers"), (ListHardwareComponents, "list_hardware_components"))]
        self.topics = []
        self.filters = []
        bundles = []
        color_suffix, depth_suffix, image_type = "", "", Image
        if transport == "compressed":
            color_suffix, depth_suffix, image_type = "/compressed", "/compressedDepth", CompressedImage
        for view in VIEWS:
            names = [cameras[view] + s for s in ("/color/image_raw" + color_suffix,
                     "/aligned_depth_to_color/image_raw" + depth_suffix, "/color/camera_info")]
            self.topics.extend(names)
            inputs = [message_filters.Subscriber(self, typ, name, qos_profile=qos_profile_sensor_data)
                      for typ, name in zip((image_type, image_type, CameraInfo), names)]
            bundle = message_filters.SimpleFilter()
            sync = message_filters.ApproximateTimeSynchronizer(inputs, queue_size=10, slop=CAMERA_SLOP)
            sync.registerCallback(lambda *msgs, b=bundle: b.signalMessage(CameraFrame(*msgs)))
            bundles.append(bundle)
            self.filters.extend([*inputs, sync, bundle])
        self.topics.append("/joint_states")
        self.joint_input = message_filters.Subscriber(self, JointState, "/joint_states", qos_profile=qos_profile_sensor_data)
        self.joint_input.registerCallback(self.raw_joints)
        self.sync = message_filters.ApproximateTimeSynchronizer([*bundles, self.joint_input], queue_size=20, slop=SLOP)
        self.sync.registerCallback(self.receive)
        self.create_timer(.10, self.inspect)
        self.source_endpoints = None

    def description(self, msg):
        if self.model_xml == msg.data:
            return
        if self.model is not None:
            raise RuntimeError("Live robot description changed")
        try:
            self.model = Model(msg.data)
            arm_poses(self.model, [0.] * len(JOINTS))
        except (KeyError, ValueError, TypeError, SyntaxError) as exc:
            raise RuntimeError(f"Cannot resolve the dual-arm frames in /robot_description: {exc}") from exc
        self.model_xml = msg.data
        self.model_hash = hashlib.sha256(msg.data.encode()).hexdigest()

    def raw_joints(self, msg):
        if self.available is not None:
            stamp = stamp_ns(msg)
            if not -.05 <= (time.time_ns() - stamp) / 1e9 <= MAX_SAMPLE_AGE:
                raise ValueError("Stale measured joint feedback")
            self.on_joints(stamp, joint_state(msg, self.available))

    def inspect(self):
        now = time.monotonic()
        if self.pending is None:
            if self.last_inventory is not None and now - self.last_inventory < .25:
                return
            if not all(c.service_is_ready() for c in self.inventory_clients):
                return
            self.pending = (now, [self.inventory_clients[0].call_async(ListControllers.Request()),
                                  self.inventory_clients[1].call_async(ListHardwareComponents.Request())])
        started, futures = self.pending
        if now - started > 1:
            if self.last_inventory is not None or now - self.started >= 10:
                raise RuntimeError("Controller inventory service timed out")
            # A service can be discovered before its reply endpoints are ready.
            for client, future in zip(self.inventory_clients, futures):
                if not future.done():
                    client.remove_pending_request(future)
                    future.cancel()
            self.pending = None
            return
        if not all(f.done() for f in futures):
            return
        controllers = futures[0].result().controller
        available = verify_inventory(controllers, futures[1].result().component)
        if self.available is not None and self.available != available:
            raise RuntimeError("Measured joint interfaces changed")
        names = [*self.topics, "/robot_description"]
        pubs = [self.get_publishers_info_by_topic(topic) for topic in names]
        if any(len(p) != 1 for p in pubs):
            if self.last_inventory is None and now - self.started < 8:
                self.pending = None
                return
            raise RuntimeError(f"Expected one publisher per topic: {dict(zip(names, map(len, pubs)))}")
        identity = [(p[0].node_namespace, p[0].node_name, tuple(p[0].endpoint_gid)) for p in pubs]
        if (self.last_inventory is None and now - self.started < 8
                and any(name.startswith("_NODE_NAME_UNKNOWN") for _, name, _ in identity)):
            self.pending = None
            return
        if (identity[-2][:2] != ("/", "joint_state_broadcaster") or identity[-1][:2] != ("/", "robot_state_publisher")
                or len({item[:2] for item in identity[:3]}) != 1 or len({item[:2] for item in identity[3:6]}) != 1
                or identity[0][:2] == identity[3][:2]):
            raise RuntimeError("Expected distinct chest and left cameras, the encoder broadcaster and the live robot model")
        self.available = available
        if self.source_endpoints is not None and self.source_endpoints != identity:
            raise RuntimeError("Camera or encoder publisher changed")
        self.source_endpoints = identity
        for c in controllers:
            for suffix in ("/joint_trajectory", "/commands"):
                if self.count_publishers(f"/{c.name}{suffix}"):
                    raise RuntimeError(f"Found a motion publisher for {c.name}")
        self.last_inventory = now
        self.inventory_requested = started
        self.pending = None

    def inventory_ready(self):
        if self.last_inventory is None:
            return False
        if time.monotonic() - self.last_inventory > 1:
            raise RuntimeError("Controller inventory expired")
        return True

    def receive(self, chest, left, joint):
        if self.model is None or self.available is None:
            return
        views = dict(zip(VIEWS, (chest, left)))
        stamps = {f"{view}_{channel}_ns": stamp_ns(msg) for view, bundle in views.items()
                  for channel, msg in zip(("rgb", "depth", "info"), bundle)}
        stamps["joint_ns"] = stamp_ns(joint)
        now = time.time_ns()
        if not all(-.05 <= (now - t) / 1e9 <= MAX_SAMPLE_AGE for t in stamps.values()):
            raise ValueError("Stale ROS data or camera/encoder host clocks disagree")
        if max(stamps.values()) - min(stamps.values()) > SLOP * 1e9:
            return
        if stamps["left_rgb_ns"] <= self.last_stamp or stamps["joint_ns"] <= self.last_joint_stamp:
            raise ValueError("Repeated or reversed camera/encoder timestamp")
        if chest.header.frame_id == left.header.frame_id:
            raise ValueError("Both cameras have the same optical frame ID")
        self.last_stamp = stamps["left_rgb_ns"]
        self.last_joint_stamp = stamps["joint_ns"]
        motion = joint_state(joint, self.available)
        motion.update(arm_poses(self.model, motion["q"]))
        frames = {view: images(*bundle) for view, bundle in views.items()}
        self.last_sample = time.monotonic()
        self.on_sample(stamps, motion, frames)
