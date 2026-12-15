"""Workstation ROS 2 client for adaptive single-pouch handoff and placement."""

import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState, PointCloud2
from std_msgs.msg import Bool, String
from visualization_msgs.msg import Marker, MarkerArray

from active.hand_stop import FRESH_NS, SERIALS, Guard, HandStop
from active.shelf_stop import GRASP_FIXTURE, X9_REFERENCE, grasp_fixture, verify
from active.vision import CHEST, WRIST, RGBReader, matched_exposures
from native import Native, report
from route import JOINTS, LEFT_FINGER, SHELF, active_rest_target, joint_limits, require_recovery_evidence

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "single"), str(HERE.parent / "hand_guided")]
import station
from capture import RGB, check_owner, ns
from live_view import Robot
from map_viewer import cloud, image_msg, labels
from relative_boxes import draw

STATE = Path.home() / ".local/state/openarm-cod-grasp"
RUN_DIR = Path(os.environ.get("OPENARM_GRASP_RUN_DIR", STATE))
REFERENCE = Path(X9_REFERENCE) if X9_REFERENCE else STATE / GRASP_FIXTURE / "active-data"
MESHES = Path.home() / ".cache/openarm-multimodal/nuc-v10-description"
STOP_TOPIC = "/cod_grasp/hand_stop"
EXPERIMENT_TOPIC = "/cod_grasp/experiment"
HELD_TOPIC = "/cod_grasp/held_pouch"
TRACK_TOPIC = "/cod_grasp/tracked_pouch"
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
MAP_AGE_NS = 2_000_000_000
HAND_OPTIONS = dict(static_image_mode=True, max_num_hands=2, model_complexity=0, min_detection_confidence=.35)


def recognition_markers(objects, stamp, previous=(), *, now=None, last_shelf=False,
                        hand_age=FRESH_NS, hand_deadline=None, followed=False):
    markers = MarkerArray()
    now = time.time_ns() if now is None else now
    hand_lifetime = hand_age - (now - stamp)
    if hand_deadline is not None:
        hand_lifetime = min(hand_lifetime, hand_deadline - now)
    draw(markers, [o for o in objects if o[0] != 1 or 0 < hand_lifetime <= hand_age])
    current = {(m.ns, m.id) for m in markers.markers}
    markers.markers.extend(Marker(ns=ns, id=i, action=Marker.DELETE) for ns, i in set(previous) - current)
    for marker in markers.markers:
        marker.header.frame_id = "openarm_body_link0"
        marker.header.stamp = rclpy.time.Time(nanoseconds=stamp).to_msg()
        if marker.action == Marker.ADD and marker.ns.startswith("relative_1_"):
            marker.lifetime.sec, marker.lifetime.nanosec = divmod(hand_lifetime, 1_000_000_000)
        if last_shelf and marker.ns.startswith("relative_0_"):
            marker.color.r, marker.color.g, marker.color.b = .52, .62, .68
        if marker.text:
            if marker.ns == "relative_0_1":
                marker.text = "Last shelf pouch" if last_shelf else "Shelf pouch"
            else:
                from active.hand_voxel_gate import checkpoint, display_only
                suffix = "D/E 3D preview" if display_only() else "D/E 3D"
                if checkpoint() and followed:
                    suffix += " / 2D tracked"
                elif checkpoint() and now - stamp > FRESH_NS:
                    suffix += " / Last localized"
                marker.text = f"Hand {marker.id} / {suffix if checkpoint() else 'stereo'}"
            marker.scale.z = .029
            marker.pose.position.z += .018
    return markers


def scene_hand_markers(scene, previous, now):
    """Use the exact E bounds from this cloud transaction, including empty updates."""
    objects = []
    if scene.hand is not None:
        if scene.source != "chest+wrist" or min(scene.hand["stamps"]) != scene.stamp:
            raise ValueError("3D hand exposure differs from the scene")
        for i, bound in enumerate(scene.hand["boxes_m"], 1):
            extent = np.asarray(bound)
            objects.append((1, i, extent.mean(0), np.ptp(extent, axis=0)))
    # Display expires on the next scene or loss of the stream. The control
    # freshness limit is independent and remains 450 ms.
    observed = recognition_markers(objects, scene.stamp, previous, now=now, hand_age=1_800_000_000)
    for marker in observed.markers:
        if marker.text:
            marker.text = "Hand / E 3D"
            marker.scale.z = .023
    return observed, objects


def held_markers(offset, *, rgb_corrected=False, released=False, size=None):
    markers = MarkerArray()
    if offset is None:
        markers.markers.append(Marker(action=Marker.DELETEALL))
        return markers
    draw(markers, [], held=np.asarray(offset), **({"held_size": size} if size is not None else {}))
    for marker in markers.markers:
        marker.header.frame_id = "openarm_body_link0" if released else SHELF["tip_link"]
        marker.frame_locked = not released
        if marker.text:
            marker.text = "Held pouch / RGB-corrected FK" if rgb_corrected else "Held pouch / FK"
            if released:
                marker.text = "Placed pouch / release pose"
    return markers


class HandWatch:
    """Use each new pair of camera images without extrapolating hand motion."""

    def __init__(self, images, detections, joints, model, temporal=None, *, fixed=None, preview_wrist_fixture=None):
        from grasp_images import PrintedSurface

        self.fixed = fixed
        self.preview_wrist_fixture = preview_wrist_fixture
        ref = REFERENCE if fixed is None else fixed.workcell
        self.printed = PrintedSurface(ref / "reference.jpg",
                                      station.ROOT / "research/three_bag_imitation/cod_snack_workcell.jpg")
        self.images = images
        self.detections = detections
        self.joints, self.model = joints, model
        self.result = None
        self.temporal = temporal
        self.voxel_pairs = deque(maxlen=24)
        self.publish_lock = threading.Lock()
        self.hand_epoch = 0
        self.latest_visible_hand = {CHEST: 0, WRIST: 0}
        if self.temporal is not None:
            self.temporal.hand_watch = self
        self.views = {}
        self.shelf_boxes = (0, [])
        self.chest_info = self.wrist_info = None
        for name in (CHEST, WRIST):
            channel = (f"/camera/{name}/color/camera_info" if fixed is None
                       else f"/cod_grasp/input/{name}/camera_info")
            images.node.create_subscription(CameraInfo, channel, self.camera_info, qos_profile_sensor_data)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def camera_info(self, info):
        if info.header.frame_id == WRIST + "_color_optical_frame":
            self.wrist_info = info
        elif info.header.frame_id == CHEST + "_color_optical_frame":
            self.chest_info = info

    @staticmethod
    def hands(detector, image, printed=None):
        from hand_watch import crop_hands
        from grasp_images import same_hand_in_crop

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes, shapes = [], []
        scale = np.array([320, 180]) / image.shape[1::-1]
        for points in crop_hands(detector, rgb, crops=False):
            xy = np.asarray(points) * scale
            lo = np.clip(np.floor(xy.min(0)), 0, [319, 179]).astype(int)
            hi = np.clip(np.ceil(xy.max(0)), 1, [320, 180]).astype(int)
            if (hi > lo).all():
                shape = np.vstack((xy, [0., 0.])).tolist()
                box = np.r_[lo, hi - lo].tolist()
                if (printed is None or not printed.covers(image, shape)) and same_hand_in_crop(detector, rgb, box):
                    boxes.append(box)
                    shapes.append(shape)
        return boxes, shapes

    def run(self):
        import mediapipe as mp

        from active.handoff import FixtureProjection

        from grasp_background import SurveyedCarton, exposure_joints

        if self.fixed is None:
            reference = json.loads((REFERENCE / "request.json").read_text())
            locator = FixtureProjection(REFERENCE, reference)
            carton = SurveyedCarton(*locator.measured_board) if locator.measured_board else None
            _, runtime, _ = station.temporal_sources()
            rig = json.loads((runtime / "config/camera-calibration.json").read_text())
            wrist_mount = np.asarray(rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")])
            chest_pose = np.asarray(reference["chest"]["base_from_chest"])
            serials = SERIALS
        else:
            _, chest_pose, wrist_mount = self.fixed.calibration
            locator = carton = None
            serials = self.fixed.serials

        def remove_carton(image, boxes, shapes, info, pose):
            if (carton is None or not boxes or info is None or pose is None or (info.height, info.width) != image.shape[:2]):
                return boxes, shapes
            k, distortion = np.asarray(info.k).reshape(3, 3), np.asarray(info.d)
            keep = [(b, s) for b, s in zip(boxes, shapes) if not carton.covers(image, s, k, pose, distortion)]
            return [b for b, _ in keep], [s for _, s in keep]

        last = (0, 0)
        chest_sample = None
        with mp.solutions.hands.Hands(**HAND_OPTIONS) as chest, \
             mp.solutions.hands.Hands(**HAND_OPTIONS) as wrist:
            while not self.stop.is_set():
                with self.images.lock:
                    frames = {name: dict(self.images.decoded[name]) for name in (CHEST, WRIST)}
                now = time.time_ns()
                pair = matched_exposures(frames, now, after=last)
                # Prefer a pair already being decoded on Thor when both JPEGs
                # are available. Keep the normal time and ordering checks.
                wanted = self.temporal.requested_pair if self.temporal is not None else None
                if wanted and wanted[0] in frames[CHEST] and wanted[1] in frames[WRIST]:
                    requested = {eye: [stamp] for eye, stamp in zip((CHEST, WRIST), wanted)}
                    pair = matched_exposures(requested, now, after=last) or pair
                wt = max(frames[WRIST], default=0) if pair is None else pair[1]
                wrist_fresh = wt > last[1] and 0 <= now - wt < FRESH_NS
                if not wrist_fresh and self.fixed is None:
                    self.stop.wait(.01)
                    continue
                ct = max(frames[CHEST], default=0) if pair is None else pair[0]
                if (ct > last[0] and 0 <= now - ct < FRESH_NS
                        and (chest_sample is None or ct != chest_sample[0])):
                    image = frames[CHEST][ct]
                    boxes, shapes = self.hands(chest, image, self.printed)
                    chest_sample = (ct, *remove_carton(image, boxes, shapes, self.chest_info, chest_pose))
                    self.views[CHEST] = (*chest_sample, image)
                    if chest_sample[1]:
                        self.latest_visible_hand[CHEST] = max(ct, self.latest_visible_hand[CHEST])
                if not wrist_fresh:
                    self.stop.wait(.01)
                    continue
                image = frames[WRIST][wt]
                if image[::8, ::8].std() < 8:
                    # A covered wrist cannot renew the handoff observation.
                    if self.fixed is None:
                        last = (last[0], wt)
                    else:
                        self.stop.wait(.01)
                    continue
                cached = self.views.get(WRIST) if self.fixed is not None else None
                if cached is not None and cached[0] == wt:
                    _, boxes, shapes, _ = cached
                else:
                    boxes, shapes = self.hands(wrist, image, self.printed)
                    if known_fixture := self.preview_wrist_fixture:
                        retained = [(box, shape) for box, shape in zip(boxes, shapes, strict=True)
                                    if not known_fixture(image, box)]
                        boxes = [box for box, _ in retained]
                        shapes = [shape for _, shape in retained]
                    if boxes and carton is not None:
                        q = exposure_joints(self.joints.copy(), wt)
                        if q is not None:
                            links = self.model.frames(dict(zip((*JOINTS, LEFT_FINGER), q)))
                            hand = np.linalg.solve(links["openarm_body_link0"], links["openarm_left_hand"])
                            boxes, shapes = remove_carton(image, boxes, shapes, self.wrist_info, hand @ wrist_mount)
                    self.views[WRIST] = wt, boxes, shapes, image
                    if boxes:
                        self.latest_visible_hand[WRIST] = max(wt, self.latest_visible_hand[WRIST])
                if self.fixed is not None and pair is None:
                    # Detect on either exposure, leaving it eligible for a later match.
                    self.stop.wait(.01)
                    continue
                view = None
                info = self.wrist_info
                if (boxes and info is not None and (info.height, info.width) == image.shape[:2]
                        and not any(info.d)):
                    history = self.joints.copy()
                    sample = min(history, key=lambda row: abs(row[0]-wt)) if history else None
                    if sample and abs(sample[0]-wt) <= 25_000_000:
                        links = self.model.frames(dict(zip((*JOINTS, LEFT_FINGER), sample[1])))
                        hand = np.linalg.solve(links["openarm_body_link0"], links["openarm_left_hand"])
                        k = np.asarray(info.k).reshape(3, 3)
                        view = locator.locate(image, k, np.asarray(info.d)) if locator is not None else None
                        if view:
                            # The imaged optical center must lie inside the left hand's camera housing.
                            view["candidates"] = [pose for pose in view["candidates"] if np.all(
                                abs(np.linalg.solve(hand, pose)[:3, 3] - [0, 0, .035]) <= [.101, .101, .081])]
                            if not view["candidates"]:
                                view = None
                        if view is None:
                            # Exposure-matched FK and the same surveyed mount
                            # used by Thor still locate the current camera rays.
                            view = dict(K=k.tolist(), size=list(image.shape[:2]),
                                        candidates=[(hand @ wrist_mount).tolist()], margin_m=.040,
                                        source="surveyed_wrist_mount")
                chest_t, chest_boxes, chest_shapes = chest_sample or (0, [], [])
                last = max(ct, last[0]), wt
                shelf_stamp, shelf_boxes = self.shelf_boxes
                row = dict(run="workstation", serials=serials, veto=False, independent=True,
                                   stamps=[chest_t, wt], hands=chest_boxes, hand_shapes=chest_shapes,
                                   wrist_boxes=boxes, wrist_shapes=shapes, wrist_view=view,
                                   shelf_stamp_ns=shelf_stamp, shelf_boxes_m=shelf_boxes,
                                   cloud_source=getattr(self, "cloud_source", None),
                                   tracked_pouch=getattr(self, "tracked_pouch", None),
                                   pouch_display=getattr(self, "pouch_display", None))
                if self.temporal is not None:
                    chest_image = frames[CHEST].get(chest_t)
                    valid = (pair is not None and list(pair) == row["stamps"]
                             and chest_image is not None and chest_image[::8, ::8].std() >= 8
                             and self.chest_info is not None and self.wrist_info is not None)
                    if valid and self.fixed is not None:
                        valid = (chest_image.shape[:2] == (self.chest_info.height, self.chest_info.width)
                                 and image.shape[:2] == (self.wrist_info.height, self.wrist_info.width))
                    row["camera_pair_valid"] = bool(valid)
                    if not valid or not (chest_boxes or boxes):
                        self.hand_epoch = 0
                    elif not self.hand_epoch:
                        self.hand_epoch = min(pair)
                    row["hand_epoch"] = self.hand_epoch
                    if valid:
                        self.voxel_pairs.append(row.copy())
                self.publish(row)

    def publish(self, row=None):
        """Refresh a just-localized hand without advancing either RGB timestamp."""
        from active.hand_voxel_gate import current_geometry

        with self.publish_lock:
            refresh = row is None
            if refresh:
                if not self.result or not self.result.get("hand_epoch"):
                    return
                row = self.result.copy()
            if row.get("hand_epoch"):
                sample = self.temporal.latest_hand
                sent = time.time_ns()
                row["hand_voxels"] = current_geometry(sample, row, sent)
                row["hand_veto"] = None if row["hand_voxels"] else current_geometry(sample, row, sent, veto=True)
                if row["hand_voxels"]:
                    row["hand_3d_state"] = "fresh"
                elif not sample or sample.get("hand_epoch") != row["hand_epoch"]:
                    row["hand_3d_state"] = "pending"
                elif sent - min(sample["stamps"]) >= FRESH_NS:
                    row["hand_3d_state"] = "stale"
                elif sample.get("unresolved") != [[], []] or not sample.get("boxes_m"):
                    row["hand_3d_state"] = "unresolved"
                else:
                    row["hand_3d_state"] = "pending"
                if refresh and not (row["hand_voxels"] or row["hand_veto"]):
                    return
            self.result = row
            self.detections.publish(String(data=json.dumps(row, allow_nan=False)))

    def read(self):
        if not self.thread.is_alive() or self.result is None:
            raise HandStop("No current hand observation")
        return self.result

    def close(self):
        self.stop.set()
        self.thread.join()


class HandFeed:
    def __init__(self, node):
        self.node = node
        self.result = None
        node.create_subscription(String, "/cod_grasp/detections", self.receive, qos_profile_sensor_data)

    def receive(self, msg):
        owners = self.node.get_publishers_info_by_topic("/cod_grasp/detections")
        if len(owners) == 1 and (owners[0].node_namespace, owners[0].node_name) == ("/", "cod_grasp_rviz"):
            self.result = json.loads(msg.data)

    def read(self):
        if self.result is None:
            raise HandStop("Waiting for wrist hand observations")
        return self.result

    def current_shelf_boxes(self):
        row = self.result or {}
        if 0 <= time.time_ns()-row.get("shelf_stamp_ns", 0) <= MAP_AGE_NS:
            return row.get("shelf_boxes_m", [])
        return []


def isaac_io():
    if os.environ.get("OPENARM_GRASP_IO") != "isaac":
        return False
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("198", "1"):
        raise RuntimeError("Isaac grasp I/O requires localhost ROS domain 198")
    return True


def camera_reader(stack, *, relay=False, fixed=None):
    prior = fixed.request if fixed is not None else json.loads((REFERENCE / "request.json").read_text())
    context = Context()
    domain = fixed.control_domain if fixed is not None else 198 if isaac_io() else 4
    rclpy.init(context=context, domain_id=domain)
    stack.callback(rclpy.try_shutdown, context=context)
    reader = RGBReader(tuple(prior["chest"]["size"]), independent=True)
    # The existing Wi-Fi path delivers the small ROS samples but drops large
    # camera datagrams. Read the stock ROS camera topics through SSH stdout.
    reader.start(context, subscribe=False)
    stack.callback(reader.close)
    if fixed is not None:
        from fixed_camera import attach

        attach(stack, reader, fixed, fixed.serials)
        return reader
    if not relay:
        for name in (CHEST, WRIST):
            reader.node.create_subscription(
                CompressedImage, f"/cod_grasp/input/{name}",
                lambda msg, camera=name: reader.receive(camera, msg), qos_profile_sensor_data,
            )
        return reader

    for name in (CHEST, WRIST):
        publisher = reader.node.create_publisher(
            CompressedImage, f"/cod_grasp/input/{name}", qos_profile_sensor_data
        )

        def publish(msg, camera=name, output=publisher):
            reader.receive(camera, msg)
            output.publish(msg)

        if isaac_io():
            reader.node.create_subscription(CompressedImage, f"/camera/{name}{RGB}", publish, qos_profile_sensor_data)
        else:
            camera_echo(stack, name, publish)
    return reader


def camera_echo(stack, name, receive):
    def pump(process):
        for line in process.stdout:
            if line.startswith(("b'", 'b"')):
                receive(deserialize_message(ast.literal_eval(line), CompressedImage))

    echo = ["ros2", "topic", "echo", "--no-daemon", "--raw", "--no-lost-messages",
            "--qos-profile", "sensor_data", "--qos-depth", "1",
            f"/camera/{name}{RGB}", "sensor_msgs/msg/CompressedImage"]
    command = "source /root/openarm/environment.sh 4 >/dev/null; " + shlex.join(echo)
    remote = shlex.join(["docker", "exec", "-e", "PYTHONUNBUFFERED=1",
                         "openarm-dev", "bash", "-lc", command])
    process = subprocess.Popen([station.SSH[0], "-C", *station.SSH[1:], remote],
                               stdout=subprocess.PIPE, text=True)
    thread = threading.Thread(target=pump, args=(process,), daemon=True)
    thread.start()

    def close():
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=3)
        thread.join(timeout=3)
        process.stdout.close()

    stack.callback(close)


def view(*, fixed=None, read_only=False):
    if read_only and (fixed is None or os.getenv("ROS_LOCALHOST_ONLY") != "1"
                      or os.getenv("ROS_DOMAIN_ID") != str(fixed.control_domain)):
        raise ValueError("The New NUC diagnostic view requires its own loopback ROS graph")
    with ExitStack() as stack:
        images = camera_reader(stack, relay=True, fixed=fixed)
        from grasp_cloud import GraspCloud, VisibleHands

        tf_remap = ["--ros-args", "-r", "/tf:=/cod_grasp/tf", "-r",
                    "/tf_static:=/cod_grasp/tf_static"]
        node = rclpy.create_node("cod_grasp_rviz", cli_args=tf_remap)
        stack.callback(node.destroy_node)
        ref = REFERENCE if fixed is None else fixed.workcell
        req = fixed.request if fixed is not None else json.loads((ref / "request.json").read_text())
        robot = Robot(node, ref, req, description_topic="/cod_grasp/display_model")
        chest_pose = fixed.calibration[1] if fixed is not None else req["chest"]["base_from_chest"]
        temporal = GraspCloud(images.node, ref, chest_pose, req["scene"], fixed=fixed)
        stack.callback(temporal.close)
        joint_frame = [None]
        control_namespace = "/" if fixed is None else fixed.control_namespace
        joint_topic = control_namespace.rstrip("/") + "/joint_states"

        def read_joints(msg):
            result = dict(zip(msg.name, msg.position))
            if all(np.isfinite(result.get(name, np.nan)) for name in (*JOINTS, LEFT_FINGER)):
                if fixed is not None:
                    owners = node.get_publishers_info_by_topic(joint_topic)
                    if (len(owners) != 1 or (owners[0].node_namespace, owners[0].node_name)
                            != (control_namespace, "joint_state_broadcaster")):
                        joint_frame[0] = None
                        return
                stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
                temporal.feedback(stamp, result)
                joint_frame[0] = (time.monotonic(), stamp, result)

        node.create_subscription(JointState, joint_topic, read_joints, qos_profile_sensor_data)
        markers = node.create_publisher(MarkerArray, "/cod_grasp/status", LATCHED)
        recognition = node.create_publisher(MarkerArray, "/cod_grasp/recognition", LATCHED)
        tracked = node.create_publisher(MarkerArray, TRACK_TOPIC, LATCHED)
        cameras = {
            name: node.create_publisher(Image, f"/cod_grasp/rgb/{name}", 1)
            for name in (CHEST, WRIST)
        }
        clouds = [node.create_publisher(PointCloud2, topic, qos_profile_sensor_data)
                  for topic in ("/cod_grasp/cloud", "/cod_grasp/fixture_cloud", "/cod_grasp/pouch_cloud")]
        keep_last_scene_cloud = fixed is None and isaac_io()
        scene_cloud_stamp = 0
        surveyed_cloud = getattr(fixed, "survey_cloud", None) if read_only else None
        if surveyed_cloud is not None:
            survey_pub = node.create_publisher(PointCloud2, "/cod_grasp/survey_cloud", LATCHED)
            points, color, stamp = surveyed_cloud
            message = cloud(points, color)
            message.header.stamp = rclpy.time.Time(nanoseconds=stamp).to_msg()
            survey_pub.publish(message)
            report("fixed_diagnostic_survey_cloud", points=len(points), source_ns=stamp)
        last_map = 0
        previous_objects = set()
        shelf_objects, shelf_stamp, shelf_stale = [], 0, False
        detections = node.create_publisher(String, "/cod_grasp/detections", qos_profile_sensor_data)
        watch = HandWatch(images, detections, temporal.joints, robot.model,
                          temporal if temporal.hand_checkpoint else None, fixed=fixed,
                          preview_wrist_fixture=getattr(fixed, "preview_wrist_fixture", None) if read_only else None)
        hands = VisibleHands()
        hand_geometry = 0, []
        previous_hands = set()
        stack.callback(watch.close)
        from grasp_images import WorkcellBoxes
        from grasp_tracks import PouchTrack
        if fixed is None:
            _, runtime, _ = station.temporal_sources()
            rig = json.loads((runtime / "config/camera-calibration.json").read_text())
            wrist_mount = rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")]
        else:
            wrist_mount = fixed.calibration[2]
        tracker = PouchTrack(ref / "reference.jpg", np.asarray(req["chest"]["print_scale_m"]), req["scene"])
        semantic = WorkcellBoxes(robot.model, temporal.joints, chest_pose, wrist_mount, tracker)
        temporal.tracker = tracker
        node.create_subscription(MarkerArray, HELD_TOPIC, semantic.grip, LATCHED)
        state = {"stopped": None, "stop_detail": None, "motion": None}

        def read_bool(msg):
            state["stopped"] = msg.data

        def read_experiment(msg):
            detail = json.loads(msg.data)
            if detail["event"] == "stop":
                state["stop_detail"] = detail
            elif detail["event"] == "motion_state":
                state["motion"] = detail["state"]

        if fixed is not None:
            from fixed_stop import CONFIRM_CLEAR, HAND_INSIDE, HAND_UNRESOLVED, WorkspaceStop

            ws = WorkspaceStop(fixed.workspace)

            def workspace_reason(now):
                joints = joint_frame[0]
                return images.failure or ws.reason(
                    watch.result, temporal.latest_hand, temporal.paired_stamp,
                    joints[1] if joints is not None else 0, now,
                    hand_stamps=tuple(watch.latest_visible_hand[eye] for eye in (CHEST, WRIST)))

        if fixed is None:
            node.create_subscription(Bool, STOP_TOPIC, read_bool, LATCHED)
            if isaac_io():
                node.create_subscription(String, EXPERIMENT_TOPIC, read_experiment, 10)
        elif not read_only:
            from uuid import uuid4
            from fixed_profile import HEARTBEAT_TOPIC, OBSTACLE_TOPIC

            stop = node.create_publisher(Bool, STOP_TOPIC, LATCHED)
            obstacle = node.create_publisher(Bool, OBSTACLE_TOPIC, LATCHED)
            obstacle_present = False
            heartbeat = node.create_publisher(String, HEARTBEAT_TOPIC, 8)
            session = uuid4().hex
            last_reason = object()

            def send_stop():
                nonlocal last_reason, obstacle_present
                now = time.time_ns()
                reason = workspace_reason(now)
                stopped = reason is not None
                if reason == HAND_INSIDE:
                    obstacle_present = True
                elif reason is None:
                    obstacle_present = False
                if not stopped:
                    condition = "clear"
                elif reason in (HAND_INSIDE, HAND_UNRESOLVED):
                    condition = "hand"
                elif reason == CONFIRM_CLEAR:
                    condition = "confirming"
                else:
                    condition = "fault"
                obstacle.publish(Bool(data=obstacle_present))
                stop.publish(Bool(data=stopped))
                heartbeat.publish(String(data=json.dumps(dict(session=session, stamp_ns=now, stop=stopped,
                                                               condition=condition,
                                                               clear_pair_ns=None if stopped else ws.last_clear,
                                                               profile_sha256=fixed.guard_digest))))
                state["stopped"] = stopped
                if last_reason != reason:
                    report("fixed_perception", stopped=stopped, reason=reason)
                    last_reason = reason

            stop.publish(Bool(data=True))
            node.create_timer(.075, send_stop)
        env = os.environ.copy()
        env.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        env.pop("QT_QPA_FONTDIR", None)
        config = HERE / "grasp-test.rviz"
        prefix = env.get("OPENARM_SHOULDER_VIEW")
        if prefix or surveyed_cloud is not None:
            folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="openarm-rviz-")))
            destination = folder / ("OpenArm New NUC live.rviz" if read_only else config.name)
            if prefix:
                from shoulder import place_marker, shoulder_config

                config = shoulder_config(config, destination)
            else:
                destination.write_bytes(config.read_bytes())
                config = destination
        if prefix:
            env["AMENT_PREFIX_PATH"] = prefix + os.pathsep + env.get("AMENT_PREFIX_PATH", "")
        if surveyed_cloud is not None:
            import yaml

            layout = yaml.safe_load(config.read_text())
            orbit = getattr(fixed, "preview_orbit", None)
            if orbit is not None:
                layout["Visualization Manager"]["Views"]["Current"].update(
                    {key: orbit[key] for key in ("Distance", "Focal Point", "Pitch", "Yaw")})
            displays = layout["Visualization Manager"]["Displays"]
            surface = next(item for item in displays if item["Name"] == "Thor chest and wrist surface")
            setup_cloud = dict(surface, Name="RealSense depth survey", Enabled=False, Value=False,
                               Alpha=.42, **{"Size (m)": .006})
            setup_cloud["Topic"] = {"Value": "/cod_grasp/survey_cloud", "Reliability Policy": "Reliable",
                                    "Durability Policy": "Transient Local", "Depth": 1}
            displays.insert(displays.index(surface), setup_cloud)
            config.write_text(yaml.safe_dump(layout, sort_keys=False))
        window = subprocess.Popen(["rviz2", "-d", str(config), *tf_remap], env=env)
        stack.callback(lambda: window.terminate() if window.poll() is None else None)
        executor = SingleThreadedExecutor(context=node.context)
        executor.add_node(node)
        callbacks = threading.Thread(target=executor.spin, daemon=True)
        callbacks.start()
        stack.callback(callbacks.join)
        stack.callback(executor.shutdown)
        last = {}
        last_track_draw = last_shelf_draw = 0
        cloud_visible = False
        live_pouch_markers = set()
        last_tracked_pose = None
        last_status = None
        light = Marker(id=2, type=Marker.SPHERE)
        light.header.frame_id = "openarm_body_link0"
        light.pose.position.x, light.pose.position.z = .24, .735
        light.pose.orientation.w = 1.
        light.scale.x = light.scale.y = light.scale.z = .047
        light.color.a = 1.
        if prefix:
            place_marker(light, 43, 40, 30)
        if read_only:
            area = Marker(ns="approximate_work_area", id=3, type=Marker.CUBE)
            area.header.frame_id = light.header.frame_id
            area.pose.position.x, area.pose.position.y, area.pose.position.z = ws.workspace.mean(axis=0).tolist()
            area.pose.orientation.w = 1.
            area.scale.x, area.scale.y, area.scale.z = np.ptp(ws.workspace, axis=0).tolist()
            area.color.r, area.color.g, area.color.b, area.color.a = .90, .54, .05, .12
            survey_markers = []
            if (survey := getattr(fixed, "measured_pouch", None)) and not getattr(fixed, "pouch_overlay", None):
                bounds = np.asarray(survey)
                survey_markers = recognition_markers(
                    [(0, 1, bounds.mean(axis=0), np.ptp(bounds, axis=0))], time.time_ns()).markers
                for marker in survey_markers:
                    marker.ns = "rgbd_survey_" + marker.ns
                    if marker.text:
                        marker.text = "Pouch / depth survey"
        while rclpy.ok() and window.poll() is None:
            time.sleep(.025)
            connected = node.count_publishers(STOP_TOPIC) > 0
            current = state["stopped"] if connected else None
            status = {None: "WAITING FOR TEST", False: "HAND CLEAR", True: "HAND STOP"}[current]
            if current is False and (watch.result is None or time.time_ns() - watch.result["stamps"][1] > FRESH_NS):
                status = "WAITING FOR HAND RGB"
                current = None
            badge_text = {None: "WAIT", False: "CLEAR", True: "STOP"}[current]
            motion_hold = None
            if fixed is None and current is not True and connected:
                motion_hold = {
                    "rgb_hold": "RGB HOLD",
                    "tracking_hold": "TRACK HOLD",
                    "rechecking": "RECHECK",
                    "planning": "PLANNING",
                }.get(state["motion"])
                if motion_hold:
                    status = badge_text = motion_hold
            if (fixed is None and isaac_io() and current is True and (hold := state["stop_detail"])
                    and hold["stopped"] and not hold["fresh_3d"]):
                status, badge_text = "OBSERVATION HOLD", "HOLD"
            if read_only:
                reason = workspace_reason(time.time_ns())
                if reason is None:
                    current = False
                    reading = watch.result
                    status = "HAND OUTSIDE WORK AREA" if reading and (reading["hands"] or reading["wrist_boxes"]) else "CLEAR"
                elif reason in (HAND_INSIDE, HAND_UNRESOLVED):
                    current = True
                    status = "HAND IN WORK AREA" if reason == HAND_INSIDE else "HAND / WAITING FOR 3D"
                else:
                    current = None
                    status = "WAIT / " + reason.upper()
            source = robot.update(joint_frame[0], node.get_clock().now().to_msg())
            now = time.time_ns()
            scene_note = ""
            if keep_last_scene_cloud:
                unavailable = temporal.status == "INFERENCE UNAVAILABLE"
                if scene_cloud_stamp and (unavailable or now - scene_cloud_stamp > MAP_AGE_NS):
                    scene_note = f"LAST MAP {(now - scene_cloud_stamp) / 1e9:.0f}s"
                elif unavailable:
                    scene_note = "NO THOR SCENE"
            if (status, source, scene_note) != last_status:
                marker = labels(status if source == "live joints" else f"{status}\n{source}", [])
                badge = marker.markers[0]
                badge.ns = "hand_status"
                badge.pose.position.x, badge.pose.position.z = .24, .793
                badge.scale.z = .03
                if prefix:
                    badge.text = badge_text
                    if source != "live joints":
                        badge.text += "\n" + source.replace(" ", "-")
                    place_marker(badge, 158 if motion_hold else 124, 40, 25)
                if read_only:
                    badge.text = {None: "WAIT", False: "CLEAR", True: "STOP"}[current]
                    caption = labels("NEW NUC / VIEW ONLY", []).markers[0]
                    caption.ns = "workspace_diagnostic_caption"
                    caption.color.r, caption.color.g, caption.color.b = .025, .24, .20
                    if prefix:
                        place_marker(caption, 143, 67, 15)
                    marker.markers.extend((area, caption))
                    marker.markers.extend(survey_markers)
                    report("fixed_diagnostic_workspace", status=status, joints=source)
                badge.color.r, badge.color.g, badge.color.b = (
                    (.78, .035, .045) if current is True else (.025, .24, .20))
                light.color.r, light.color.g, light.color.b = {
                    None: (.55, .55, .55), True: (1., .10, .06), False: (.12, .85, .28)
                }[current]
                if motion_hold:
                    light.color.r, light.color.g, light.color.b = (1., .55, .03)
                marker.markers.append(light)
                if keep_last_scene_cloud:
                    notice = labels(scene_note.replace("LAST MAP", "STALE THOR"), []).markers[0]
                    notice.ns = "scene_cloud_status"
                    notice.pose.position.x, notice.pose.position.z = .24, .685
                    notice.scale.z = .027
                    notice.color.r, notice.color.g, notice.color.b = .88, .41, .07
                    if prefix:
                        place_marker(notice, 142, 72, 23)
                    if not scene_note:
                        notice.action = Marker.DELETE
                    marker.markers.append(notice)
                markers.publish(marker)
                last_status = status, source, scene_note
            result = temporal.latest
            updates = MarkerArray()
            pending_clouds = []
            if result is not None and result.stamp > last_map:
                last_map = result.stamp
                cloud_visible = True
                watch.shelf_boxes = (last_map, [
                    [(c-s/2).tolist(), (c+s/2).tolist()] for cls, _, c, s in result.objects if cls == 0
                ])
                if getattr(watch, "cloud_source", None) != result.source:
                    report("rviz_cloud_source", source=result.source, stamp_ns=last_map,
                           points=len(result.layers[0][0]))
                watch.cloud_source = result.source
                for publisher, (xyz, colors) in zip(clouds, result.layers):
                    if keep_last_scene_cloud and publisher is clouds[0]:
                        if not len(xyz):
                            continue
                        scene_cloud_stamp = last_map
                    message = cloud(xyz, colors)
                    message.header.stamp = rclpy.time.Time(nanoseconds=last_map).to_msg()
                    pending_clouds.append((publisher, message))
                if temporal.hand_checkpoint:
                    observed, objects = scene_hand_markers(result, previous_hands, now)
                    hand_geometry = last_map, objects
                    previous_hands = {(m.ns, m.id) for m in observed.markers if m.action == Marker.ADD}
                    updates.markers.extend(observed.markers)
                if read_only and getattr(fixed, "preview_pouch_mask", None):
                    pouch_markers = recognition_markers(result.objects, last_map)
                    for m in pouch_markers.markers:
                        m.ns = "preview_pouch_" + m.ns
                        m.lifetime.sec, m.lifetime.nanosec = divmod(
                            max(1, MAP_AGE_NS - (now - last_map)), 1_000_000_000)
                        if m.text:
                            m.text = "Pouch / live cloud"
                    marker_ids = {(m.ns, m.id) for m in pouch_markers.markers}
                    updates.markers.extend(pouch_markers.markers)
                    updates.markers.extend(Marker(ns=ns, id=i, action=Marker.DELETE)
                                           for ns, i in live_pouch_markers - marker_ids)
                    live_pouch_markers = marker_ids
                if result.objects and not (read_only and getattr(fixed, "measured_pouch", None)):
                    shelf_objects = semantic.shelf_observation(result.objects, last_map)
                    shelf_stamp, last_shelf_draw = semantic.shelf[0], 0
            if cloud_visible and now - last_map > MAP_AGE_NS:
                empty_rgb = np.empty((0, 3), dtype="u1")
                for publisher, color in zip(clouds, (empty_rgb, None, None), strict=True):
                    # RViz retains the last scene with its original stamp. The
                    # fixture and pouch layers still expire with live evidence.
                    if keep_last_scene_cloud and publisher is clouds[0]:
                        continue
                    message = cloud(np.empty((0, 3)), color)
                    message.header.stamp = node.get_clock().now().to_msg()
                    pending_clouds.append((publisher, message))
                cloud_visible = False
            if shelf_objects and now-last_shelf_draw >= 500_000_000:
                shelf_stale = now-shelf_stamp > MAP_AGE_NS
                observed = recognition_markers(shelf_objects, shelf_stamp, previous_objects, last_shelf=shelf_stale)
                previous_objects = {(m.ns, m.id) for m in observed.markers if m.action == Marker.ADD}
                updates.markers.extend(observed.markers)
                last_shelf_draw = now
            if now-last_track_draw >= 100_000_000:
                row = joint_frame[0]
                tip = None
                if row is not None and time.monotonic()-row[0] < .5:
                    links = robot.model.frames(row[2])
                    tip = np.linalg.solve(links["openarm_body_link0"], links[SHELF["tip_link"]])
                obj = tracker.current(now, tip)
                if obj is not None and not tracker.displayable(obj, now):
                    obj = last_tracked_pose = None
                if obj is not None:
                    pose = obj["frame"]
                    size = obj["size"]
                    half = abs(pose[:3, :3]) @ (size/2)
                    lo, hi = pose[:3, 3]-half, pose[:3, 3]+half
                    ref_lo, ref_hi = temporal.reference
                    rear_gap = np.linalg.norm(np.maximum(np.maximum(ref_lo-hi, lo-ref_hi), 0.))
                    deck_gap = lo[2] - req["scene"]["deck_z_m"]
                    hands_now = hand_geometry[1] if 0 <= now-hand_geometry[0] < FRESH_NS else []
                    hand_gap = min((np.linalg.norm(np.maximum(np.maximum(c-s/2-hi, lo-c-s/2), 0.))
                                    for _, _, c, s in hands_now), default=None)
                    state_label = tracker.label(obj, now)
                    display = dict(object_id="stocked_pouch_1", phase=obj["phase"], stamp_ns=obj["stamp"],
                                   evidence_stamp_ns=obj["evidence_stamp"], eyes=obj["eyes"], state=obj["state"],
                                   base_from_pouch=pose.tolist(), size_m=size.tolist(),
                                   tip_from_pouch=obj["offset"].tolist() if obj["phase"] == "held" else None,
                                   deck_gap_m=float(deck_gap), rear_gap_m=float(rear_gap), hand_gap_m=hand_gap)
                    last_tracked_pose = (tracker.command, pose, size, display)
                    watch.pouch_display = display
                    from grasp_tracks import FRESH_POUCH_NS
                    # Control gets the last verified visual pose only while its original exposure is fresh.
                    watch.tracked_pouch = (display if obj["eyes"] and 0 <= now-obj["stamp"] <= FRESH_POUCH_NS
                                           else None)
                    marker = held_markers(pose, released=True, size=size)
                    for m in marker.markers:
                        if m.text:
                            m.text = f"{state_label} | deck {deck_gap*1000:.0f} mm | rear {rear_gap*1000:.0f} mm"
                            if hand_gap is not None:
                                m.text += f" | hand {hand_gap*1000:.0f} mm"
                            if obj["state"] != "observed" and obj["stamp"]:
                                m.text += f" | seen {(now-obj['stamp'])*1e-9:.1f} s ago"
                            if X9_REFERENCE:
                                m.text = state_label.split(" / ")[0]
                                if obj["state"] == "occluded":
                                    m.text += " / last seen"
                                if prefix:
                                    m.text = "Last-seen" if obj["state"] == "occluded" else m.text.split()[0]
                                m.scale.z = .020
                                m.pose.position.z -= .14
                        if obj["state"] in ("partial", "occluded"):
                            m.color.r, m.color.g, m.color.b = .53, .65, .68
                    tracked.publish(marker)
                elif tracker.command is None or last_tracked_pose is None or last_tracked_pose[0] is not tracker.command:
                    watch.tracked_pouch = watch.pouch_display = None
                    tracked.publish(held_markers(None))
                else:
                    watch.tracked_pouch = None
                    watch.pouch_display = {**last_tracked_pose[3], "state": "occluded"}
                    marker = held_markers(last_tracked_pose[1], released=True, size=last_tracked_pose[2])
                    for m in marker.markers:
                        m.color.r, m.color.g, m.color.b = .53, .63, .68
                        if m.text:
                            m.text = "Last pouch pose / waiting for joint feedback"
                            if prefix:
                                m.text = "Last-seen"
                    tracked.publish(marker)
                last_track_draw = now
            row = watch.result
            if not temporal.hand_checkpoint and row is not None and tuple(row["stamps"]) != hands.last:
                info = watch.chest_info
                chest = req["chest"]
                calibrated = (info is not None and not any(info.d)
                              and [info.height, info.width] == chest["size"]
                              and np.allclose(np.asarray(info.k).reshape(3, 3), chest["K"], atol=.01, rtol=0))
                hand_stamp = min(row["stamps"])
                objects = hands.update(row, chest if calibrated else None, now)
                hand_geometry = hand_stamp, objects
                observed = recognition_markers(objects, hand_stamp, previous_hands, now=now)
                previous_hands = {(m.ns, m.id) for m in observed.markers if m.action == Marker.ADD}
                updates.markers.extend(observed.markers)
            for publisher, message in pending_clouds:
                publisher.publish(message)
            if updates.markers:
                if prefix:
                    # OGRE expands spaces in these world-space labels. Keep provenance visible.
                    for mark in updates.markers:
                        if mark.text:
                            mark.text = mark.text.replace(" / ", "-").replace(" + ", "+").replace(" ", "-")
                recognition.publish(updates)
            frames, _, _, _, _ = images.snapshot()
            for name in (CHEST, WRIST):
                reading = watch.views.get(name)
                if name not in frames:
                    continue
                stamp, frame = frames[name]
                shapes = []
                if reading is not None and 0 <= now - reading[0] < FRESH_NS:
                    stamp, _, shapes, frame = reading
                if name in last and stamp < last[name][0]:
                    continue
                expired = now - stamp > MAP_AGE_NS
                source_label = f"LAST RGB {(now - stamp) / 1e9:.0f}s" if expired else status
                map_label = temporal.status
                if scene_note:
                    map_label = scene_note
                    if temporal.status == "INFERENCE UNAVAILABLE":
                        map_label += " / INFERENCE UNAVAILABLE"
                elif last_map and now - last_map > MAP_AGE_NS:
                    map_label = f"LAST MAP {(now - last_map) / 1e9:.0f}s"
                label = source_label
                if name == CHEST:
                    label += f" | {'THOR APPROX' if read_only else 'THOR'}: {map_label}"
                key = stamp, label
                if key == last.get(name):
                    continue
                info = watch.chest_info if name == CHEST else watch.wrist_info
                frame = semantic.draw(name, stamp, frame, info, shapes if not expired else [], now=now)
                if read_only and not expired and (overlay := getattr(fixed, "pouch_overlay", None)):
                    frame = overlay(name, frame)
                message = image_msg(frame, label)
                message.header.frame_id = name + "_color_optical_frame"
                message.header.stamp = rclpy.time.Time(nanoseconds=stamp).to_msg()
                cameras[name].publish(message)
                last[name] = key


def open_view(node):
    unit = "openarm-grasp-rviz-isaac.service" if isaac_io() else "openarm-grasp-rviz.service"
    running = subprocess.run(["systemctl", "--user", "is-active", "--quiet", unit]).returncode == 0
    sources = ("grasp_test.py", "grasp_images.py", "grasp_background.py", "grasp_cloud.py",
               "single/hand_watch.py", "single/scene.py", "active/handoff.py", "sim3d/temporal_pair.py",
               "grasp_tracks.py", "active/hand_voxel_gate.py", "sim3d/hand_voxels.py",
               "sim3d/hand_rays.py", "sim3d/hand_presence.py", "sim3d/hand_extent.py", "grasp-test.rviz", "shoulder.py")
    revision = hashlib.sha256("".join(station.digest(HERE / f) for f in sources).encode()).hexdigest()
    from active.hand_voxel_gate import checkpoint, display_only

    hand_head = checkpoint()
    version = "OPENARM_GRASP_VIEW_VERSION=" + revision + (station.digest(Path(hand_head)) if hand_head else "")
    if prefix := os.environ.get("OPENARM_SHOULDER_VIEW"):
        version += "-" + station.digest(Path(prefix) / "lib/libopenarm_shoulder_view.so")
    if X9_REFERENCE:
        version += "-" + os.environ["OPENARM_X9_DIGEST"]
    if hand_head and display_only():
        version += "-preview"
    def rviz_reads(topic):
        return any(s.node_name == "rviz" for s in node.get_subscriptions_info_by_topic(topic))

    if running:
        # A viewer from the previous workstation layout survives between trials.
        until = time.monotonic() + 2.
        while time.monotonic() < until and not rviz_reads(TRACK_TOPIC):
            node.pump(.06)
        environment = subprocess.check_output(["systemctl", "--user", "show", unit,
                                               "-p", "Environment", "--value"], text=True)
        if version not in shlex.split(environment) or not rviz_reads(TRACK_TOPIC):
            if node.count_publishers(STOP_TOPIC):
                raise RuntimeError("A grasp test is using the existing viewer")
            subprocess.run(["systemctl", "--user", "stop", unit], check=True)
            running = False
    if not running:
        args = ["systemd-run", "--user", "--quiet", "--collect", f"--unit={unit}", "--setenv="+version]
        if isaac_io():
            args.append("--property=UnsetEnvironment=FASTDDS_DEFAULT_PROFILES_FILE ROS_DISCOVERY_SERVER")
        for name in ("DISPLAY", "XAUTHORITY", "ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY",
                     "RMW_IMPLEMENTATION", "PYTHONPATH", "OPENARM_GRASP_IO", "FASTRTPS_DEFAULT_PROFILES_FILE",
                     "OPENARM_X9_REFERENCE", "OPENARM_X9_DIGEST", "OPENARM_SHOULDER_VIEW",
                     "OPENARM_HAND_VOXEL_CHECKPOINT", "OPENARM_HAND_VOXEL_DISPLAY_ONLY"):
            if name in os.environ:
                args.append(f"--setenv={name}={os.environ[name]}")
        subprocess.run([*args, "/bin/bash", "-c", 'source /opt/ros/humble/setup.bash; exec "$@"',
                        "grasp-rviz", "/usr/bin/python3", str(Path(__file__).resolve()), "--view"],
                       check=True)
    until = time.monotonic() + 12
    while time.monotonic() < until:
        node.pump(.15)
        if all(rviz_reads(topic) for topic in ("/cod_grasp/status", TRACK_TOPIC)):
            return
    raise RuntimeError("RViz did not subscribe to /cod_grasp/status")


def observe(node, reader, watch, after_ns):
    info = {}
    # CameraInfo lives in domain 4 even if the manually started controller uses another domain.
    cameras = [reader.node.create_subscription(CameraInfo, f"/camera/{name}/color/camera_info",
               lambda msg, key=name: info.__setitem__(key, msg), qos_profile_sensor_data)
               for name in (CHEST, WRIST)]
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            node.pump(.05)
            frames, errors, _, _, _ = reader.snapshot()
            if errors or len(info) != 2 or watch.result is None or CHEST not in frames or node.last is None:
                continue
            if not after_ns < frames[CHEST][0] <= ns(node.last[1]):
                continue
            if watch.result.get("camera_pair_valid") is False:
                continue
            ts = watch.result["stamps"]
            if max(ts) - min(ts) > 45_000_000 or time.time_ns() - min(ts) > FRESH_NS:
                continue
            if not all(check_owner(reader.node, name, RGB, discovering=True) for name in (CHEST, WRIST)):
                continue
            return frames[CHEST], np.asarray(info[CHEST].k).reshape(3, 3), info[WRIST]
        raise RuntimeError("Live chest and wrist ROS images unavailable")
    finally:
        for camera in cameras:
            reader.node.destroy_subscription(camera)


def supported_ros_observation(samples, stamp, xml):
    """Use independently stamped ROS encoder samples on both sides of the image."""
    from active.prepare import supported_observation

    names = (*JOINTS, LEFT_FINGER)
    before = after = None
    for msg in samples:
        t = ns(msg)
        if t < stamp and (before is None or t > before[0]):
            before = t, msg
        if t >= stamp and (after is None or t < after[0]):
            after = t, msg
    if before is None or after is None:
        raise ValueError("No ROS encoder readings around the chest exposure")

    def positions(sample):
        t, msg = sample
        values = dict(zip(msg.name, msg.position))
        if len(msg.name) != len(values) or not all(n in values for n in names):
            raise ValueError("Incomplete ROS encoder sample")
        return np.array([(t, values[n]) for n in names])

    return supported_observation(
        {"names": names, "before": positions(before), "after": positions(after)},
        stamp, xml, shelf_auto=True,
    )


def supported_capture(node, watch, archive):
    first, _, _ = node.state(require_pair=True, startup_deadline=time.monotonic() + 6)
    node.ready()
    (stamp, frame), k, wrist = observe(node, node.grasp_reader, watch, first)
    fixture = grasp_fixture(frame, k)
    _, runtime, _ = station.temporal_sources()
    rig = json.loads((runtime / "config/camera-calibration.json").read_text())
    if wrist.header.frame_id == WRIST + "_color_optical_frame" and not any(wrist.d):
        fixture["observer_camera"] = dict(K=np.asarray(wrist.k).reshape(3, 3).tolist(),
            size=[wrist.height, wrist.width],
            hand_from_wrist=rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")])
    _, q, _ = node.state(require_pair=True, startup_deadline=time.monotonic() + 6)
    sample = supported_ros_observation((msg for _, msg in node.recent_joint_states.copy()), stamp, archive)
    return stamp, frame, q, sample, fixture


def save_hand_crops(folder, name, stamp, boxes, image):
    """Save only the camera regions used on entry to a hand hold."""
    h, w = image.shape[:2]
    for i, (x, y, width, height) in enumerate(boxes):
        lo = np.floor(np.array([x-8, y-8]) * [w/320, h/180]).astype(int).clip(0, [w, h])
        hi = np.ceil(np.array([x+width+8, y+height+8]) * [w/320, h/180]).astype(int).clip(0, [w, h])
        region = image[lo[1]:hi[1], lo[0]:hi[0]]
        if region.size:
            cv2.imwrite(str(folder / f"hand-{name}-{stamp}-{i}.jpg"), region)


def run(preview):
    with ExitStack() as stack:
        node = Native(False, ros_only=True, observe=preview)
        stack.callback(node.destroy_node)
        open_view(node)
        node.grasp_reader = camera_reader(stack)
        watch = HandFeed(node)
        node.current_shelf_boxes = watch.current_shelf_boxes
        node.current_pouch_track = lambda: (watch.result or {}).get("tracked_pouch")
        archive = (REFERENCE / "native.urdf").read_text()
        node.wait_direct_ready()
        stamp, frame, q, start, fixture = supported_capture(node, watch, archive)
        limits = joint_limits(archive)
        rest = (*active_rest_target(q[:-1], limits[:-1]), q[-1])
        require_recovery_evidence(q[:-1], limits[:-1], {"active": True, "shelf_auto": True, **start})
        if not preview and not sys.stdin.isatty():
            raise RuntimeError("Start the grasp test in an attended terminal")
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="direct-grasp-", dir=RUN_DIR))
        print(f"Workstation run {folder}", flush=True)
        node.grasp_folder = folder
        node.grasp_meshes = MESHES
        node.direct_start = True
        node.xml = archive
        node.startup_pose = q
        node.record_tracking(stack.enter_context((folder / "tracking.jsonl").open("x")))
        reference = station.ROOT / "research/three_bag_imitation/cod_snack_reference.jpg"
        (folder / "reference.jpg").write_bytes(reference.read_bytes())
        if not cv2.imwrite(str(folder / "initial.jpg"), frame):
            raise RuntimeError("Unable to record the live chest frame")
        from active.prepare import semantic

        (folder / "native.urdf").write_text(archive)
        semantic(folder)
        capture = hashlib.sha256((folder / "initial.jpg").read_bytes()).hexdigest()
        request = dict(active=True, grasp_test=True, shelf_auto=True, existing_driver=True,
                       capture_sha256=capture, stamp_ns=stamp, **start, **fixture)
        plan = station.plan(folder, request)
        plan["capture_sha256"] = capture
        verify(request, plan, auto=True, grasp=True)
        (folder / "plan.json").write_text(json.dumps(plan, allow_nan=False))
        node.existing_hold(q)
        print(f"RViz, live OpenArm ROS topics, camera streams and {plan['state_checks']} MoveIt checks ready.",
              flush=True)
        if preview:
            from active.client import planning

            with planning(folder, lambda: False, container=True) as planner:
                if start.get("support_recovery"):
                    answer = planner.request(dict(op="support_sweep", q=q, goal=rest), lambda: False)
                    print(f"Startup correction sweep ready. {answer['checked']} collision checks.", flush=True)
                answer = planner.request(dict(op="view", q=rest), lambda: False)
                if not answer.get("path"):
                    raise RuntimeError("No checked left observation path")
            print("Private workstation MoveIt worker ready.", flush=True)
            return
        guard = Guard("workstation", read_pair=watch.read)
        guard.grasp_test = True
        from active.hand_voxel_gate import checkpoint, display_only

        guard.voxel_gate = bool(checkpoint()) and not display_only()
        guard.voxel_only_stop = guard.voxel_gate and isaac_io()
        trial = os.environ.get("OPENARM_ISAAC_HAND_TRIAL") if isaac_io() else None
        if isaac_io():
            telemetry = node.create_publisher(String, EXPERIMENT_TOPIC, 10)

            def experiment_event(event, **detail):
                packet = dict(event=event, phase=getattr(node, "stage", "startup"),
                              stamp_ns=time.time_ns(), **detail)
                telemetry.publish(String(data=json.dumps(packet, allow_nan=False)))
                if event == "motion_state":
                    report(event, state=detail["state"])

            node.isaac_motion_state = lambda state: experiment_event("motion_state", state=state)

        if trial:
            if not guard.voxel_gate:
                raise RuntimeError("The Isaac hand trial requires the live Stage E guard")
            node.isaac_hand_trial = json.loads(Path(trial).read_text())
            node.isaac_experiment_event = experiment_event
            experiment_event("configuration", **node.isaac_hand_trial)

            def voxel_report(event, **detail):
                report(event, **detail)
                experiment_event(event, **detail)

        if guard.voxel_gate:
            guard.voxel_report = voxel_report if trial else report
            report("hand_guard_enabled", mode="voxel_sweep", head_sha256=station.digest(Path(checkpoint())),
                   fresh_ms=FRESH_NS // 1_000_000, preview=False, voxel_only_stop=guard.voxel_only_stop)
        publisher = node.create_publisher(Bool, STOP_TOPIC, LATCHED)
        held = node.create_publisher(MarkerArray, HELD_TOPIC, LATCHED)

        placed = False
        def show_grip(offset, *, rgb_corrected=False, released=False):
            nonlocal placed
            if node.context.ok():
                placed = released
                msg = held_markers(offset, rgb_corrected=rgb_corrected, released=released)
                stamp = node.get_clock().now().to_msg()
                for m in msg.markers:
                    m.header.stamp = stamp
                held.publish(msg)

        node.show_grip = show_grip
        node.show_grip(None)
        stack.callback(lambda: None if placed else node.show_grip(None))

        hand_log = stack.enter_context((folder / "hand-stop.jsonl").open("x", buffering=1))

        evidence_writer = stack.enter_context(ThreadPoolExecutor(max_workers=1))

        def status(stopped):
            publisher.publish(Bool(data=stopped))
            row = guard.status_sample or {}
            event = dict(stopped=stopped, phase=getattr(node, "stage", "startup"),
                         stamps=row.get("stamps"), chest_boxes=row.get("hands"),
                         wrist_boxes=row.get("wrist_boxes"), wrist_registered=bool(row.get("wrist_view")))
            evidence = {}
            if stopped:
                evidence = dict(chest_landmarks=row.get("hand_shapes"), wrist_landmarks=row.get("wrist_shapes"))
                with node.grasp_reader.lock:
                    for name, stamp, boxes in zip((CHEST, WRIST), row.get("stamps") or (),
                                                  (event["chest_boxes"], event["wrist_boxes"])):
                        if not boxes:
                            continue
                        image = dict(node.grasp_reader.decoded[name]).get(stamp)
                        if image is not None:
                            evidence_writer.submit(save_hand_crops, folder, name, stamp, boxes, image)
            hand_log.write(json.dumps(dict(time=time.time(), **event, **evidence)) + "\n")
            report("grasp_test_hand_stop", **event)
            if trial:
                experiment_event("stop", stopped=stopped, exposures_ns=event["stamps"],
                                 reason=guard.stop_reason if stopped else None,
                                 fresh_3d=bool(guard.hand_metric),
                                 decision=guard.voxel_decision if stopped else None,
                                 route_id=getattr(guard.route, "experiment_id", None))

        def refresh_grasp_support():
            exposure, _, _, sample, fresh = supported_capture(node, watch, archive)
            if any(fresh[key] != request[key] for key in ("grasp_fixture", "scene", "chest", "obstacles")):
                raise RuntimeError("Supported workcell changed during hand hold")
            report("supported_observation_refreshed", stamp_ns=exposure, matches=fresh["fixed_reference_matches"])
            return dict(active=True, grasp_test=True, shelf_auto=True, stamp_ns=exposure, **sample)

        guard.hand_status = status
        node.hand_guard = guard
        node.refresh_grasp_support = refresh_grasp_support
        status(False)
        from active.session import begin

        os.environ.update(OPENARM_ROUTE="active", OPENARM_SHELF_STOP="1",
                          OPENARM_SHELF_AUTO="1", OPENARM_GRASP_TEST="1")
        try:
            begin(node, rest, "package", keep_driver=True)
        except (RuntimeError, ValueError, OSError) as exc:
            (folder / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
            raise


if __name__ == "__main__":
    cv2.setNumThreads(1)
    viewer = sys.argv[1:] == ["--view"]
    if viewer:
        rclpy.init()
    else:
        # Unwind the active trial and publish the final marker while ROS is alive.
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        if viewer:
            view()
        else:
            run(preview=sys.argv[1:] == ["--preview"])
    except KeyboardInterrupt:
        sys.exit("STOP: operator interrupted the test")
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        sys.exit(f"STOP: {exc}")
    finally:
        rclpy.try_shutdown()
