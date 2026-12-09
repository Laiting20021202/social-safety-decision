"""Thor Temporal MASt3R RGB reconstruction for the workstation RViz display."""

from collections import deque
import json
import subprocess
import threading
import time
from typing import NamedTuple

import cv2
import message_filters
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage

from active.vision import CHEST, WRIST
from capture import INFO, ns
from geometry import rigid
from kinematics import Model
from route import JOINTS, LEFT_FINGER
from scene import printed_face
from sim3d.dual_world import mask_at
from sim3d.stereo import MAX_SKEW_NS
from sim3d.temporal_pair import ORIGIN, VOXEL_M, TemporalPair
import station


class GraspMap(NamedTuple):
    stamp: int
    layers: tuple
    objects: list
    chest: tuple


def display_layers(result, pouch=None):
    """Decode the RGB head's surface evidence and two semantic classes."""
    geometry, classes = result["geometry"], result["classes"]
    mask = geometry[0] > 76
    # The model packs RGB multiplied by the surface support in channel zero.
    colors = np.rint(255. * geometry[4:7, mask].T / geometry[0, mask, None]).clip(0, 255).astype("u1")

    def centers(selected):
        return np.asarray(ORIGIN) + (np.argwhere(selected) + .5) * VOXEL_M

    if pouch is None:
        pouch = centers(mask & (classes == 2))
    return ((centers(mask), colors), (centers(mask & (classes == 1)), None), (pouch, None))


def pouch_image(jpeg):
    """Match the registered package artwork on the chest exposure used by Thor."""
    image = cv2.imdecode(np.frombuffer(jpeg, "u1"), cv2.IMREAD_COLOR)
    mask = np.zeros(image.shape[:2], "u1")
    try:
        face, _ = printed_face(image)
    except (ValueError, RuntimeError):
        return image, mask
    corners = np.rint(face).astype("i4")
    cv2.fillConvexPoly(mask, corners, 1)
    cv2.polylines(image, [corners], True, (255, 85, 30), 3, cv2.LINE_AA)
    x, y = corners.min(axis=0)
    cv2.putText(image, "Pouch", (x, max(50, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (255, 85, 30), 2, cv2.LINE_AA)
    return image, mask


def pouch_surface(result, mask):
    """Use only Thor's chest returns at the pixels of this package print."""
    uv = result["image_uv"][0].reshape(-1, 2)
    supported = (result["point_confidence"][0].ravel() > 1.) & mask_at(mask, uv)
    points = result["pointmap_base"][0].reshape(-1, 3)[supported]
    if len(points) < 8:
        return points[:0], []
    lo, hi = np.percentile(points, [1, 99], axis=0)
    return points, [(0, 1, (hi + lo) / 2, hi - lo + VOXEL_M)]


class GraspCloud:
    """Keep only the latest paired exposures. The worker has no ROS control interface."""

    def __init__(self, camera_node, folder, chest):
        self.pair = self.latest = self.chest_image = None
        self.joints = deque(maxlen=256)
        self.status = "STARTING THOR"
        self.stop = threading.Event()
        self.folder, self.chest = folder, chest
        sources = []
        for name in (CHEST, WRIST):
            for kind, topic in ((CompressedImage, f"/cod_grasp/input/{name}"),
                                (CameraInfo, f"/camera/{name}{INFO}")):
                sources.append(message_filters.Subscriber(camera_node, kind, topic, qos_profile=qos_profile_sensor_data))
        self.sync = message_filters.ApproximateTimeSynchronizer(sources, 20, MAX_SKEW_NS / 1e9)
        self.sync.registerCallback(self.receive)
        self.thread = threading.Thread(target=self.run, name="thor-grasp-cloud", daemon=True)
        self.thread.start()

    def receive(self, chest, chest_info, wrist, wrist_info):
        if max(abs(ns(chest) - ns(chest_info)), abs(ns(wrist) - ns(wrist_info))) <= 25_000_000:
            self.pair = ((chest, chest_info), (wrist, wrist_info))

    def feedback(self, stamp, values):
        self.joints.append((stamp, [values[n] for n in (*JOINTS, LEFT_FINGER)]))

    def run(self):
        from hand_camera_source import view
        from hand_observe import canonical, exposure_pose

        try:
            _, runtime, _ = station.temporal_sources()
            rig = json.loads((runtime / "config/camera-calibration.json").read_text())
            wrist = rig["link_from_optical"][rig["camera_links"].index("openarm_left_hand")]
            calibration = Model((self.folder / "native.urdf").read_text()), rigid(self.chest), rigid(wrist)
            with TemporalPair() as model:
                print(f"Thor Temporal MASt3R ready, RGB head {model.model['head_sha256']}", flush=True)
                self.status = "WAITING FOR RGB PAIR / JOINTS"
                seen = last = (0, 0)
                while not self.stop.wait(.015):
                    pair = self.pair
                    history = self.joints.copy()
                    if pair is None or time.time_ns() - min(ns(rgb) for rgb, _ in pair) > 350_000_000:
                        self.status = "WAITING FOR RGB PAIR"
                        continue
                    stamps = tuple(ns(rgb) for rgb, _ in pair)
                    if any(s <= old for s, old in zip(stamps, seen)):
                        continue
                    seen = stamps
                    try:
                        views = [canonical(view(name, rgb, info), camera)
                                 for name, camera, (rgb, info) in zip((CHEST, WRIST), ("chest", "wrist"), pair)]
                        frame, mask = pouch_image(views[0]["jpeg"])
                        self.chest_image = stamps[0], frame
                        if not history:
                            self.status = "WAITING FOR /joint_states"
                            continue
                        joints = [min(history, key=lambda row: abs(row[0] - s)) for s in stamps]
                        if any(abs(s - q[0]) > 25_000_000 for s, q in zip(stamps, joints)):
                            self.status = "WAITING FOR MATCHING JOINTS"
                            continue
                        q = exposure_pose(views, joints, calibration)
                    except ValueError:
                        self.latest = None
                        self.status = "INVALID RGB PAIR"
                        model.reset("invalid_rgb_pair")
                        continue
                    if last[0] and max(s - old for s, old in zip(stamps, last)) > 1_000_000_000:
                        model.reset("camera_gap")
                    last = stamps
                    # The existing "rgbd" output profile adds per-pixel XYZ and UV to RGB inference.
                    result = model.infer(views, q, features="rgbd")
                    if result["processed"]:
                        pouch, objects = pouch_surface(result, mask)
                        self.latest = GraspMap(min(stamps), display_layers(result, pouch), objects, self.chest_image)
                        self.status = "RGB PAIR / NOMINAL WRIST MOUNT"
                    else:
                        self.latest = None
                        self.status = result["failure"]
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            self.latest = None
            self.status = "INFERENCE UNAVAILABLE"
            print(f"Thor Temporal MASt3R: {exc}", flush=True)

    def close(self):
        self.stop.set()
        self.thread.join()
