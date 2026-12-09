"""Thor Temporal MASt3R RGB reconstruction for the workstation RViz display."""

from collections import deque
import json
import subprocess
import threading
import time

import message_filters
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage

from active.vision import CHEST, WRIST
from capture import INFO, ns
from geometry import rigid
from kinematics import Model
from route import JOINTS, LEFT_FINGER
from sim3d.stereo import MAX_SKEW_NS
from sim3d.temporal_pair import ORIGIN, VOXEL_M, TemporalPair
import station


def display_layers(result):
    """Decode the RGB head's surface evidence and two semantic classes."""
    geometry, classes = result["geometry"], result["classes"]
    mask = geometry[0] > 76
    # The model packs RGB multiplied by the surface support in channel zero.
    colors = np.rint(255. * geometry[4:7, mask].T / geometry[0, mask, None]).clip(0, 255).astype("u1")

    def centers(selected):
        return np.asarray(ORIGIN) + (np.argwhere(selected) + .5) * VOXEL_M

    return ((centers(mask), colors), (centers(classes == 1), None), (centers(classes == 2), None))


class GraspCloud:
    """Keep only the latest paired exposures. The worker has no ROS control interface."""

    def __init__(self, camera_node, folder, chest):
        self.pair = self.latest = None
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
                last = (0, 0)
                while not self.stop.wait(.015):
                    pair = self.pair
                    history = self.joints.copy()
                    if pair is None or time.time_ns() - min(ns(rgb) for rgb, _ in pair) > 350_000_000:
                        self.status = "WAITING FOR RGB PAIR"
                        continue
                    if not history:
                        self.status = "WAITING FOR /joint_states"
                        continue
                    stamps = tuple(ns(rgb) for rgb, _ in pair)
                    if any(s <= old for s, old in zip(stamps, last)):
                        continue
                    joints = [min(history, key=lambda row: abs(row[0] - s)) for s in stamps]
                    if any(abs(s - q[0]) > 25_000_000 for s, q in zip(stamps, joints)):
                        self.status = "WAITING FOR MATCHING JOINTS"
                        continue
                    if last[0] and max(s - old for s, old in zip(stamps, last)) > 1_000_000_000:
                        model.reset("camera_gap")
                    last = stamps
                    try:
                        views = [canonical(view(name, rgb, info), camera)
                                 for name, camera, (rgb, info) in zip((CHEST, WRIST), ("chest", "wrist"), pair)]
                        q = exposure_pose(views, joints, calibration)
                    except ValueError:
                        self.latest = None
                        self.status = "INVALID RGB PAIR"
                        model.reset("invalid_rgb_pair")
                        continue
                    result = model.infer(views, q)
                    if result["processed"]:
                        self.latest = min(stamps), display_layers(result)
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
