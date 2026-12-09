"""Thor Temporal MASt3R RGB reconstruction for the workstation RViz display."""

from collections import deque
from itertools import product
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

from active.hand_stop import FRESH_NS
from active.vision import CHEST, WRIST
from active.pouch import reference_bounds
from capture import INFO, ns
from geometry import rigid
from kinematics import Model
from route import JOINTS, LEFT_FINGER
from scene import printed_face
from sim3d.dual_world import mask_at, project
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


def pouch_image(jpeg, shelf_pixels=None):
    """Match the registered package artwork on the chest exposure used by Thor."""
    image = cv2.imdecode(np.frombuffer(jpeg, "u1"), cv2.IMREAD_COLOR)
    mask = np.zeros(image.shape[:2], "u1")
    try:
        search = image
        if shelf_pixels is not None:
            footprint = mask.copy()
            cv2.fillConvexPoly(footprint, cv2.convexHull(np.rint(shelf_pixels).astype("i4")), 1)
            search = cv2.bitwise_and(image, image, mask=cv2.dilate(footprint, np.ones((15, 15), "u1")))
        face, _ = printed_face(search)
    except (ValueError, RuntimeError):
        return image, mask
    corners = np.rint(face).astype("i4")
    cv2.fillConvexPoly(mask, corners, 1)
    cv2.polylines(image, [corners], True, (255, 85, 30), 3, cv2.LINE_AA)
    x, y = corners.min(axis=0)
    cv2.putText(image, "Pouch", (x, max(50, y - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (255, 85, 30), 2, cv2.LINE_AA)
    return image, mask


def pouch_surface(result, mask, bounds=None):
    """Use only Thor's chest returns at the pixels of this package print."""
    uv = result["image_uv"][0].reshape(-1, 2)
    supported = (result["point_confidence"][0].ravel() > 1.) & mask_at(mask, uv)
    points = result["pointmap_base"][0].reshape(-1, 3)[supported]
    if bounds is not None:
        lo, hi = bounds
        points = points[np.all((points >= lo - VOXEL_M) & (points <= hi + VOXEL_M), axis=1)]
    if len(points) < 8:
        return points[:0], []
    lo, hi = np.percentile(points, [1, 99], axis=0)
    return points, [(0, 1, (hi + lo) / 2, hi - lo + VOXEL_M)]


class VisibleHands:
    """Track only current, uniquely triangulated landmarks in the RViz base frame."""

    def __init__(self):
        self.last = (0, 0)
        self.previous = {}
        self.next_id = 1

    def update(self, row, chest, now):
        from hand_relation import associate
        from sim3d.hand_motion import MAX_SPEED, STEP_M
        from sim3d.stereo import RAW_HW, StereoError

        stamps = tuple(row["stamps"])
        dt = (min(stamps) - min(self.last)) * 1e-9
        ordered = all(t > old for t, old in zip(stamps, self.last))
        self.last = stamps
        wrist = row.get("wrist_view")
        shapes = (row["hand_shapes"], row["wrist_shapes"])
        current = []
        if (ordered and chest and all(shapes) and wrist and len(wrist["candidates"]) == 1
                and max(stamps) <= now < min(stamps) + FRESH_NS and max(stamps)-min(stamps) <= 40_000_000
                and tuple(chest["size"]) == tuple(wrist["size"]) == RAW_HW):
            views = [dict(K=chest["K"], base_from_optical=chest["base_from_chest"]),
                     dict(K=wrist["K"], base_from_optical=wrist["candidates"][0])]
            boxes = {i: [2 * np.asarray(shape[:21]) for shape in hands] for i, hands in enumerate(shapes)}
            try:
                current, _ = associate(views, boxes)
            except (ValueError, StereoError):
                pass
        centers = [hand["box"].mean(axis=0) for hand in current]
        ids = list(self.previous)
        assigned = {}
        if centers and ids and 0 < dt <= FRESH_NS * 1e-9:
            distances = np.linalg.norm(np.asarray(centers)[:, None] - list(self.previous.values()), axis=2)
            for i, row_dist in enumerate(distances):
                j = int(row_dist.argmin())
                near = row_dist[j] + 2 * STEP_M
                if (row_dist[j] <= MAX_SPEED * dt and sum(row_dist < near) == 1
                        and sum(distances[:, j] < near) == 1):
                    assigned[i] = ids[j]
        self.previous = {}
        objects = []
        for i, (center, hand) in enumerate(zip(centers, current)):
            if i not in assigned:
                assigned[i] = self.next_id
                self.next_id += 1
            track = assigned[i]
            self.previous[track] = center
            objects.append((1, track, center, np.ptp(hand["box"], axis=0)))
        return objects


class GraspCloud:
    """Keep only the latest paired exposures. The worker has no ROS control interface."""

    def __init__(self, camera_node, folder, chest, scene):
        self.pair = self.latest = self.chest_image = None
        self.joints = deque(maxlen=256)
        self.status = "STARTING THOR"
        self.stop = threading.Event()
        self.folder, self.chest = folder, chest
        self.reference = reference_bounds(scene)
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
        while not self.stop.is_set():
            self.stream()
            self.stop.wait(2)

    def stream(self):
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
                    if pair is None or time.time_ns() - min(ns(rgb) for rgb, _ in pair) > 350_000_000:
                        self.status = "WAITING FOR RGB PAIR"
                        continue
                    stamps = tuple(ns(rgb) for rgb, _ in pair)
                    if any(s <= old for s, old in zip(stamps, seen)):
                        continue
                    history = self.joints.copy()
                    if not history:
                        self.status = "WAITING FOR /joint_states"
                        continue
                    joints = [min(history, key=lambda row: abs(row[0]-stamp)) for stamp in stamps]
                    if any(abs(stamp-q[0]) > 25_000_000 for stamp, q in zip(stamps, joints)):
                        self.status = "WAITING FOR MATCHING JOINTS"
                        continue
                    seen = stamps
                    try:
                        views = [canonical(view(name, rgb, info), camera)
                                 for name, camera, (rgb, info) in zip((CHEST, WRIST), ("chest", "wrist"), pair)]
                        q = exposure_pose(views, joints, calibration)
                        corners = np.array(list(product(*self.reference.T)))
                        pixels, depth = project(corners, views[0])
                        if np.min(depth) <= 0.:
                            raise ValueError("Surveyed shelf is behind the chest camera")
                        frame, mask = pouch_image(views[0]["jpeg"], pixels)
                        self.chest_image = stamps[0], frame
                    except ValueError:
                        self.status = "INVALID RGB PAIR"
                        model.reset("invalid_rgb_pair")
                        continue
                    if last[0] and max(s - old for s, old in zip(stamps, last)) > 1_000_000_000:
                        model.reset("camera_gap")
                    last = stamps
                    # The existing "rgbd" output profile adds per-pixel XYZ and UV to RGB inference.
                    result = model.infer(views, q, features="rgbd")
                    if result["processed"]:
                        pouch, objects = pouch_surface(result, mask, self.reference)
                        self.latest = GraspMap(min(stamps), display_layers(result, pouch), objects, self.chest_image)
                        self.status = "RGB PAIR / NOMINAL WRIST MOUNT"
                    else:
                        self.status = result["failure"]
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            self.status = "INFERENCE UNAVAILABLE"
            print(f"Thor Temporal MASt3R: {exc}", flush=True)

    def close(self):
        self.stop.set()
        self.thread.join()
