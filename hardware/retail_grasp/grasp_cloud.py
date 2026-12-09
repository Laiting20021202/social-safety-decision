"""Live measured RGB-D and print labels for the workstation view."""

import threading
import time

import cv2
import numpy as np

from active.shelf_stop import grasp_fixture
from active.vision import CHEST
from capture import ns
from geometry import points, project
from scene import printed_face


def aligned_depth(msg):
    if (msg.header.frame_id != "camera1_color_optical_frame"
            or "16UC1" not in msg.format or "compressedDepth" not in msg.format):
        raise ValueError("unexpected chest depth frame")
    raw = bytes(msg.data)
    offset = raw.find(b"\x89PNG\r\n\x1a\n", 0, 32)
    if offset < 0:
        raise ValueError("invalid depth PNG")
    depth = cv2.imdecode(np.frombuffer(raw[offset:], "u1"), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError("invalid aligned depth")
    return depth


def measured_points(image, depth, k, base, polygon=None):
    if depth.shape != image.shape[:2]:
        raise ValueError("RGB and aligned depth shapes disagree")
    z = depth.astype("f4") * .001
    v, u = np.where((z > .16) & (z < 1.2))
    v, u = v[::8], u[::8]
    xyz = project(base, points((image, z, k), np.c_[u, v]))
    keep = np.all((xyz > [-.04, -.5, -.03]) & (xyz < [.76, .45, .79]), axis=1)
    label = np.zeros(depth.shape, "u1")
    if polygon is not None:
        cv2.fillConvexPoly(label, np.rint(polygon).astype("i4"), 1)
    return xyz[keep], image[v[keep], u[keep], ::-1], xyz[keep & (label[v, u] > 0)]


class GraspCloud:
    """Compute display-only depth and recognition from one matched exposure."""

    def __init__(self, reader):
        self.reader = reader
        self.k = self.depth = self.latest = None
        self.status = "WAITING FOR RGB-D"
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def camera_info(self, msg):
        if msg.header.frame_id == "camera1_color_optical_frame":
            self.k = np.asarray(msg.k).reshape(3, 3)

    def receive(self, msg):
        try:
            self.depth = (ns(msg), aligned_depth(msg))
        except ValueError as exc:
            self.status = str(exc)

    def run(self):
        last = 0
        base = None
        while not self.stop.wait(.04):
            k, depth = self.k, self.depth
            if k is None or depth is None or depth[0] == last:
                continue
            stamp, image_depth = depth
            if not 0 <= time.time_ns() - stamp <= 600_000_000:
                continue
            with self.reader.lock:
                frames = tuple(self.reader.decoded[CHEST])
            if not frames:
                continue
            rgb_stamp, image = min(frames, key=lambda frame: abs(frame[0] - stamp))
            if abs(rgb_stamp - stamp) > 25_000_000:
                continue
            last = stamp
            try:
                if base is None:
                    base = np.asarray(grasp_fixture(image, k)["chest"]["base_from_chest"])
                try:
                    polygon, _ = printed_face(image)
                except (ValueError, RuntimeError, cv2.error):
                    polygon = None
                xyz, rgb, pouch = measured_points(image, image_depth, k, base, polygon)
                self.latest = stamp, xyz, rgb, pouch
                self.status = "POUCH PRINT DETECTED" if len(pouch) else "LIVE CHEST DEPTH"
            except (OSError, ValueError, RuntimeError, cv2.error) as exc:
                self.status = str(exc)

    def close(self):
        self.stop.set()
        self.thread.join()
