"""RGB monitoring and raised-wrist visual search."""

import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from active.worker import grasp_transform
from kinematics import transform
from route import JOINTS, LEFT_FINGER, SHELF
from taught import load_route

CHEST, WRIST = "camera1", "fixed_left"
MAX_AGE_NS = 220_000_000
FRAME_SIZE = (320, 180)


def candidate_views(observer):
    """Search from the checked observer, without assuming an optical hand transform."""
    yield np.array(observer)
    for j, delta in (
        (5, 0.16),
        (5, -0.16),
        (4, 0.20),
        (4, -0.20),
        (1, 0.10),
        (1, -0.10),
    ):
        q = np.array(observer, dtype=float)
        q[j] += delta
        yield q


def visual_score(frame, photo):
    from scene import printed_face

    try:
        poly, hits = printed_face(frame, photo)
    except (ValueError, RuntimeError):
        return 0.0
    size = np.array(frame.shape[1::-1])
    offset = np.linalg.norm(poly.mean(0) / size - 0.5)
    area = cv2.contourArea(poly) / np.prod(size)
    return float(
        0.45 * min(hits / 50, 1)
        + 0.3 * min(area / 0.07, 1)
        + 0.25 * max(0, 1 - 2 * offset)
    )


def small(frame):
    return cv2.GaussianBlur(
        cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA), (5, 5), 0
    )


def foreground(reference, image, mask):
    delta = cv2.absdiff(reference, image).max(axis=2)
    changed = ((delta > 26) & (mask == 0)).astype("u1")
    clean = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), "u1"))
    n, _, stats, _ = cv2.connectedComponentsWithStats(clean)
    return 0 if n == 1 else int(stats[1:, cv2.CC_STAT_AREA].max())


def vertices(xml):
    """Use the local V10 collision hulls. No rendering or depth subscriptions."""
    from ament_index_python.packages import get_package_share_directory

    root = Path(get_package_share_directory("openarm_description"))
    result = []
    for link in ET.fromstring(xml).findall("link"):
        name = link.get("name")
        if not name.startswith(("openarm_left_", "openarm_right_")):
            continue
        for col in link.findall("collision"):
            mesh = col.find("geometry/mesh")
            if mesh is None or not mesh.get("filename", "").startswith(
                "package://openarm_description/"
            ):
                raise ValueError("unsupported collision hull")
            data = (root / mesh.get("filename").split("/", 3)[-1]).read_bytes()
            count = int.from_bytes(data[80:84], "little")
            if len(data) != 84 + 50 * count:
                raise ValueError("expected V10 binary STL")
            xyz = np.ndarray((count, 3, 3), "<f4", data, 96, (50, 12, 4)).reshape(-1, 3)
            xyz = np.unique(xyz, axis=0) * np.fromstring(
                mesh.get("scale", "1 1 1"), sep=" "
            )
            xyz = xyz[ConvexHull(xyz).vertices]
            T = transform(col.find("origin"))
            result.append((name, xyz @ T[:3, :3].T + T[:3, 3]))
    if not result:
        raise ValueError("no collision hulls")
    return result


CORNERS = np.array(list(product((-1, 1), repeat=3)))


class Projection:
    def __init__(self, node, req):
        self.model = node.model
        self.links = vertices(node.xml)
        self.links.append(
            ("openarm_left_hand", CORNERS * [0.10, 0.10, 0.08] + [0, 0, 0.035])
        )
        chest = req["chest"]
        self.P = np.array(chest["K"]) @ np.linalg.inv(chest["base_from_chest"])[:3, :]
        self.P[:2] *= (np.array(FRAME_SIZE) / chest["size"][::-1])[:, None]
        self.lf = req["joints"][LEFT_FINGER]
        self.bag = grasp_transform(load_route()["packets"][0])

    def draw(self, mask, xyz):
        uvz = xyz @ self.P[:, :3].T + self.P[:, 3]
        uvz = uvz[uvz[:, 2] > 0.09]
        if len(uvz) >= 3:
            uv = np.rint(uvz[:, :2] / uvz[:, 2:]).astype("i4")
            cv2.fillConvexPoly(mask, cv2.convexHull(uv), 1)

    def mask(self, q, carrying=False, released=None):
        frames = self.model.frames(dict(zip((*JOINTS, LEFT_FINGER), [*q, self.lf])))
        base = np.linalg.inv(frames["openarm_body_link0"])
        mask = np.zeros(FRAME_SIZE[::-1], "u1")
        for name, vertices_ in self.links:
            T = base @ frames[name]
            self.draw(mask, vertices_ @ T[:3, :3].T + T[:3, 3])
        if carrying:
            T = base @ frames[SHELF["tip_link"]] @ self.bag
            self.draw(mask, (CORNERS * [0.020, 0.075, 0.100]) @ T[:3, :3].T + T[:3, 3])
        if released is not None:
            self.draw(
                mask, CORNERS * (released[1] - released[0]) / 2 + released.mean(0)
            )
        return cv2.dilate(mask, np.ones((9, 9), "u1"))


def check_time(stamp, previous, now):
    if stamp <= previous or not -25_000_000 <= now - stamp <= MAX_AGE_NS:
        raise RuntimeError("stale or reversed camera timestamp")


class Cameras:
    """The projection is only an image-change interlock. Blind volumes require supervision."""

    def __init__(self, node, folder, req):
        from capture import CAMERAS, RGB, check_owner
        from chest_depth import camera_owner
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage

        cv2.setNumThreads(1)
        self.node = node
        self.folder = folder
        self.expected_size = tuple(req["chest"]["size"])
        self.project = Projection(node, req)
        self.reference = small(cv2.imread(str(folder / "initial.jpg")))
        self.initial = self.project.mask([req["joints"][n] for n in JOINTS])
        self.last_mask = self.initial
        self.last_stamp = 0
        self.released = None
        self.carrying = self.require_wrist = self.enabled = False
        self.frames, self.sources, self.errors = {}, {}, {}
        self.reason = None
        self.next_inventory = 0.0
        self.subs = []
        for camera in (CHEST, WRIST):
            self.sources[camera] = (
                camera_owner(camera, CAMERAS[camera]),
                check_owner(node, camera, RGB),
            )
            if not self.sources[camera][0]:
                raise RuntimeError("camera serial or launch not verified")

            # Each callback has exactly one argument under rclpy Humble.
            def callback(name):
                return lambda msg: self.receive(name, msg)

            self.subs.append(
                node.create_subscription(
                    CompressedImage,
                    "/camera/" + camera + RGB,
                    callback(camera),
                    QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
                )
            )

    def __enter__(self):
        self.pool = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *args):
        for sub in self.subs:
            self.node.destroy_subscription(sub)
        self.pool.shutdown(wait=False, cancel_futures=True)

    def receive(self, name, msg):
        from capture import ns

        try:
            stamp = ns(msg)
            if msg.header.frame_id != name + "_color_optical_frame":
                raise ValueError("unexpected optical frame")
            check_time(stamp, self.frames.get(name, (0,))[0], time.time_ns())
            image = cv2.imdecode(np.frombuffer(msg.data, "u1"), 1)
            if image is None or image.shape[0] < 180 or image.shape[1] < 320:
                raise ValueError("invalid compressed RGB")
            if name == CHEST and image.shape[:2] != self.expected_size:
                raise ValueError("chest resolution changed")
            self.frames[name] = stamp, image
            self.errors.pop(name, None)
        except (RuntimeError, ValueError, cv2.error) as exc:
            self.errors[name] = str(exc)

    def ready(self, player):
        deadline = time.monotonic() + 4.0
        while CHEST not in self.frames:
            if time.monotonic() > deadline:
                raise RuntimeError(f"chest RGB unavailable {self.errors}")
            player.wait(0.04)
        self.enabled = True
        player.wait(0.4)

    def check_source(self):
        from capture import CAMERAS, RGB, check_owner
        from chest_depth import camera_owner

        if time.monotonic() >= self.next_inventory:
            for camera, expected in self.sources.items():
                if (
                    camera_owner(camera, CAMERAS[camera]),
                    check_owner(self.node, camera, RGB),
                ) != expected:
                    raise RuntimeError("camera source changed")
            self.next_inventory = time.monotonic() + 1.0

    def blocked(self, q):
        if not self.enabled:
            return False
        self.check_source()
        for camera in (CHEST, WRIST) if self.require_wrist else (CHEST,):
            if camera in self.errors or camera not in self.frames:
                self.reason = f"invalid RGB {camera}"
                return True
            stamp, image = self.frames[camera]
            if time.time_ns() - stamp > MAX_AGE_NS:
                self.reason = f"stale RGB {camera}"
                return True
            if camera == WRIST and image[::8, ::8].std() < 8:
                self.reason = "wrist covered"
                return True
        stamp, frame = self.frames[CHEST]
        if self.last_stamp != stamp:
            mask = self.project.mask(q, self.carrying, self.released)
            ignore = mask | self.initial | self.last_mask
            count = foreground(self.reference, small(frame), ignore)
            self.last_mask = mask
            self.last_stamp = stamp
            self.image_reason = (
                f"RGB change {count} px"
                if count >= 60
                else "insufficient visible area"
                if ignore.mean() > 0.72
                else None
            )
        self.reason = self.image_reason
        return self.reason is not None

    def quality(self, player):
        after = time.time_ns()
        scores = []
        deadline = time.monotonic() + 4.0
        while len(scores) < 3 and time.monotonic() < deadline:
            player.wait(0.025)
            if WRIST not in self.frames or WRIST in self.errors:
                continue
            stamp, image = self.frames[WRIST]
            if stamp <= after or time.time_ns() - stamp > MAX_AGE_NS:
                continue
            future = self.pool.submit(
                visual_score, image, self.folder / "reference.jpg"
            )
            while not future.done():
                if time.monotonic() >= deadline:
                    raise TimeoutError("wrist scoring timeout")
                player.wait(0.02)
            scores.append(future.result())
            after = stamp
        if len(scores) != 3:
            raise RuntimeError("no fresh raised wrist observations")
        return float(np.median(scores))
