"""RGB monitoring and raised-wrist visual search."""

import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import pairwise, product
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from active.background import ALARM_AREA, change_region, chest_change
from active.worker import grasp_transform
from kinematics import transform
from route import JOINTS, LEFT_FINGER, SHELF
from taught import load_route

CHEST, WRIST = "camera1", "fixed_left"
MAX_AGE_NS = 220_000_000
PAIR_SKEW_NS = 45_000_000
FRAME_SIZE = (320, 180)


def shelf_observer(observer):
    """Raise the V10 shelf view before transit planning, keeping the rigid mount."""
    goal = np.array(observer, dtype=float)
    goal[3] = max(goal[3], 1.6928)  # nominal J4 1.5028 + 0.19 rad
    return goal


def candidate_views(observer, *, shelf_auto=False):
    """Search from the checked observer, without assuming an optical hand transform."""
    if shelf_auto:
        observer = shelf_observer(observer)
    yield np.array(observer)
    for j, delta in (
        (5, 0.16),
        (5, -0.16),
        (4, 0.20),
        (4, -0.20),
        (1, 0.10),
        (1, -0.10),
    ):
        # This offset lowers the stationary fingers into the shelf access
        # lane in the V10 deep-reach contact regression.
        if shelf_auto and j == 4 and delta > 0:
            continue
        q = np.array(observer, dtype=float)
        q[j] += delta
        yield q


def visual_score(frame, photo):
    return match_frame(frame, photo)["score"]


def match_frame(frame, photo):
    from scene import printed_face

    try:
        poly, hits = printed_face(frame, photo)
    except (ValueError, RuntimeError) as exc:
        return {"score": 0.0, "reason": str(exc)}
    size = np.array(frame.shape[1::-1])
    offset = np.linalg.norm(poly.mean(0) / size - 0.5)
    area = cv2.contourArea(poly) / np.prod(size)
    score = float(
        0.45 * min(hits / 50, 1)
        + 0.3 * min(area / 0.07, 1)
        + 0.25 * max(0, 1 - 2 * offset)
    )
    return {"score": score, "inliers": int(hits)}


def small(frame):
    return cv2.GaussianBlur(
        cv2.resize(frame, FRAME_SIZE, interpolation=cv2.INTER_AREA), (5, 5), 0
    )


def foreground(reference, image, mask):
    return change_region(reference, image, mask)[0]


def vertices(xml, root=None):
    """Use the local V10 collision hulls. No rendering or depth subscriptions."""
    if root is None:
        from ament_index_python.packages import get_package_share_directory

        root = Path(get_package_share_directory("openarm_description"))
    root = Path(root).resolve()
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
            relative = Path(
                mesh.get("filename").removeprefix("package://openarm_description/")
            )
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("collision mesh outside V10 description")
            # ament symlink-install can put the package assets in its source tree.
            data = (root / relative).read_bytes()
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
    def __init__(self, node, req, *, mesh_root=None):
        self.model = node.model
        self.wrist_rgb = req.get("wrist_rgb")
        self.links = vertices(node.xml, mesh_root)
        self.links.append(
            ("openarm_left_hand", CORNERS * [0.10, 0.10, 0.08] + [0, 0, 0.035])
        )
        chest = req["chest"]
        self.P = np.array(chest["K"]) @ np.linalg.inv(chest["base_from_chest"])[:3, :]
        self.P[:2] *= (np.array(FRAME_SIZE) / chest["size"][::-1])[:, None]
        self.lf = req["joints"][LEFT_FINGER]
        self.nominal = grasp_transform(load_route()["packets"][0])
        self.bag = self.nominal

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


def matched_exposures(history, now, *, after=(0, 0)):
    """Newest complete pair of valid decoded exposures, irrespective of callback order."""
    candidates = (
        (a, b)
        for a, b in product(history[CHEST], history[WRIST])
        if a > after[0] and b > after[1] and abs(a - b) <= PAIR_SKEW_NS
        and -25_000_000 <= now - max(a, b)
        and now - min(a, b) <= MAX_AGE_NS
    )
    return max(
        candidates, key=lambda pair: (min(pair), -abs(pair[0] - pair[1])), default=None
    )


class RGBReader:
    """A subscription-only executor keeps decoding both streams during planning RPCs."""

    def __init__(self, expected_size, *, independent=False):
        self.independent = independent
        self.expected_size = expected_size
        self.frames, self.errors, self.faults = {}, {}, {}
        self.decoded = {name: deque(maxlen=8) for name in (CHEST, WRIST)}
        self.history = {name: deque(maxlen=8) for name in (CHEST, WRIST)}
        self.arrivals, self.intervals = {}, {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.failure = None

    def start(self, context, *, subscribe=True):
        from capture import RGB
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import CompressedImage

        self.node = Node(
            "active_rgb_reader",
            context=context,
            use_global_arguments=False,
            enable_rosout=False,
            start_parameter_services=False,
        )
        self.executor = SingleThreadedExecutor(context=context)

        def callback(name):
            return lambda msg: self.receive(name, msg)

        try:
            for camera in (CHEST, WRIST) if subscribe else ():
                self.node.create_subscription(
                    CompressedImage,
                    "/camera/" + camera + RGB,
                    callback(camera),
                    QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
                )
            self.executor.add_node(self.node)
            self.thread = threading.Thread(
                target=self.spin, name="active-rgb", daemon=True
            )
            self.thread.start()
        except BaseException:
            self.executor.shutdown()
            self.node.destroy_node()
            raise

    def spin(self):
        try:
            while not self.stop.is_set() and self.node.context.ok():
                self.executor.spin_once(timeout_sec=0.05)
        except (RuntimeError, ValueError, OSError, cv2.error) as exc:
            self.failure = str(exc)

    def close(self):
        self.stop.set()
        self.executor.wake()
        self.thread.join()
        self.executor.shutdown()
        self.node.destroy_node()

    def snapshot(self):
        if self.failure is not None or not self.thread.is_alive():
            raise RuntimeError(f"RGB reader stopped: {self.failure}")
        with self.lock:
            # An invalid callback must reach the interlock even if a later
            # good image arrived between two motion-loop observations.
            errors = self.faults | self.errors
            self.faults.clear()
            return (
                self.frames.copy(),
                errors,
                self.arrivals.copy(),
                self.intervals.copy(),
                {name: tuple(queue) for name, queue in self.history.items()},
            )

    def receive(self, name, msg):
        from capture import ns

        now = time.time_ns()
        with self.lock:
            if name in self.arrivals:
                self.intervals[name] = round((now - self.arrivals[name]) / 1e6, 1)
            self.arrivals[name] = now
        try:
            stamp = ns(msg)
            if msg.header.frame_id != name + "_color_optical_frame":
                raise ValueError("unexpected optical frame")
            check_time(stamp, self.frames.get(name, (0,))[0], now)
            image = cv2.imdecode(np.frombuffer(msg.data, "u1"), 1)
            if image is None or image.shape[0] < 180 or image.shape[1] < 320:
                raise ValueError("invalid compressed RGB")
            if name == CHEST and image.shape[:2] != self.expected_size:
                raise ValueError("chest resolution changed")
            with self.lock:
                self.frames[name] = stamp, image
                self.history[name].append(stamp)
                self.decoded[name].append((stamp, image))
                self.errors.pop(name, None)
        except (RuntimeError, ValueError, cv2.error) as exc:
            with self.lock:
                self.errors[name] = self.faults[name] = str(exc)
                for camera in ((name,) if self.independent else (CHEST, WRIST)):
                    self.history[camera].clear()
                    self.decoded[camera].clear()


class Cameras:
    """The projection is only an image-change interlock. Blind volumes require supervision."""

    hand_guard = None
    ros_only = False
    checked_count = 0
    last_image = None
    change = None
    evidence = None
    alignment = None
    corrected_count = 0
    last_alignment_report = 0

    def __init__(self, node, folder, req):
        cv2.setNumThreads(1)
        self.node = node
        self.ros_only = getattr(node, "ros_only", False) is True
        self.folder = folder
        self.hand_guard = vars(node).get("hand_guard")
        self.expected_size = tuple(req["chest"]["size"])
        self.project = Projection(node, req, mesh_root=getattr(node, "grasp_meshes", None))
        self.initial_image = cv2.imread(str(folder / "initial.jpg"))
        self.reference = small(self.initial_image)
        self.chest = req["chest"]
        self.print_tracker = None
        self.watch_wrist = False
        exposure = req.get("measured_joints", req["joints"])
        self.initial = self.project.mask([exposure[n] for n in JOINTS])
        self.last_mask = self.initial
        self.last_stamp = 0
        self.released = None
        self.carrying = self.require_wrist = self.enabled = False
        self.frames, self.sources, self.errors = {}, {}, {}
        self.reason = None
        self.arrivals = {}
        self.intervals = {}
        self.source_ms = None
        self.next_inventory = 0.0
        self.reader = getattr(node, "grasp_reader", None) or RGBReader(self.expected_size)

    def __enter__(self):
        import rclpy
        from rclpy.context import Context
        from capture import CAMERAS, RGB, check_owner
        from chest_depth import camera_owner
        from ros_domains import CAMERA_DOMAIN

        self.resources = ExitStack()
        try:
            self.pool = ThreadPoolExecutor(max_workers=1)
            self.resources.callback(self.pool.shutdown, wait=False, cancel_futures=True)
            if self.ros_only:
                launches = dict.fromkeys((CHEST, WRIST), "ROS")
            else:
                context = Context()
                rclpy.init(context=context, domain_id=CAMERA_DOMAIN)
                self.resources.callback(rclpy.try_shutdown, context=context)
                self.reader.start(context)
                self.resources.callback(self.reader.close)
                launches = {name: camera_owner(name, CAMERAS[name]) for name in (CHEST, WRIST)}
            if not all(launches.values()):
                raise RuntimeError("camera serial or launch not verified")
            deadline = time.monotonic() + 4.0
            while True:
                gids = {name: check_owner(self.reader.node, name, RGB, discovering=True)
                        for name in launches}
                if all(gids.values()):
                    self.sources = {name: (launches[name], gids[name]) for name in launches}
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("camera publisher discovery timed out")
                time.sleep(.02)
        except BaseException:
            self.resources.close()
            raise
        return self

    def __exit__(self, *args):
        self.resources.close()
        if self.evidence:
            # No PNG encoding or filesystem access on the motion/hold loop.
            try:
                self.save_evidence()
            except (OSError, cv2.error, ValueError) as exc:
                print(f"無法保存胸鏡暫停畫面 {exc}", flush=True)

    def record_change(self):
        if self.change is None or self.reason != self.image_reason:
            return None
        details, frames = self.change
        if self.evidence is None:
            self.evidence = []
        if len(self.evidence) >= 8:
            return dict(details, panel=None)
        self.evidence.append(frames)
        return dict(details, panel=len(self.evidence))

    def save_evidence(self):
        blank = np.zeros_like(self.reference)
        rows = []
        for before, trigger, after, mask, clean in self.evidence:
            rows.append(
                np.hstack(
                    [
                        blank if before is None else before,
                        trigger,
                        blank if after is None else after,
                    ]
                )
            )
            rows.append(
                np.hstack(
                    [
                        self.reference,
                        cv2.cvtColor(mask * 255, cv2.COLOR_GRAY2BGR),
                        cv2.cvtColor(clean * 255, cv2.COLOR_GRAY2BGR),
                    ]
                )
            )
        if not cv2.imwrite(str(self.folder.parent / "rgb-holds.png"), np.vstack(rows)):
            raise OSError("rgb-holds.png")

    def refresh(self):
        (self.frames, self.errors, self.arrivals, self.intervals, self.exposures) = (
            self.reader.snapshot()
        )

    def ready(self, player):
        deadline = time.monotonic() + 4.0
        while CHEST not in self.frames or (
            self.watch_wrist and not self.fresh_pair(synchronized=True)
        ):
            if time.monotonic() > deadline:
                raise RuntimeError(f"Initial RGB unavailable {self.timing()}")
            player.wait(0.04)
            self.refresh()
        self.enabled = True
        player.wait(0.4)

    def check_source(self):
        from capture import CAMERAS, RGB, check_owner
        from chest_depth import camera_owner

        if time.monotonic() >= self.next_inventory:
            start = time.monotonic()
            for camera, expected in self.sources.items():
                if (camera == CHEST and self.ros_only and self.hand_guard.feeding
                        and check_owner(self.reader.node, camera, RGB, discovering=True) is None):
                    continue
                if (
                    "ROS" if self.ros_only else camera_owner(camera, CAMERAS[camera]),
                    check_owner(self.reader.node, camera, RGB),
                ) != expected:
                    raise RuntimeError("camera source changed")
            self.source_ms = round((time.monotonic() - start) * 1000, 1)
            self.next_inventory = time.monotonic() + 1.0

    def timing(self):
        now = time.time_ns()
        return {
            "age_ms": {
                name: round((now - stamp) / 1e6, 1)
                for name, (stamp, _) in self.frames.items()
            },
            "callback_gap_ms": self.intervals.copy(),
            "last_callback_ms_ago": {
                name: round((now - stamp) / 1e6, 1)
                for name, stamp in self.arrivals.items()
            },
            "latest_skew_ms": round(
                abs(self.frames[CHEST][0] - self.frames[WRIST][0]) / 1e6, 2
            )
            if CHEST in self.frames and WRIST in self.frames
            else None,
            "source_check_ms": self.source_ms,
            "errors": self.errors.copy(),
        }

    def blocked(self, q):
        if not self.enabled:
            return False
        self.check_source()
        if self.ros_only:
            # This test already gates every command on the exact imaged pair
            # used by its local detector. Do not gate on a second RGB queue.
            self.hand_guard.check()
            return False
        self.refresh()
        # Assess the chest even during a delayed wrist callback. A real
        # change must never be classified as recoverable wrist jitter.
        if CHEST in self.errors or CHEST not in self.frames:
            self.reason = f"invalid RGB {CHEST}"
            return True
        if time.time_ns() - self.frames[CHEST][0] > MAX_AGE_NS:
            self.reason = f"stale RGB {CHEST}"
            return True
        stamp, frame = self.frames[CHEST]
        if self.hand_guard is not None:
            # Only the attached dual-camera guard can select this mode.
            # Preserve coverage and source health, skip generic pixel alarms.
            self.hand_guard.check()
            if self.last_stamp != stamp:
                mask = self.project.mask(q, self.carrying, self.released)
                ignore = mask | self.initial | self.last_mask
                self.last_mask, self.last_stamp = mask, stamp
                self.checked_count += 1
                self.image_reason = (
                    "insufficient visible area" if ignore.mean() > 0.72 else None
                )
        elif self.last_stamp != stamp:
            mask = self.project.mask(q, self.carrying, self.released)
            ignore = mask | self.initial | self.last_mask
            image = small(frame)
            (count, box, clean), self.alignment = chest_change(
                self.reference, image, ignore
            )
            # An object disappearing behind a projected arm is not a clear view.
            self.observed_mask = ignore
            self.observed_changes = clean
            if self.alignment and self.alignment["corrected"]:
                self.corrected_count += 1
                if (
                    not self.last_alignment_report
                    or stamp - self.last_alignment_report >= 3_000_000_000
                ):
                    from native import report

                    report(
                        "chest_alignment",
                        stamp_ns=stamp,
                        count=self.corrected_count,
                        **self.alignment,
                    )
                    self.last_alignment_report = stamp
            if (
                self.evidence
                and self.evidence[-1][2] is None
                and stamp > self.last_stamp
            ):
                self.evidence[-1][2] = image
            self.change = None
            if count >= ALARM_AREA:
                details = {
                    "alignment": self.alignment,
                    "stamp_ns": stamp,
                    "previous_ns": self.last_stamp or None,
                    "frame_size": FRAME_SIZE,
                    "bbox_xywh": box,
                    "area_px": count,
                    "masked": round(float(ignore.mean()), 4),
                    "joints": list(q),
                }
                self.change = details, [self.last_image, image, None, ignore, clean]
            self.last_image = image
            self.checked_count += 1
            self.last_mask = mask
            self.last_stamp = stamp
            self.image_reason = (
                f"RGB change {count} px"
                if count >= ALARM_AREA
                else "insufficient visible area"
                if ignore.mean() > 0.72
                else None
            )
        # Registration takes time. Do not authorize a now-stale frame.
        if time.time_ns() - stamp > MAX_AGE_NS:
            self.reason = f"stale RGB {CHEST}"
            return True
        self.reason = self.image_reason
        if self.reason is None and (self.require_wrist or self.watch_wrist):
            if WRIST in self.errors or WRIST not in self.frames:
                self.reason = f"invalid RGB {WRIST}"
            else:
                stamp, image = self.frames[WRIST]
                if time.time_ns() - stamp > MAX_AGE_NS:
                    self.reason = f"stale RGB {WRIST}"
                elif self.require_wrist and image[::8, ::8].std() < 8:
                    self.reason = "wrist covered"
        return self.reason is not None

    def temporal_health(self):
        """Check sensor health without treating pixel changes as obstructions."""
        self.check_source()
        self.refresh()
        chest = self.frames.get(CHEST)
        if (
            CHEST in self.errors
            or chest is None
            or not -25_000_000 <= time.time_ns() - chest[0] <= MAX_AGE_NS
        ):
            return False
        return self.fresh_pair() is not None if self.require_wrist else True

    def fresh_pair(self, *, synchronized=False):
        if self.ros_only:
            self.hand_guard.check()
            return None if self.hand_guard.stale else tuple(self.hand_guard.last)
        now = time.time_ns()
        if self.errors or any(name not in self.frames for name in (CHEST, WRIST)):
            return None
        stamps = tuple(self.frames[name][0] for name in (CHEST, WRIST))
        if not all(-25_000_000 <= now - t <= MAX_AGE_NS for t in stamps):
            return None
        if self.require_wrist and self.frames[WRIST][1][::8, ::8].std() < 8:
            return None
        # Keep all alarms and coverage tests on the newest images. Only the
        # timing gate can use a previous, still-fresh pair from this snapshot.
        if synchronized:
            return matched_exposures(self.exposures, now)
        return stamps

    def prepare_sweep(self, points):
        from active.sweep import RouteSweep

        return self.pool.submit(
            RouteSweep, self.project, self.chest, points, self.carrying
        )

    def carry_coverage(self, left, plan, player):
        """Estimate the same mask union as blocked() before committing to pickup."""
        path = [
            *plan["carry"],
            *plan["approach"][1:],
            *plan["final_descent"]["waypoints"][1:],
        ]
        previous = self.initial
        worst = 0.0
        checked = 0
        for start, end in pairwise(path):
            steps = max(
                1, int(np.ceil(np.max(np.abs(np.subtract(start, end))) / 0.075))
            )
            for right in np.linspace(start, end, steps + 1):
                mask = self.project.mask([*left, *right, 0.006], carrying=True)
                worst = max(worst, float((mask | previous | self.initial).mean()))
                previous = mask
                checked += 1
                if checked % 6 == 0:
                    player.wait(0.002)
        return worst

    def measure_print(self, image, base_from_bag):
        from active.pouch import HeldPrint

        if self.print_tracker is None:
            self.print_tracker = HeldPrint(
                self.folder / "reference.jpg", self.initial_image, self.chest, coarse=self.ros_only
            )
        if self.ros_only:
            tip = base_from_bag @ np.linalg.inv(self.project.nominal)
            return self.print_tracker.grip_height(image, tip, self.project.nominal)
        return self.print_tracker.measure(image, base_from_bag, depth=self.ros_only)

    def held_pouch(self, player, *, timeout=6.0):
        """Collect a stationary, post-stop burst without starving the interlocks."""
        from active.pouch import PrintOccluded, PrintWindow
        from native import report

        epoch = player.scene_resumes
        after = time.time_ns()
        deadline = time.monotonic() + timeout
        window, attempts = PrintWindow(), 0
        while time.monotonic() < deadline and attempts < 7:
            player.wait(0.025)
            q, velocity = player.monitor()
            if player.scene_resumes != epoch:
                return None
            if self.ros_only:
                self.refresh()
            if CHEST not in self.frames:
                continue
            stamp, image = self.frames[CHEST]
            age = time.time_ns() - stamp
            if (
                stamp <= after
                or not -25_000_000 <= age <= MAX_AGE_NS
                or abs(player.last_stamp - stamp) > 150_000_000
                or not player.arm_stationary(velocity, .045)
            ):
                continue
            after = stamp
            attempts += 1
            frames = self.node.model.frames(
                dict(zip((*JOINTS, LEFT_FINGER), [*q, self.project.lf]))
            )
            tip = np.linalg.solve(
                frames["openarm_body_link0"], frames[SHELF["tip_link"]]
            )
            future = self.pool.submit(
                self.measure_print, image, tip @ self.project.nominal
            )
            while not future.done():
                player.wait(0.02)
                if player.scene_resumes != epoch or time.monotonic() >= deadline:
                    future.cancel()
                    return None
            actual, speed = player.monitor()
            if player.scene_resumes != epoch:
                return None
            if (
                not player.arm_stationary(speed, .045)
                or np.max(abs(np.subtract(q[:-1], actual[:-1]))) > 0.005
            ):
                window = PrintWindow()
                continue
            try:
                match = future.result()
            except PrintOccluded as exc:
                window.observe(stamp, q, None)
                report("held_print_occluded", stamp_ns=stamp, reason=str(exc))
                continue
            except (ValueError, cv2.error) as exc:
                report("held_print_rejected", stamp_ns=stamp, reason=str(exc))
                window = PrintWindow()
                continue
            sample = dict(stamp_ns=stamp, **match)
            report(
                "held_print_sample", epoch=epoch, age_ms=round(age / 1e6, 1), **sample
            )
            try:
                result = window.observe(stamp, q, match)
                if result is not None:
                    return result
            except ValueError as exc:
                report("held_print_rejected", stamp_ns=stamp, reason=str(exc))
        return None

    def quality(self, player):
        from native import report

        after = time.time_ns()
        epoch = player.scene_resumes
        readings = []
        deadline = time.monotonic() + 4.0
        while len(readings) < 3 and time.monotonic() < deadline:
            player.wait(0.025)
            if player.scene_resumes != epoch:
                epoch = player.scene_resumes
                readings.clear()
                after = time.time_ns()
                deadline = time.monotonic() + 4.0
                continue
            if WRIST not in self.frames or WRIST in self.errors:
                continue
            stamp, image = self.frames[WRIST]
            age = time.time_ns() - stamp
            if stamp <= after or not -25_000_000 <= age <= MAX_AGE_NS:
                continue
            future = self.pool.submit(match_frame, image, self.folder / "reference.jpg")
            while not future.done():
                if player.scene_resumes != epoch:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("wrist scoring timeout")
                player.wait(0.02)
            if player.scene_resumes != epoch:
                future.cancel()
                readings.clear()
                epoch = player.scene_resumes
                after = time.time_ns()
                deadline = time.monotonic() + 4.0
                continue
            readings.append(
                {
                    "stamp_ns": stamp,
                    "age_at_start_ms": round(age / 1e6, 1),
                    **future.result(),
                }
            )
            after = stamp
        report("wrist_samples", frames=readings, epoch=epoch)
        if len(readings) != 3:
            raise RuntimeError("no fresh raised wrist observations")
        return float(np.median([x["score"] for x in readings]))
