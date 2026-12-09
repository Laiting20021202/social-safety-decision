"""Capture-bound route and collision volumes on the read-only RViz graph."""

import json
import time
from itertools import product

import numpy as np

from active.obstacle import volumes

CORNERS = np.array(list(product((-1, 1), repeat=3)))
EDGES = [end for i in range(8) for j in (1, 2, 4) if not i & j for end in (i, i | j)]


def wireframe(boxes):
    segments = []
    for center, size, rotation in boxes:
        corners = (CORNERS * size / 2) @ rotation.T + center
        segments.extend(corners[EDGES])
    return segments


def hand_boxes(chest, bounds):
    pose = np.asarray(chest["base_from_chest"])
    rotation = pose[:3, :3]
    if not isinstance(bounds, list) or len(bounds) > 160:
        raise ValueError("invalid route volume")
    for box in bounds:
        mm = np.asarray(box, float)
        if (
            mm.shape != (6,)
            or not np.isfinite(mm).all()
            or np.abs(mm).max() > 3000
            or (mm[3:] <= mm[:3]).any()
        ):
            raise ValueError("invalid hand bounds")
        lo, hi = mm[:3] * 0.001, mm[3:] * 0.001
        yield pose[:3, 3] + rotation @ ((hi + lo) / 2), hi - lo, rotation


def overlap(chest, bounds, surface):
    """Visible pointmap inside coarse hand boxes, including possible robot returns."""
    if not bounds:
        return surface[:0]
    pose = np.asarray(chest["base_from_chest"])
    optical = (surface - pose[:3, 3]) @ pose[:3, :3]
    inside = np.zeros(len(surface), dtype=bool)
    for center, size, rotation in hand_boxes(chest, bounds):
        local = (center - pose[:3, 3]) @ rotation
        inside |= np.all(np.abs(optical - local) <= size / 2, axis=1)
    return surface[inside]


class Scene:
    """Follow complete JSON lines; clear superseded paths even during a replan."""

    def __init__(self, capture):
        self.capture = capture
        self.held = self.last_pouch = None
        self.held_since = 0
        self.interrupted = False
        self.picked_up = False
        self.hand_stop = None
        self.offset = 0
        self.overlap_key = self.overlap_marker = None
        self.reset("waiting")

    def reset(self, label):
        self.label = label
        self.trace = []
        self.envelope = []
        self.region = self.keepout = None
        self.expires = self.region_until = 0.0

    def attach(self, path):
        """On viewer restart never treat an old file's last plan as a new command."""
        self.read(path)
        if self.trace or self.keepout or self.region:
            self.reset("waiting for next checked path")

    def update(self, item):
        event = item.get("event")
        if event == "grasp_test_hand_stop" and type(item.get("stopped")) is bool:
            self.hand_stop = item["stopped"]
        if event == "held_pouch_pose" and item.get("capture_sha256") == self.capture:
            self.held = None
            pose = np.asarray(item.get("tip_from_pouch"), float)
            if (pose.shape == (4, 4) and np.isfinite(pose).all()
                    and np.allclose(pose[3], [0, 0, 0, 1])
                    and np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-5)):
                self.held = pose
                self.held_since = int(item.get("time", 0) * 1e9)
                self.last_pouch = None
                self.interrupted = False
        if event == "reached" and item.get("name") == "lift" and self.held is not None:
            self.picked_up = True
        if event in ("package_contact_hold", "gripper_open_verified", "cycle_complete", "finished"):
            self.held = None
        if event == "interrupted":
            self.interrupted = True
        if event in ("hand_route_hold", "hand_image_gap_hold", "hand_route_recheck",
                     "tracking_catch_up", "hand_stop_latched"):
            self.reset({"hand_route_hold": "PAUSED / hand check",
                        "hand_image_gap_hold": "PAUSED / RGB delay",
                        "hand_route_recheck": "CLEAR / revalidating",
                        "tracking_catch_up": "TRACKING CORRECTION",
                        "hand_stop_latched": "STOPPED / latched"}[event])
        if event == "grasp_test_complete":
            self.reset("GRASP COMPLETE / holding")
        if event in (
            "cycle_complete",
            "interrupted",
            "view_unavailable",
            "finished",
            "active_clear_stationary",
        ):
            self.reset(event)
        elif event in (
            "stage",
            "active_obstruction_hold",
            "active_plan_discarded",
            "active_detour_blocked",
            "reached",
        ):
            old = self.keepout
            self.reset(item.get("name", event))
            self.keepout = old
            if event == "active_obstruction_hold":
                self.region = (item.get("rgb_change") or {}).get("bbox_xywh")
                self.region_until = time.monotonic() + 0.65
        elif event == "active_obstacle_replan":
            self.reset("checking detour")
            self.keepout = item.get("bbox_xywh")
        elif event == "active_region" and item.get("capture_sha256") == self.capture:
            self.region = item.get("bbox_xywh")
            self.region_until = time.monotonic() + 0.65
        elif event == "active_path":
            self.reset("waiting")
            if item.get("capture_sha256") != self.capture:
                return
            pts = np.asarray(item["trace"], float)
            duration = float(item.get("duration_s", 60))
            if (
                pts.ndim == 2
                and pts.shape[1] == 3
                and 2 <= len(pts) <= 60
                and np.isfinite(pts).all()
                and np.abs(pts).max() < 2
                and 0 < duration < 600
            ):
                self.trace = pts.tolist()
                self.envelope = item.get("hand_boxes_mm", [])
                self.keepout = item.get("keepout")
                self.label = ("CORRECTING " if item.get("correcting") else "checked ") + str(item["phase"])
                self.expires = time.monotonic() + duration + 2.0

    def pouch_pose(self, tip, stamp):
        if self.held is None:
            return None
        if not self.interrupted and stamp and stamp >= self.held_since:
            self.last_pouch = tip @ self.held
        return self.last_pouch

    def read(self, path):
        try:
            if path.stat().st_size < self.offset:
                self.reset("waiting")
                self.held = None
                self.picked_up = self.interrupted = False
                self.offset = 0
            with path.open("rb") as stream:
                stream.seek(self.offset)
                for line in stream:
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    if not line.startswith(b"{"):
                        continue
                    try:
                        row = json.loads(line)
                        if isinstance(row, dict):
                            self.update(row)
                    except (
                        ValueError,
                        TypeError,
                        KeyError,
                        AttributeError,
                        OverflowError,
                    ):
                        self.reset("invalid event")
        except OSError:
            self.reset("waiting")
            self.offset = 0
        now = time.monotonic()
        if now > self.region_until:
            self.region = None
        if self.trace and now > self.expires:
            self.trace, self.envelope, self.label = [], [], "waiting for next path"
        return self.label, self.trace

    def draw(self, markers, chest, state=None, visible=True, *, sweep=None):
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import Marker

        def lines(key, boxes, color, width, destination=markers):
            mark = Marker(type=Marker.LINE_LIST, id=key)
            mark.header.frame_id = "openarm_body_link0"
            mark.pose.orientation.w = 1.0
            mark.scale.x = width
            mark.color.r, mark.color.g, mark.color.b, mark.color.a = color
            try:
                mark.points = [
                    Point(x=float(x), y=float(y), z=float(z))
                    for x, y, z in wireframe(boxes)
                ]
            except (ValueError, TypeError, KeyError):
                mark.points = []
            if not mark.points:
                mark.action = Marker.DELETE
            destination.markers.append(mark)

        bounds = self.envelope if visible else []
        from active.metric import bounds as metric_bounds

        scene = (state[2].get("metric") or {}) if state else {}
        local = metric_bounds(scene.get("boxes_mm", []))
        lines(
            6,
            (((a + b) / 2, b - a, np.eye(3)) for a, b in local),
            (1.0, 0.64, 0.1, 0.92),
            0.0028,
        )
        for index, (lo, hi) in enumerate(local[:16], start=10):
            size = " x ".join(str(round(1000 * v)) for v in hi - lo)
            x, y, z = (lo + hi) / 2
            mark = Marker(type=Marker.TEXT_VIEW_FACING, id=index, text=size + " mm")
            mark.header.frame_id = "openarm_body_link0"
            mark.pose.orientation.w = 1.0
            mark.pose.position = Point(x=float(x), y=float(y), z=float(z + 0.03))
            mark.scale.z = 0.011
            mark.color.r, mark.color.g, mark.color.b, mark.color.a = (
                1.0,
                0.72,
                0.22,
                1.0,
            )
            markers.markers.append(mark)
        swept = markers if sweep is None else sweep
        lines(2, hand_boxes(chest, bounds), (0.17, 0.82, 1.0, 0.38), 0.0018, swept)
        for key, box, color in (
            (3, self.region, (1.0, 0.66, 0.06, 0.63)),
            (4, self.keepout, (1.0, 0.16, 0.15, 0.75)),
        ):
            lines(key, volumes(chest, box) if box else [], color, 0.0025)
        key = (state[1] if state else None, bounds)
        if self.overlap_key != key:
            mark = Marker(type=Marker.POINTS, id=5)
            mark.header.frame_id = "openarm_body_link0"
            mark.pose.orientation.w = 1.0
            mark.scale.x = mark.scale.y = 0.009
            mark.color.r, mark.color.g, mark.color.b, mark.color.a = 1.0, 0.2, 0.94, 1.0
            if state and bounds:
                try:
                    points = overlap(chest, bounds, state[2]["surface"][0])
                    mark.points = [
                        Point(x=float(x), y=float(y), z=float(z))
                        for x, y, z in points[:: max(1, (len(points) + 799) // 800)]
                    ]
                except (ValueError, TypeError, KeyError):
                    mark.points = []
            if not mark.points:
                mark.action = Marker.DELETE
            self.overlap_key, self.overlap_marker = key, mark
        swept.markers.append(self.overlap_marker)
