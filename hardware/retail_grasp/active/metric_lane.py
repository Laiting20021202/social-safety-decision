"""Synchronize the native controller with a workstation Temporal stream."""

import json
import time

from active.temporal_control import MAX_MAP_AGE_NS, scene_command

PREFIX = b"TEMPORAL "
MAX_LINE = 8192


def packet(raw):
    """A map travels on the operator pipe without renewing its heartbeat."""
    if not raw.startswith(PREFIX) or len(raw) > MAX_LINE:
        return None
    try:
        item = json.loads(raw[len(PREFIX) :])
        if (
            type(item["context"]) is int
            and 0 < item["context"] < 10000
            and type(item["stamp_ns"]) is int
            and -25_000_000 <= time.time_ns() - item["stamp_ns"] <= MAX_MAP_AGE_NS
        ):
            return item
    except (ValueError, KeyError, TypeError):
        pass
    return None


class MetricLane:
    def __init__(self, capture, report):
        self.capture = capture
        self.report = report
        self.context = 0
        self.payload = ()
        self.scene = None
        self.sweep_stamp = None
        self.last_hit = None

    def sync_context(self, loaded, bag, placed=None):
        matrix = bag.tolist() if loaded and bag is not None else None
        support = placed.tolist() if not loaded and placed is not None else None
        state = loaded, matrix, support
        if state != self.payload:
            self.payload = state
            self.context += 1
            self.scene = None
            self.sweep_stamp = None
            self.report(
                "temporal_context",
                capture_sha256=self.capture,
                context=self.context,
                bag=matrix,
                placed=support,
            )

    def current(self, lease):
        item = getattr(lease, "temporal", None)
        if item is None or item.get("context") != self.context:
            return None
        try:
            return scene_command(item, self.capture, time.time_ns())
        except (ValueError, KeyError, TypeError):
            return None

    def accept(self, scene):
        self.scene = scene
        self.sweep_stamp = None

    def assess(self, scene, sweep, actual):
        if scene is None:
            return "waiting for synchronized 3D observations"
        if self.scene is None:
            return "waiting for a 3D planning scene"
        boxes = scene["boxes_mm"]
        if boxes == self.scene["boxes_mm"] or not boxes:
            return None
        if sweep is None:
            return "planning scene changed"
        key = id(sweep), scene["stamp_ns"]
        if key != self.sweep_stamp:
            self.last_hit = sweep.metric_hit(boxes, actual)
            self.sweep_stamp = key
        if self.last_hit:
            return "3D obstacle intersects " + self.last_hit["component"]
        return None

    def wait(
        self,
        active,
        player,
        actual,
        velocity,
        reason,
        *,
        changed=False,
        force_new=False,
    ):
        """Stop extending the native brake window until the feedback settles."""
        self.report("active_obstruction_hold", phase=active.phase, reason=reason)
        active.sweep = None
        old = self.scene
        deadline = time.monotonic() + 60.0
        settled = None
        stamps = set()
        while time.monotonic() < deadline:
            active.node.pump(0.02)
            actual, velocity = player.feedback(observe=False)
            if player.grip is not None:
                player.grip.check(active.node.finger_sample)
            scene = self.current(player.lease)
            healthy = active.node.mock or active.vision.temporal_health()
            if max(map(abs, velocity[:-1])) > 0.045 or not healthy:
                settled = None
                stamps.clear()
                continue
            if scene is None:
                # An expired map still withholds commands. Fresh joint/camera
                # feedback can independently prove that the arm stayed still.
                continue
            if stamps and not 0 <= scene['stamp_ns'] - max(stamps) <= MAX_MAP_AGE_NS:
                settled = None
                stamps.clear()
            if changed and old is not None and old["boxes_mm"] == scene["boxes_mm"]:
                continue
            if force_new and old is not None and scene["stamp_ns"] <= old["stamp_ns"]:
                continue
            now = time.monotonic()
            settled = now if settled is None else settled
            stamps.add(scene["stamp_ns"])
            if len(stamps) < 2 or now - settled < 0.30:
                continue
            self.accept(scene)
            player.scene_resumes += 1
            player.command = (*actual[:-1], player.command[-1])
            player.brake_pose = tuple(actual[:-1])
            self.report(
                "active_temporal_resume",
                phase=active.phase,
                epoch=player.scene_resumes,
                boxes=len(scene["boxes_mm"]),
                stamp_ns=scene["stamp_ns"],
            )
            return actual, velocity
        raise RuntimeError("3D hold expired")
