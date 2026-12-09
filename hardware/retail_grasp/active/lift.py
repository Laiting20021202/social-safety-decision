"""Empty left observer movement on the native rolling trajectory player.

This is an additional command veto. It cannot establish free space outside
sensor coverage or cancel an already accepted controller window.
"""

import numpy as np


class LiftStop(RuntimeError):
    pass


class ObserverPathRejected(ValueError):
    """An observer profile failed collision validation before publication."""


class Lift:
    def __init__(self, command):
        hold = np.array(command, dtype=float)
        if hold.shape != (15,) or not np.isfinite(hold).all():
            raise LiftStop("Invalid observer start")
        self.fixed = hold[7:].copy()
        self.failed = None
        self.actual = None

    def stop(self, reason):
        if self.failed is None:
            self.failed = str(reason)
        raise LiftStop(self.failed)

    def check_window(self, points):
        if self.failed:
            raise LiftStop(self.failed)
        if not points:
            self.stop("Missing lift window")
        for _, q, v, a in points:
            states = np.asarray([q, v, a], dtype=float)
            if states.shape != (3, 15) or not np.isfinite(states).all():
                self.stop("Invalid lift command")
            if (
                np.max(abs(states[0, 7:] - self.fixed)) > 1e-8
                or np.max(abs(states[1:, 7:])) > 1e-8
            ):
                self.stop("Lift would move the right arm or gripper")
        if np.max(abs(np.asarray(points[-1][2:])[:, :7])) > 1e-8:
            self.stop("Lift window without stationary endpoint")

    def check_scene(self, task, player, actual):
        if self.failed:
            raise LiftStop(self.failed)
        if actual is None or task.vision is None or not task.vision.enabled:
            self.stop("No live observer feedback")
        self.actual = tuple(actual)
        camera = task.vision
        if task.metric is not None:
            task.metric.sync_context(False, camera.project.bag, camera.released)
            if not camera.temporal_health():
                self.stop("Expired lift camera feedback")
            scene = task.metric.current(player.lease)
            reason = task.metric.assess(scene, task.sweep, actual)
            if reason:
                self.stop(reason)
            # MetricLane can reuse an unchanged map. Recheck measured link
            # positions, which can drift even on the same camera exposure.
            if task.sweep is not None and scene["boxes_mm"]:
                hit = task.sweep.metric_hit(scene["boxes_mm"], actual)
                if hit:
                    self.stop("3D obstacle intersects " + hit["component"])
        elif camera.blocked(actual) and not task.outside_route(actual):
            self.stop(camera.reason or "Observer path obstructed")
        if task.obstacle is not None:
            self.stop("Unresolved obstacle during observation")
        stamps = camera.fresh_pair(synchronized=True)
        if not stamps and getattr(task, "grasp_test", False) is True and camera.hand_guard.gap_hold:
            # The publication boundary withholds this window. wait_clear handles the next pair.
            return
        if not stamps or abs(stamps[0] - stamps[1]) > 45_000_000:
            self.stop(f"Missing, stale or skewed lift RGB pair. {camera.timing()}")
