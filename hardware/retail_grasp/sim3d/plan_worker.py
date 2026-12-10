"""Simulation-only MoveIt worker with observed payloads and scoped support contact."""

import copy
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "single"), str(HERE)]
from active.worker import route
from planner import TIP, Planning, box
from route import LEFT_FINGER
from sim3d.plan_context import fixture_manifest, observation, repair_path


class SimPlanning(Planning):
    def __init__(self, node, request, *, xml=None, fixtures=None):
        self.sim_fixtures = fixture_manifest(fixtures) if fixtures is not None else None
        self.sim_context = None
        self.sim_tick = None
        self.sim_observation_sha = None
        self.sim_objects = {}
        super().__init__(node, request, xml=xml)

    def update(self, scene, lift_buffer=0.0):
        if self.sim_fixtures is None:
            return super().update(scene, lift_buffer)
        from moveit_msgs.msg import CollisionObject, PlanningSceneComponents
        from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene

        # Exact pinned fixture geometry: no legacy reference pouch or inflated
        # hardware shelf. The robot, observed obstacles and ACM remain active.
        objects = [
            box(item["id"], item["center"], item["size"])
            for item in self.sim_fixtures["boxes"]
        ]
        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.WORLD_OBJECT_NAMES
        existing = self.call(GetPlanningScene, query).scene.world.collision_objects
        # MoveIt returns success=False when removing an already absent object.
        # Query first so repeated updates are idempotent and absence is checked.
        if "reference_pouch" in {obj.id for obj in existing}:
            objects.append(
                CollisionObject(id="reference_pouch", operation=CollisionObject.REMOVE)
            )
        for i, (lo, hi) in enumerate(self.req.get("obstacles", [])):
            lo, hi = np.asarray(lo, float), np.asarray(hi, float)
            if (
                lo.shape != (3,)
                or hi.shape != (3,)
                or not np.isfinite([lo, hi]).all()
                or (hi <= lo).any()
            ):
                raise ValueError("Invalid observed obstacle")
            objects.append(box(f"observed_{i}", (lo + hi) / 2, hi - lo + 0.020))
        request = ApplyPlanningScene.Request()
        request.scene.is_diff = request.scene.robot_state.is_diff = True
        request.scene.world.collision_objects = objects
        request.scene.allowed_collision_matrix = self.pedestal_matrix(
            ("support", "feed_table")
        )
        if not self.call(ApplyPlanningScene, request).success:
            raise RuntimeError("MoveIt rejected pinned simulation fixtures")

    def state(self, side, q, bag=None, finger=None):
        if (
            self.sim_context is not None
            and self.sim_context["attachment_source"] != "taught_assisted_pickup"
        ):
            # All route recursion, including view_pose -> connect, shares this
            # observed transform. Never silently substitute the taught grasp.
            bag = self.sim_context["held"]
        return super().state(side, q, bag, finger)

    def sync_objects(self, context):
        from moveit_msgs.srv import ApplyPlanningScene

        current = {obj["id"]: obj for obj in context["world_objects"]}
        if not set(self.sim_objects).issubset(current):
            raise ValueError("Known released pouch disappeared from planning context")
        for name, old in self.sim_objects.items():
            new = current[name]
            if new["source_tick"] < old["source_tick"] or new.get(
                "pose_tick", new["source_tick"]
            ) < old.get("pose_tick", old["source_tick"]):
                raise ValueError("Known released pouch source moved backwards")
        objects = []
        for item in current.values():
            pose = np.asarray(item["pose"])
            objects.append(
                box(
                    item["id"],
                    pose[:3, 3],
                    2 * np.asarray(item["half"]),
                    rotation=pose[:3, :3],
                )
            )
        if objects:
            request = ApplyPlanningScene.Request()
            request.scene.is_diff = request.scene.robot_state.is_diff = True
            request.scene.world.collision_objects = objects
            if not self.call(ApplyPlanningScene, request).success:
                raise RuntimeError("MoveIt rejected known RGB pouch objects")
        self.sim_objects = copy.deepcopy(current)

    @contextmanager
    def support_contact(self, pairs):
        from moveit_msgs.msg import AllowedCollisionEntry, PlanningSceneComponents
        from moveit_msgs.srv import ApplyPlanningScene, GetPlanningScene

        query = GetPlanningScene.Request()
        query.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        original = copy.deepcopy(
            self.call(GetPlanningScene, query).scene.allowed_collision_matrix
        )
        scoped = copy.deepcopy(original)
        for a, b in pairs:
            for name in (a, b):
                if name not in scoped.entry_names:
                    scoped.entry_names.append(name)
                    for row in scoped.entry_values:
                        row.enabled.append(False)
                    scoped.entry_values.append(
                        AllowedCollisionEntry(enabled=[False] * len(scoped.entry_names))
                    )
            i, j = scoped.entry_names.index(a), scoped.entry_names.index(b)
            scoped.entry_values[i].enabled[j] = scoped.entry_values[j].enabled[i] = True

        def apply(matrix):
            request = ApplyPlanningScene.Request()
            request.scene.is_diff = request.scene.robot_state.is_diff = True
            request.scene.allowed_collision_matrix = matrix
            if not self.call(ApplyPlanningScene, request).success:
                raise RuntimeError("MoveIt rejected scoped support-contact ACM")

        try:
            apply(scoped)
            yield
        finally:
            apply(original)

    def dispatch(self, command):
        context = observation(command)
        if context is None:
            return route(self, command)
        if self.sim_fixtures is None:
            raise ValueError(
                "Observed simulation planning requires pinned fixture manifest"
            )
        if self.sim_tick is not None and (
            context["tick"] < self.sim_tick
            or (
                context["tick"] == self.sim_tick
                and context["sha256"] != self.sim_observation_sha
            )
        ):
            raise ValueError("Stale or conflicting simulation observation")
        self.sync_objects(context)
        self.sim_tick, self.sim_observation_sha = context["tick"], context["sha256"]
        self.sim_context = context
        old_left_finger = self.q[LEFT_FINGER]
        self.q[LEFT_FINGER] = float(context["source_q16"][15])
        try:
            correction = repair_path(
                command, context, lambda q: self.fk("right", q, TIP)
            )
            if correction is None:
                result = route(self, command)
            else:
                checked_command = {**command, "points": correction["points"].tolist()}
                with self.support_contact(correction["allowed_pairs"]):
                    result = route(self, checked_command)
                result["support_contact"] = {
                    k: v for k, v in correction.items() if k != "points"
                }
            result["sim_observation"] = {
                "tick": context["tick"],
                "sha256": context["sha256"],
                "actual_held": context["held"] is not None,
                "attachment_source": context["attachment_source"],
                "known_objects": list(self.sim_objects),
            }
            return result
        finally:
            self.sim_context = None
            self.q[LEFT_FINGER] = old_left_finger


def main():
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (
        "191",
        "1",
    ):
        raise RuntimeError("Simulation planning requires its isolated loopback graph")
    import rclpy

    folder = Path(os.environ["OPENARM_MOVEIT_MODEL_DIR"])
    fixture_path = folder / "sim-fixture.json"
    fixtures = json.loads(fixture_path.read_text()) if fixture_path.exists() else None
    request = json.loads((folder / "request.json").read_text())
    rclpy.init()
    node = rclpy.create_node("simulation_pouch_planning")
    try:
        task = SimPlanning(
            node, request, xml=(folder / "native.urdf").read_text(), fixtures=fixtures
        )
        print("ANSWER " + json.dumps({"ready": True}), flush=True)
        for line in sys.stdin:
            command = json.loads(line)
            try:
                before = task.count
                result = task.dispatch(command)
                result["state_checks"] = task.count - before
            except ValueError as exc:
                result = {"error": str(exc)}
            result["request_id"] = command["request_id"]
            print("ANSWER " + json.dumps(result, allow_nan=False), flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
