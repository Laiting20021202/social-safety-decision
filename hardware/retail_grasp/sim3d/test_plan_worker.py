"""Private worker scene/attachment/ACM lifetime checks using ROS message doubles."""

import copy
import sys
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from route import LEFT_FINGER
from sim3d import plan_worker
from sim3d.plan_context import observation
from sim3d.plan_worker import Planning, SimPlanning
from sim3d.test_known_objects import recorded_object
from sim3d.test_plan_context import command, linear_fk, manifest


class Apply:
    class Request:
        def __init__(self):
            self.scene = SimpleNamespace(
                is_diff=False,
                robot_state=SimpleNamespace(is_diff=False),
                world=SimpleNamespace(collision_objects=[]),
                allowed_collision_matrix=None,
            )


class Get:
    class Request:
        def __init__(self):
            self.components = SimpleNamespace(components=0)


class Collision:
    REMOVE = 1

    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def fake_box(name, center, size, frame=None, rotation=None):
    return SimpleNamespace(
        id=name,
        center=np.array(center),
        size=np.array(size),
        rotation=rotation,
        operation=0,
    )


@contextmanager
def messages():
    msg = SimpleNamespace(
        CollisionObject=Collision,
        AllowedCollisionEntry=lambda **kwargs: SimpleNamespace(**kwargs),
        PlanningSceneComponents=SimpleNamespace(
            ALLOWED_COLLISION_MATRIX=1, WORLD_OBJECT_NAMES=2
        ),
    )
    srv = SimpleNamespace(ApplyPlanningScene=Apply, GetPlanningScene=Get)
    with (
        patch.dict(sys.modules, {"moveit_msgs.msg": msg, "moveit_msgs.srv": srv}),
        patch.object(plan_worker, "box", fake_box),
    ):
        yield


def task():
    result = object.__new__(SimPlanning)
    result.sim_fixtures = manifest()
    result.sim_context = None
    result.sim_tick = result.sim_observation_sha = None
    result.sim_objects = {}
    result.q = {LEFT_FINGER: 0.017}
    result.req = {"obstacles": [], "scene": {}}
    result.calls = []
    result.world_ids = ["reference_pouch"]
    result.acm = SimpleNamespace(
        entry_names=["foreign", "carried_pouch"],
        entry_values=[
            SimpleNamespace(enabled=[False, False]),
            SimpleNamespace(enabled=[False, False]),
        ],
    )

    def call(kind, request):
        if kind is Get:
            return SimpleNamespace(
                scene=SimpleNamespace(
                    allowed_collision_matrix=copy.deepcopy(result.acm),
                    world=SimpleNamespace(
                        collision_objects=[
                            SimpleNamespace(id=name) for name in result.world_ids
                        ]
                    ),
                )
            )
        result.calls.append(copy.deepcopy(request.scene))
        if request.scene.allowed_collision_matrix is not None:
            result.acm = copy.deepcopy(request.scene.allowed_collision_matrix)
        return SimpleNamespace(success=True)

    result.call = call
    result.pedestal_matrix = lambda fixtures: copy.deepcopy(result.acm)
    result.fk = lambda side, q, tip: linear_fk(q)
    return result


class WorkerTests(unittest.TestCase):
    def test_already_absent_reference_is_queried_without_rejected_duplicate_remove(
        self,
    ):
        model = task()
        model.world_ids = ["temporal_workspace", "pouch_1", "foreign"]
        with messages():
            model.update({})
        objects = model.calls[0].world.collision_objects
        self.assertEqual(len(objects), 6)
        self.assertTrue(all(obj.operation == 0 for obj in objects))
        self.assertNotIn("reference_pouch", [obj.id for obj in objects])

    def test_exact_fixtures_remove_only_historical_reference_and_leave_world_groups(
        self,
    ):
        model = task()
        with messages():
            model.update({}, lift_buffer=0.020)
        objects = model.calls[0].world.collision_objects
        self.assertEqual([o.id for o in objects][-1], "reference_pouch")
        self.assertEqual(objects[-1].operation, Collision.REMOVE)
        self.assertNotIn("temporal_workspace", [o.id for o in objects])
        self.assertNotIn("foreign", [o.id for o in objects])
        self.assertEqual(
            model.calls[0].allowed_collision_matrix.entry_names,
            ["foreign", "carried_pouch"],
        )
        board = next(o for o in objects if o.id == "backboard")
        np.testing.assert_allclose(board.size, [0.018, 0.33, 0.26])
        model.sim_fixtures = None
        with patch.object(Planning, "update", return_value="legacy") as original:
            self.assertEqual(model.update({"old": True}, 0.02), "legacy")
            original.assert_called_once_with({"old": True}, 0.02)

    def test_state_always_uses_request_actual_held_and_restores_legacy_outside(self):
        model = task()
        context = observation(command())
        taught = np.eye(4) * 2
        with patch.object(
            Planning, "state", side_effect=lambda side, q, bag, finger: bag
        ):
            self.assertIs(model.state("left", np.zeros(7), taught), taught)
            model.sim_context = context
            np.testing.assert_array_equal(
                model.state("left", np.zeros(7), taught), context["held"]
            )
            np.testing.assert_array_equal(
                model.state("right", np.zeros(7), None), context["held"]
            )
            model.sim_context = {
                **context,
                "attachment_source": "taught_assisted_pickup",
                "held": None,
            }
            self.assertIs(model.state("right", np.zeros(7), taught), taught)

    def test_known_objects_are_oriented_persistent_and_never_remove_foreign(self):
        model = task()
        context = observation(command(objects=[recorded_object()]))
        with messages():
            model.sync_objects(context)
            rows = model.calls[-1].world.collision_objects
            self.assertEqual([o.id for o in rows], ["pouch_1"])
            np.testing.assert_allclose(rows[0].size, [0.04, 0.15, 0.2])
            with self.assertRaisesRegex(ValueError, "disappeared"):
                model.sync_objects(observation(command()))

    def test_acm_allows_only_two_pairs_and_restores_even_when_collision_rejected(self):
        model = task()
        original = copy.deepcopy(model.acm)
        pairs = [("carried_pouch", "shelf"), ("carried_pouch", "backboard")]
        with (
            messages(),
            self.assertRaisesRegex(ValueError, "foreign"),
            model.support_contact(pairs),
        ):
            matrix = model.acm
            enabled = {
                (a, b)
                for i, a in enumerate(matrix.entry_names)
                for j, b in enumerate(matrix.entry_names)
                if matrix.entry_values[i].enabled[j]
            }
            self.assertEqual(enabled, set(pairs) | {(b, a) for a, b in pairs})
            self.assertNotIn(("foreign", "carried_pouch"), enabled)
            raise ValueError("foreign collision")
        self.assertEqual(model.acm, original)

    def test_dispatch_checks_fk_before_allowance_and_always_clears_context(self):
        model = task()
        cmd = command(repair=True)
        cmd["points"][-1][7] = 0.001

        def checked_route(current, packet):
            self.assertIsNotNone(current.sim_context)
            self.assertEqual(current.q[LEFT_FINGER], 0)
            self.assertEqual(len(packet["points"]), 5)
            return {"checked": len(packet["points"])}

        with messages(), patch.object(plan_worker, "route", side_effect=checked_route):
            result = model.dispatch(cmd)
        self.assertEqual(result["checked"], 5)
        self.assertIsNone(model.sim_context)
        self.assertEqual(model.q[LEFT_FINGER], 0.017)
        self.assertEqual(model.acm.entry_names, ["foreign", "carried_pouch"])
        bad = copy.deepcopy(cmd)
        bad["sim_observation"]["tick"] = 11
        bad["points"][-1][7] = 0.003
        with (
            messages(),
            patch.object(plan_worker, "route") as route,
            self.assertRaises(ValueError),
        ):
            model.dispatch(bad)
        route.assert_not_called()
        self.assertIsNone(model.sim_context)

    def test_context_collision_failure_restores_acm_and_does_not_hide_error(self):
        model = task()
        cmd = command(repair=True)
        with (
            messages(),
            patch.object(
                plan_worker, "route", side_effect=ValueError("carried_pouch/foreign")
            ),
            self.assertRaisesRegex(ValueError, "foreign"),
        ):
            model.dispatch(cmd)
        self.assertIsNone(model.sim_context)
        self.assertEqual(model.acm.entry_names, ["foreign", "carried_pouch"])

    def test_context_tick_conflict_and_missing_manifest_fail_before_planning(self):
        model = task()
        cmd = command()
        with messages(), patch.object(plan_worker, "route", return_value={}) as route:
            model.dispatch(cmd)
            older = copy.deepcopy(cmd)
            older["sim_observation"]["tick"] = 9
            conflict = copy.deepcopy(cmd)
            conflict["sim_observation"]["phase"] = "different"
            for bad in (older, conflict):
                with self.assertRaises(ValueError):
                    model.dispatch(bad)
            self.assertEqual(route.call_count, 1)
            model.sim_fixtures = None
            with self.assertRaises(ValueError):
                model.dispatch(cmd)

    def test_real_view_pose_recursion_keeps_actual_attachment(self):
        model = task()
        cmd = command()
        cmd.update(op="view_pose", hand_pose=np.eye(4).tolist())
        expected = np.asarray(cmd["sim_observation"]["held_transform"])
        model.record = lambda: {
            "precision": {"pickup": np.eye(4)},
            "feed_rotation": np.eye(3),
            "feed_center_m": [0, 0, 0],
        }
        model.ik = lambda seed, target, side, link: np.asarray(seed) + 0.001
        model.update = lambda *args, **kwargs: None
        seen = []
        from route import JOINTS

        model.q.update(zip(JOINTS, np.zeros(15)))

        def state(side, q, bag, finger):
            seen.append(np.asarray(bag))
            return True

        model.valid = lambda side, q, bag: model.state(side, q, bag)
        with messages(), patch.object(Planning, "state", side_effect=state):
            result = model.dispatch(cmd)
        self.assertEqual(result["strategy"], "DIRECT")
        self.assertGreater(len(seen), 1)
        for held in seen:
            np.testing.assert_allclose(held, expected)
        self.assertIsNone(model.sim_context)


if __name__ == "__main__":
    unittest.main()
