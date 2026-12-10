"""3-D evidence, FK self-filter and active planner contracts. No ROS graph."""

import base64
import unittest
import zlib
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np

from active.metric import (
    BASE,
    GRID,
    SHAPE,
    SelfFilter,
    World,
    bounds,
    foreground_depth,
    occluded,
)
from active.metric_lane import MetricLane, packet
from active.temporal_control import evaluate, scene_command
from active.vision import CORNERS
from route import JOINTS, SHELF


def encode(values):
    return base64.b64encode(zlib.compress(values.tobytes())).decode()


def geometry(x):
    t = np.eye(4)
    t[:3, 3] = [x, 0, 0.45]
    return t


class MetricTests(unittest.TestCase):
    def test_broad_depth_bias_does_not_hide_a_local_protrusion(self):
        fixed = np.full(SHAPE, 0.60)
        closer = fixed - 0.06
        support = np.ones(SHAPE, bool)
        self.assertFalse(foreground_depth(fixed, closer, support, 0.015).any())
        closer[54:64, 73:86] -= 0.10
        result = foreground_depth(fixed, closer, support, 0.015)
        self.assertTrue(result[54:64, 73:86].all())
        result[54:64, 73:86] = False
        self.assertFalse(result.any())

    def setUp(self):
        model = NS(frames=lambda q: {BASE: np.eye(4), "palm": geometry(q[JOINTS[0]])})
        self.robot = SelfFilter(model, [("palm", CORNERS * 0.030)])
        self.q = np.zeros(16)
        self.q[0] = -0.5
        self.anchor = encode(np.full(SHAPE, 600, "<u2"))
        self.world = World(
            {
                "predicted_mm": self.anchor,
                "anchor_mm": self.anchor,
                "K": [[340, 0, 160], [0, 340, 120], [0, 0, 1]],
                "base_from_chest": np.eye(4),
            },
            self.robot,
        )
        self.labels = encode(np.zeros(GRID, "u1"))

    def read(self, k, z=750, *, visible=True):
        frame = np.full(SHAPE, 750, "<u2")
        frame[50:70, 65:95] = z if visible else 0
        return self.world.update(
            {
                "stamp_ns": k * 100_000_000,
                "optical_mm": encode(frame),
                "labels": self.labels,
            },
            self.q,
        )

    def test_short_fk_occlusion_reuses_anchor_without_creating_clearance(self):
        self.read(1, 500)
        frame = np.full(SHAPE, 750, "<u2")
        frame[:, :55] = 0
        def update(k):
            return self.world.update(dict(stamp_ns=k * 100_000_000, optical_mm=encode(frame),
                                          labels=self.labels), self.q)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            update(2)
        owned = self.robot.ownership
        def arm(xyz, *args):
            body, held, placed, shadow = owned(xyz, *args)
            shadow |= xyz[:, 0] < -.09
            return body, held, placed, shadow
        self.robot.ownership = arm
        r = update(3)
        self.assertTrue(r["occlusion_recovery"])
        self.assertTrue(r["covered"])
        with self.assertRaisesRegex(ValueError, "hidden"):
            scene_command(dict(r, capture_sha256="test"), "test", r["stamp_ns"])
        self.assertGreater(r["explained_missing"], 0)
        self.assertEqual(r["clear_count"], 0)
        self.assertGreater(r["retained_box_count"], 0)
        frame[:, 55:] = 900
        with self.assertRaisesRegex(ValueError, "disagrees"):
            update(4)
        frame[:, 55:] = 750
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            update(12)

    def test_robot_changes_with_encoders_and_front_object_survives(self):
        pts = np.array([[0, 0, 0.45], [0, 0, 0.35], [0, 0, 0.485], [-0.5, 0, 0.45]])
        np.testing.assert_array_equal(self.robot.mask(pts, np.zeros(16)), [1, 0, 1, 0])
        np.testing.assert_array_equal(self.robot.mask(pts, self.q), [0, 0, 0, 1])
        with self.assertRaises(ValueError):
            self.robot.mask(pts, self.q[:-1])

    def test_finite_segments_keep_closer_intruder(self):
        p = np.array([[0, 0, 0.30], [0, 0, 0.45], [0, 0, 0.80], [0.25, 0, 0.8]])
        np.testing.assert_array_equal(
            occluded(p, np.zeros(3), geometry(0), np.ones(3) * 0.03), [0, 1, 1, 0]
        )
        np.testing.assert_array_equal(
            self.robot.mask(p, np.zeros(16), np.zeros(3)), [0, 1, 1, 0]
        )

    def test_only_the_verified_package_and_its_occlusion_follow_the_tool(self):
        model = NS(
            frames=lambda q: {
                BASE: np.eye(4),
                "palm": geometry(-0.2),
                SHELF["tip_link"]: geometry(q[JOINTS[0]]),
            }
        )
        robot = SelfFilter(model, [("palm", CORNERS * 0.030)])
        bag = geometry(0)
        bag[2, 3] = 0
        points = np.array(
            [[0, 0, 0.30], [0, 0, 0.45], [0, 0, 0.8], [-0.20, 0, 0.45], [0.15, 0, 0.45]]
        )
        arm, held, placed, hidden = robot.ownership(
            points, np.zeros(16), np.zeros(3), bag
        )
        np.testing.assert_array_equal(arm, [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(held, [0, 1, 0, 0, 0])
        np.testing.assert_array_equal(hidden, [0, 0, 1, 0, 0])
        self.assertFalse(placed.any())
        q = np.zeros(16)
        q[0] = 0.15
        _, held, _, _ = robot.ownership(points, q, np.zeros(3), bag)
        np.testing.assert_array_equal(held, [0, 0, 0, 0, 1])
        _, held, placed, hidden = robot.ownership(
            points, q, np.zeros(3), placed=[[-0.02, -0.07, 0.35], [0.02, 0.07, 0.55]]
        )
        np.testing.assert_array_equal(placed, [0, 1, 0, 0, 0])
        self.assertFalse(held.any() or hidden.any())

    def test_map_for_an_old_payload_context_is_never_used(self):
        import json
        import time

        lane = MetricLane("capture", lambda *a, **kw: None)
        lane.sync_context(False, None)
        item = dict(
            self.read(1, 500),
            capture_sha256="capture",
            context=1,
            stamp_ns=time.time_ns(),
        )
        lease = NS(temporal=packet(b"TEMPORAL " + json.dumps(item).encode()))
        self.assertIsNotNone(lane.current(lease))
        lane.sync_context(True, np.eye(4))
        self.assertIsNone(lane.current(lease))
        self.assertIsNone(packet(b"TEMPORAL {"))
        self.assertIsNone(packet(b"TEMPORAL " + b"0" * 8200))
        future = dict(item, stamp_ns=time.time_ns() + 2_000_000_000)
        self.assertIsNone(packet(b"TEMPORAL " + json.dumps(future).encode()))

    def test_scale_drift_is_not_a_collision_and_real_depth_is_local(self):
        self.assertEqual(self.read(1)["boxes_mm"], [])
        scene = self.read(2, 500)
        b = bounds(scene["boxes_mm"])
        self.assertGreater(len(b), 0)
        self.assertGreater(b[:, 0, 2].min(), 0.37)
        self.assertLess(b[:, 1, 2].max(), 0.43)
        self.assertGreater(self.read(3, visible=False)["retained_box_count"], 0)
        for k in (4, 5, 6):
            s = self.read(k)
            self.assertEqual(s["clear_count"], k - 3)
        with self.assertRaises(ValueError):
            self.read(6)

    def test_previous_obstacle_requires_three_visible_observations_after_gap(self):
        self.assertTrue(self.read(1, 500)["boxes_mm"])
        self.assertFalse(self.read(2)["covered"])
        self.assertFalse(self.read(3)["covered"])
        self.assertEqual(self.read(15)["clear_count"], 1)
        hidden = self.read(16, visible=False)
        self.assertGreater(hidden["retained_box_count"], 0)
        self.assertTrue(hidden["boxes_mm"])
        self.assertGreater(hidden["previous_unknown"], 0)
        for k in (17, 18, 19):
            self.assertEqual(self.read(k)["clear_count"], k - 16)
        self.assertEqual(self.read(20, visible=False)["retained_box_count"], 0)

    def test_registered_payload_behind_old_obstacle_allows_clearance(self):
        classify = self.robot.ownership

        def ownership(points, q, origin, held=None, placed=None):
            own, payload, placed, shadow = classify(points, q, origin, held, placed)
            payload |= points[:, 2] > 0.55
            return own, payload, placed, shadow

        self.robot.ownership = ownership
        initial = self.read(1, 500)
        self.assertTrue(initial["boxes_mm"])
        for k in (2, 3, 4):
            scene = self.read(k)
            self.assertGreater(scene["payload_points"], 0)
            self.assertFalse(scene["covered"])
            self.assertEqual(scene["clear_count"], k - 1)
            self.assertEqual(bool(scene["retained_box_count"]), k < 4)

    def test_invalid_geometry_and_cross_run_inputs_are_rejected(self):
        for v in (
            None,
            [[0, 0, 0, 1, 2]],
            [[0, 0, 0, 0, 10, 10]],
            [[0, 0, 0, 1, 1, 2000]],
            [[0, 0, 0, 1, 2, float("nan")]],
            [[0, 0, 0, 10, 10, 10]] * 97,
        ):
            with self.assertRaises(ValueError):
                bounds(v)
        s = dict(self.read(1), capture_sha256="a")
        with self.assertRaises(ValueError):
            scene_command(s, "a", s["stamp_ns"])
        self.read(2)
        s = dict(self.read(3), capture_sha256="a")
        for capture, now in [("b", s["stamp_ns"]), ("a", 0), ("a", 1_000_000_000)]:
            with self.assertRaises(ValueError):
                scene_command(s, capture, now)

    def test_detour_must_be_revalidated_before_reconnection(self):
        scene = dict(self.read(1, 500), capture_sha256="a")
        points = np.zeros((2, 15))
        points[-1, 7] = 0.1
        calls = []

        def request(cmd):
            self.assertEqual(cmd["temporal_scene"]["boxes_mm"], scene["boxes_mm"])
            calls.append(cmd["op"])
            if len(calls) == 1:
                raise ValueError("temporal_workspace/carried_pouch")
            if cmd["op"] == "refine":
                return {
                    "path": [points[0, 7:14], [0, 0.1, 0, 0, 0, 0, 0], points[-1, 7:14]]
                }
            return {"checked": len(cmd["points"])}

        result = evaluate(
            request, scene, "a", scene["stamp_ns"], points[0], points, loaded=True
        )
        self.assertEqual(calls, ["validate", "refine", "validate"])
        self.assertEqual(result["action"], "reroute")
        self.assertGreater(result["checks"], 3)

    def test_no_detour_when_endpoint_is_occupied(self):
        s = dict(self.read(1, 500), capture_sha256="a")

        def blocked(cmd):
            raise ValueError("goal collision temporal_workspace")

        result = evaluate(
            blocked, s, "a", s["stamp_ns"], np.zeros(15), np.zeros((2, 15)), loaded=True
        )
        self.assertEqual(result["action"], "hold")


class TemporalCadence(unittest.TestCase):
    def wait_for(self, gap):
        clock = [0.]
        actual = (0.,) * 14 + (.01,)
        lane = MetricLane('capture', lambda *a, **k: None)
        lane.sync_context(False, None)
        lease = NS(temporal=None)
        player = NS(lease=lease, grip=None, scene_resumes=0, command=actual,
                    feedback=lambda **kw: (actual, (0.,) * 15))
        def pump(dt):
            clock[0] += dt
            stamp = None
            if clock[0] >= .35:
                stamp = 10_000_000_000
            if clock[0] >= gap + .35:
                stamp = 10_000_000_000 + round(gap * 1e9)
            if clock[0] >= gap + .63:
                stamp = 10_000_000_000 + round((gap + .28) * 1e9)
            if stamp is not None:
                lease.temporal = dict(context=1, capture_sha256='capture', stamp_ns=stamp,
                                      frame=BASE, covered=False, boxes_mm=[], clear_count=3)
        active = NS(phase='carry_to_shelf', node=NS(pump=pump, mock=True), sweep=None)
        with patch('active.metric_lane.time.monotonic', side_effect=lambda: clock[0]), \
                patch('active.metric_lane.time.time_ns', side_effect=lambda: 10_000_000_000 + round(clock[0] * 1e9)):
            lane.wait(active, player, actual, (0.,) * 15, 'waiting for a new map')
        self.assertEqual(player.scene_resumes, 1)
        return clock[0], lane.scene['stamp_ns']

    def test_short_expired_intervals_stay_stopped_then_use_a_fresh_scene(self):
        elapsed, stamp = self.wait_for(.28)
        self.assertGreaterEqual(elapsed, .65)
        self.assertLess(elapsed, .9)
        self.assertLessEqual(10_000_000_000 + round(elapsed * 1e9) - stamp, 450_000_000)

    def test_long_inference_outage_requires_two_new_exposures(self):
        elapsed, stamp = self.wait_for(1.8)
        self.assertGreaterEqual(elapsed, 2.45)
        self.assertEqual(stamp, 12_080_000_000)


if __name__ == "__main__":
    unittest.main()
