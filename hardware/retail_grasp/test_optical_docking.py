"""Registration must discriminate independent camera, shelf and robot evidence."""

import json
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from shelf_feedback import PROTOCOL, ShelfFeedback

try:
    import cv2
except ImportError:
    cv2 = None


class FrameContract(unittest.TestCase):
    def test_dock_bound_to_trial_and_cannot_move_during_placement(self):
        token = "b" * 64
        stamp = 1_000_000_000
        source = dict(
            protocol=PROTOCOL,
            frame_id="retail_observed_shelf",
            stamp_ns=stamp,
            chest_sha256=token,
            calibration_sha256=token,
            base_from_shelf=np.eye(4).tolist(),
            registration_error_m=0.006,
            views=dict(chest=[], left=[]),
        )
        f = ShelfFeedback(auto_session=token)

        def send(**overrides):
            nonlocal stamp
            stamp += 25_000_000
            f.receive(SimpleNamespace(data=json.dumps(dict(source, stamp_ns=stamp) | overrides)), now=stamp)
            return f.ready(token, stamp)

        self.assertFalse(send(calibration_sha256="c" * 64))
        self.assertFalse(send(frame_id="openarm_body_link0"))
        self.assertTrue(send())
        self.assertTrue(send(registration_error_m=0.009))
        wrong = np.eye(4)
        wrong[0, 3] = 0.018
        self.assertFalse(send(base_from_shelf=wrong.tolist()))

    def test_manual_route_rejects_camera_only_shelf_frame(self):
        f = ShelfFeedback()
        msg = dict(
            protocol=PROTOCOL,
            frame_id="retail_observed_shelf",
            stamp_ns=10,
            chest_sha256="f" * 64,
            calibration_sha256="a" * 64,
            registration_error_m=0.007,
            views=dict(chest=[], left=[]),
        )
        f.receive(SimpleNamespace(data=json.dumps(msg)), now=10)
        self.assertFalse(f.ready("f" * 64, 10))


@unittest.skipIf(cv2 is None, "OpenCV runs on the camera workstation")
class WristRegistration(unittest.TestCase):
    def setUp(self):
        from tool_alignment import ToolAnchor

        self.anchor = ToolAnchor()
        self.k = np.array([[400.0, 0.0, 180.0], [0.0, 400.0, 120.0], [0.0, 0.0, 1.0]])
        rng = np.random.default_rng(22)
        self.shape = []
        for offset, radius in (
            ([-0.062, -0.021, 0], [0.045, 0.016, 0.022]),
            ([0.01, 0, -0.015], [0.014, 0.030, 0.04]),
            ([0.051, 0.016, -0.03], [0.024, 0.007, 0.012]),
        ):
            n = rng.normal(size=(1900, 3))
            n /= np.linalg.norm(n, axis=1)[:, None]
            self.shape.append(n * radius + offset)
        self.datum = np.eye(4)
        self.datum[:3, 3] = [0.008, -0.002, 0.005]

    def observe(self, i, wrong=False):
        from optical_docking import transform

        tip = np.array([0.035 * np.cos(0.9 * i), 0.073 * np.sin(0.9 * i), 0.48 + 0.037 * np.cos(0.6 * i)])
        r = Rotation.from_euler("zyx", [i * 18, -7 * i, i * 9], degrees=True).as_matrix()
        parts = [p @ r.T + tip for p in self.shape]
        p = transform(np.linalg.inv(self.datum), np.vstack(parts))
        uv = np.rint(p[:, :2] / p[:, 2, None] * np.diag(self.k)[:2] + self.k[:2, 2]).astype(int)
        valid = ((uv >= 2) & (uv < [358, 238])).all(1)
        uv = uv[valid]
        depth = np.full((240, 360), 2000, "u2")
        np.minimum.at(depth, (uv[:, 1], uv[:, 0]), (p[valid, 2] * 1000).astype("u2"))
        mm = cv2.erode(depth, np.ones((3, 3), "u1"))
        if wrong:
            mm[:] = 460
        return parts, mm, tip

    def test_measured_metric_offset_has_independent_wrist_witness(self):
        from optical_docking import separation

        for i in range(12):
            parts, mm, tip = self.observe(i)
            try:
                self.anchor.add(parts, self.k, mm, np.eye(4), tip)
            except ValueError:
                continue
            if self.anchor.base_from_scene is not None:
                break
        self.assertIsNotNone(self.anchor.base_from_scene)
        shift, angle = separation(self.datum, self.anchor.base_from_scene)
        self.assertLess(shift, 0.003)
        self.assertLess(angle, 1.0)

    def test_flat_background_and_repeated_pose_cannot_anchor(self):
        for i in range(12):
            parts, mm, tip = self.observe(i, wrong=True)
            try:
                self.anchor.add(parts, self.k, mm, np.eye(4), tip)
            except ValueError:
                pass
        self.assertIsNone(self.anchor.base_from_scene)
        from tool_alignment import ToolAnchor

        repeated = ToolAnchor()
        parts, mm, tip = self.observe(0)
        for i in range(12):
            repeated.add(parts, self.k, mm, np.eye(4), tip)
        self.assertIsNone(repeated.base_from_scene)
        self.assertEqual(len(repeated.samples), 1)

    def test_missing_shelf_depth_cannot_register(self):
        from optical_docking import deck_check

        with self.assertRaises(ValueError):
            deck_check(np.zeros((240, 360), "u2"), self.k, np.eye(4), 0.127, 0.368)
