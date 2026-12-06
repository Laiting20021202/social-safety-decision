"""Check that the RGB estimate uses the expected metric patch and camera frame."""

import unittest

import cv2
import numpy as np

from sim3d.pouch_rgb import solve_print


class PrintPoseTest(unittest.TestCase):
    def test_localizes_known_print_from_projection(self):
        y, z = np.meshgrid(np.linspace(-0.04, 0.04, 5), np.linspace(-0.06, 0.06, 5))
        local = np.c_[0.003 * np.cos(y.ravel() * 22), y.ravel(), z.ravel()]
        facing, _ = cv2.Rodrigues(np.array([0.15, 0.5, -0.13]))
        rotation, _ = cv2.Rodrigues(np.array([0.0, 0.0, 0.2]))
        camera = np.eye(4)
        camera[:3, :3], camera[:3, 3] = rotation, [0.03, -0.03, 0.12]
        rv, _ = cv2.Rodrigues(camera[:3, :3].T @ facing)
        center = np.array([0.19, -0.04, 0.59])
        t = rotation.T @ (center - camera[:3, 3])
        K = np.array([[450.0, 0.0, 320.0], [0.0, 450.0, 180.0], [0.0, 0.0, 1.0]])
        pixels = cv2.projectPoints(local, rv, t, K, None)[0][:, 0]
        r = solve_print(local, pixels, K, camera, center, facing)
        self.assertIsNotNone(r)
        np.testing.assert_allclose(r[0], center, atol=0.001)
        np.testing.assert_allclose(r[1], facing, atol=0.003)
        self.assertIsNone(solve_print(local, pixels, K, camera, center + 0.10, facing))
        self.assertIsNone(solve_print(local, pixels, K, camera, center, facing.T))
