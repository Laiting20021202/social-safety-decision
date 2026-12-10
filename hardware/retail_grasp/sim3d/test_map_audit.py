"""Metric display regression for a static object, a new return, and an uncertain ray."""

import base64
import unittest
import zlib

import numpy as np

from sim3d.map_audit import Audit


def encode(z):
    return base64.b64encode(zlib.compress(z.astype("<u2").tobytes())).decode()


class SurfaceTest(unittest.TestCase):
    def test_rear_ghost_never_overlays_the_measured_surface(self):
        camera = np.array([[345.0, 0, 160.0], [0, 345.0, 120.0], [0, 0, 1.0]])
        image = np.full((240, 320, 3), [204, 145, 46], np.uint8)
        anchor = Audit(
            {
                "K": camera,
                "pose": np.eye(4),
                "rgb": image,
                "depth": np.full(image.shape[:2], 0.4, "f4"),
            }
        )
        anchor.prepare({"K": camera})
        current = image.copy()
        current[10:40, 10:40] = [64, 170, 84]
        current[100:130, 150:180] = [64, 170, 84]
        z = np.full((120, 160), 535)
        z[65:72, 60:75] = 235
        z[50:65, 75:90] = 300
        _, _, shown, static = anchor.estimate(current, {"optical_mm": encode(z)}, 1.0)
        self.assertAlmostEqual(shown[75, 70], 0.4)
        self.assertTrue(static[75, 70])
        self.assertAlmostEqual(shown[68, 70], 0.4)
        self.assertTrue(static[68, 70])
        self.assertEqual(shown[12, 12], 0.0)
        self.assertAlmostEqual(shown[55, 80], 0.3)
        self.assertFalse(static[55, 80])
