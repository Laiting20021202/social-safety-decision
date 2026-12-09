"""Exercise the actual package artwork, camera model and depth boundary without ROS or a robot."""

import unittest
from pathlib import Path

import sys

research = Path(__file__).resolve().parent.parent.parent / "research" / "three_bag_imitation"
if research.is_dir():
    sys.path.insert(0, str(research))

import cv2
import numpy as np
import visual_pouch

from pouch_camera import PrintedFaces
from shelf_feedback import angle
from survey_camera import box_center


class PrintedSurfaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.faces = PrintedFaces()
        cls.deck = cls.faces.fixture["deck_z_m"]
        cls.k = np.array([[540.0, 0.0, 320.0], [0.0, 540.0, 240.0], [0.0, 0.0, 1.0]])
        cls.extr = np.eye(4)
        cls.extr[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        cls.extr[:3, 3] = [-0.10, -0.12, 0.23]
        cls.photo = cv2.imread(str(Path(visual_pouch.__file__).with_name("cod_snack_reference.jpg")))
        cls.bgr = np.full((480, 640, 3), 47, dtype=np.uint8)
        cls.center = np.array([0.304, -0.12, cls.deck + 0.084])
        # Parallel camera looking at the face, with a measured horizontal shelf below.
        z = cls.center[0] - 0.004 - cls.extr[0, 3]
        yy, xx = np.indices(cls.bgr.shape[:2])
        shelf_depth = (cls.extr[2, 3] - cls.deck) * cls.k[1, 1] / np.maximum(1.0, yy - cls.k[1, 2])
        cls.mm = np.rint(np.where((yy > 240) & (shelf_depth < 1.5), shelf_depth, 0.9) * 1000).astype("u2")
        u = (xx - 320) * z / 540
        v = cls.extr[2, 3] - (yy - 240) * z / 540 - cls.center[2]
        inside = (np.abs(u) <= 0.059) & (np.abs(v) <= 0.084)
        h, w = cls.photo.shape[:2]
        px = ((u / 0.118 + 0.5) * 0.610 + 0.198) * w
        py = (1.0 - (v / 0.168 + 0.5) * 0.923 - 0.039) * h
        cls.bgr[inside] = cv2.remap(cls.photo, px.astype("f4"), py.astype("f4"), cv2.INTER_LINEAR)[inside]
        cls.mm[inside] = round(1000 * z)

    def test_resolves_dimensions_orientation_and_visible_lower_boundary(self):
        hits = self.faces.measure(self.bgr, self.mm, self.k, self.extr)
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        pose = np.array(hit["pose"])
        np.testing.assert_allclose(pose[:3, 3], self.center, atol=0.003)
        np.testing.assert_allclose(hit["size_m"], [0.118, 0.168], atol=0.004)
        self.assertLess(angle(pose, np.eye(4)), 3.0)
        self.assertIsNotNone(hit["edge_z_m"])
        self.assertLess(abs(hit["edge_z_m"] - self.deck), 0.006)

    def test_similar_colour_boundary_without_support_is_insufficient(self):
        depth = self.mm.copy()
        depth[:] = 400  # Vertical plane carrying the same print in front of a dark background.
        hits = self.faces.measure(self.bgr, depth, self.k, self.extr)
        self.assertTrue(hits)
        self.assertIsNone(hits[0]["edge_z_m"])
        self.assertFalse(self.faces.measure(self.bgr, np.zeros_like(depth), self.k, self.extr))
        self.assertFalse(self.faces.measure(np.zeros_like(self.bgr), self.mm, self.k, self.extr))

    @unittest.skipUnless(
        hasattr(getattr(cv2, "aruco", None), "ArucoDetector"),
        "camera observer image supplies AprilTag decoder",
    )
    def test_existing_white_box_and_wrong_wrist_family(self):
        k = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 140.0], [0.0, 0.0, 1.0]])
        depth = np.full((280, 320), 650, "u2")

        def tag(family):
            image = np.full(depth.shape, 255, "u1")
            image[80:200, 100:220] = cv2.aruco.generateImageMarker(
                cv2.aruco.getPredefinedDictionary(family), 0, 120
            )
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        np.testing.assert_allclose(
            box_center(tag(cv2.aruco.DICT_APRILTAG_25h9), depth, k), [0, 0, 0.65], atol=0.002
        )
        with self.assertRaises(ValueError):
            box_center(tag(cv2.aruco.DICT_APRILTAG_36h11), depth, k)
