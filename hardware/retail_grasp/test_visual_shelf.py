"""Regression cases for measured grip height, identity, standing and directed facing."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import sys

research = Path(__file__).resolve().parent.parent.parent / "research" / "three_bag_imitation"
if research.is_dir():
    sys.path.insert(0, str(research))

import numpy as np
from scipy.spatial.transform import Rotation

from camera_registration import CAMERAS, fit_registration
from pouch_pose import ObservationPending
from retail_observer import registration
from shelf_control import nominal_grasp, seat_goal
from shelf_feedback import Film, PROTOCOL, ShelfFeedback, angle, distance
from taught import load_route
from visual_release import facing_press, jaw_hulls


ROUTE = load_route()
DECK = ROUTE["fixture"]["deck_z_m"]
START = 12_000_000_000
SIZE = np.array([0.118, 0.168])


def pouch(x, yaw=0.0, lean=10.0, edge=DECK):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("zy", [yaw, lean], degrees=True).as_matrix()
    pose[:3, 3] = [x, -0.12, DECK + 0.084]
    return Film(pose, SIZE.copy(), edge)


def observe(state, frames, start=START, digest="a" * 64):
    last = start
    for i, views in enumerate(frames):
        last = start + i * 150_000_000
        encoded = {}
        for name, faces in zip(("chest", "left"), views):
            encoded[name] = [
                dict(pose=f.pose.tolist(), size_m=f.size.tolist(), edge_z_m=f.edge, inliers=20, rms_mm=1.4)
                for f in faces
            ]
        payload = dict(
            protocol=PROTOCOL,
            frame_id="openarm_body_link0",
            stamp_ns=last,
            views=encoded,
            chest_sha256="b" * 64,
            calibration_sha256=digest,
            registration_error_m=0.001,
        )
        state.receive(SimpleNamespace(data=json.dumps(payload)), now=last)
    return last


class TestHeldGeometry(unittest.TestCase):
    def test_high_and_low_grasp_change_real_wrist_height(self):
        packet = ROUTE["packets"][0]
        wrist = np.array(packet["precision"]["seat"])
        measured = wrist @ nominal_grasp(packet)
        desired = []
        goals = []
        for dz in (-0.008, 0.008):
            observed = measured.copy()
            observed[2, 3] += dz
            goal, wanted, grip = seat_goal(packet, wrist, Film(observed, SIZE, None), {}, ROUTE["fixture"])
            np.testing.assert_allclose(goal @ grip, wanted, atol=1e-9)
            self.assertAlmostEqual(wanted[2, 3] - abs(wanted[2, :3]) @ [0.007, 0.059, 0.084], DECK + 0.003)
            desired.append(wanted)
            goals.append(goal)
        np.testing.assert_allclose(*desired)
        self.assertAlmostEqual(goals[0][2, 3] - goals[1][2, 3], 0.016, places=5)

    def test_angle_and_previous_pouch_move_seat(self):
        packet = ROUTE["packets"][1]
        wrist = np.array(packet["precision"]["seat"])
        seen = wrist @ nominal_grasp(packet)
        seen[:3, :3] = Rotation.from_euler("z", 3.0, degrees=True).as_matrix() @ seen[:3, :3]
        previous = pouch(ROUTE["fixture"]["board_x_m"] - 0.020)
        result = []
        for shift in (0.0, -0.004):
            previous.pose[0, 3] += shift
            goal, wanted, grip = seat_goal(
                packet, wrist, Film(seen, SIZE, None), {1: previous}, ROUTE["fixture"]
            )
            np.testing.assert_allclose(goal @ grip, wanted, atol=1e-9)
            self.assertGreater(angle(goal, wrist), 2.0)
            result.append(goal)
        self.assertAlmostEqual(result[1][0, 3] - result[0][0, 3], -0.004)


class TestStanding(unittest.TestCase):
    def setUp(self):
        self.state = ShelfFeedback()
        self.one, self.two = pouch(0.310), pouch(0.277)
        self.priors = {1: self.one.pose, 2: self.two.pose}
        self.views = ([self.one, self.two], [self.one])

    def seen(self, when):
        return self.state.poses(self.priors, {1, 2}, {1, 2}, ROUTE["fixture"], now=when)

    def test_steady_after_brush(self):
        stable = pouch(0.307, yaw=3.0)
        now = observe(
            self.state, [self.views, ([stable, self.two], [stable]), ([stable, self.two], [stable])]
        )
        self.assertEqual(set(self.seen(now)), {1, 2})

    def test_real_cpu_frame_interval_and_settling_toward_measured_previous(self):
        for t in (START, START + 320_000_000, START + 690_000_000):
            observe(self.state, [([self.one, self.two], [self.one])], start=t)
        old_held = self.two.pose.copy()
        old_held[0, 3] -= 0.048
        seen = self.state.poses(
            {1: self.one.pose, 2: old_held}, {1, 2}, {1, 2}, ROUTE["fixture"], now=t, anchored={1}
        )
        self.assertEqual(set(seen), {1, 2})

    def test_one_face_cannot_confirm_two(self):
        for missing in ([self.one], [pouch(0.2935)], []):
            now = observe(self.state, [(missing, missing)] * 3, start=self.state.stamp + 1_000_000_000)
            with self.assertRaises(ObservationPending):
                self.seen(now)

    def test_bottom_hidden_or_tilt_ambiguous(self):
        for value in (pouch(0.310, edge=None), pouch(0.310, lean=48.0)):
            now = observe(self.state, [([value, self.two], [])] * 3, start=self.state.stamp + 1_000_000_000)
            with self.assertRaises(ObservationPending):
                self.seen(now)

    def test_independent_cameras_disagree(self):
        other = pouch(0.310, yaw=19.0)
        now = observe(self.state, [([self.one, self.two], [other])] * 3)
        with self.assertRaises(ObservationPending):
            self.seen(now)

    def test_stale_repeat_and_bad_calibration(self):
        now = observe(self.state, [self.views] * 3)
        self.assertTrue(self.state.ready("b" * 64, now))
        with self.assertRaises(ObservationPending):
            self.seen(now + 501_000_000)
        observe(self.state, [self.views] * 2, start=START)
        self.assertEqual(len(self.state.history), 3)
        observe(self.state, [self.views], start=now + 10_000_000, digest="c" * 64)
        self.assertFalse(self.state.ready("b" * 64, now + 10_000_000))

    def test_three_observations_of_a_fall_latch(self):
        fallen = pouch(0.310, lean=72.0)
        view = ([fallen, self.two], [])
        now = observe(self.state, [view] * 2)
        with self.assertRaises(ObservationPending):
            self.seen(now)
        now = observe(self.state, [view], start=now + 150_000_000)
        with self.assertRaisesRegex(RuntimeError, "倒"):
            self.seen(now)
        now = observe(self.state, [self.views] * 3, start=now + 150_000_000)
        with self.assertRaisesRegex(RuntimeError, "倒"):
            self.seen(now)


class TestFacing(unittest.TestCase):
    def test_selects_opposite_corners_and_limits_stroke(self):
        centre = np.array([0.28, -0.10, DECK + 0.085])
        limit = 0.003
        for yaw in (-11.0, 11.0):
            film = Rotation.from_euler("z", yaw, degrees=True).as_matrix()
            standoff, goal, width = facing_press(
                centre, film, np.array([1.0, 0.0, 0.0]), 0.40, DECK, np.eye(3), maximum_stroke=limit
            )
            self.assertEqual(np.sign(goal[1] - centre[1]), np.sign(yaw))
            self.assertAlmostEqual(goal[0] - standoff[0], 0.060)
            pads = np.concatenate([v + [0, sign * width, 0] for sign, v in zip((1.0, -1.0), jaw_hulls())])
            n = film[:, 0]
            front = (centre @ n - 0.006 - goal[1] * n[1] - goal[2] * n[2]) / n[0]
            self.assertAlmostEqual(goal[0] + max(pads[:, 0]) - front, limit)
        for yaw in (0.0, 27.0):
            self.assertIsNone(
                facing_press(
                    centre,
                    Rotation.from_euler("z", yaw, degrees=True).as_matrix(),
                    np.array([1.0, 0.0, 0.0]),
                    0.40,
                    DECK,
                    np.eye(3),
                )
            )

    def test_press_requires_precision_smaller_than_its_stroke(self):
        face = pouch(0.28)
        face.fit_error_m = 0.0025
        self.assertTrue(face.press_resolved(0.001))
        self.assertFalse(face.press_resolved(0.0025))

    def test_board_blocks_press(self):
        self.assertIsNone(
            facing_press(
                np.array([0.28, -0.10, DECK + 0.085]),
                Rotation.from_euler("z", 10.0, degrees=True).as_matrix(),
                np.array([1.0, 0.0, 0.0]),
                0.25,
                DECK,
                np.eye(3),
                maximum_stroke=0.003,
            )
        )


class TestCameraSurvey(unittest.TestCase):
    def test_each_serial_requires_the_seven_real_measurements(self):
        points = [
            [0, 0, 0.6],
            [0.15, 0, 0.6],
            [0, 0.15, 0.6],
            [0.15, 0.15, 0.7],
            [-0.05, -0.05, 0.6],
            [0.13, -0.06, 0.65],
            [-0.06, 0.13, 0.6],
        ]
        for role, (frame, serial) in CAMERAS.items():
            pairs = [dict(camera_m=p, base_m=(np.array(p) + [0.1, 0.2, -0.35]).tolist()) for p in points]
            survey = dict(
                frame=frame + "_color_optical_frame",
                serial=serial,
                parent="openarm_body_link0",
                fit=pairs[:4],
                holdout=pairs[4:],
            )
            record = fit_registration(survey)
            record.update(
                survey=survey,
                survey_sha256=hashlib.sha256(json.dumps(survey, sort_keys=True).encode()).hexdigest(),
            )
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "test.json"
                path.write_text(json.dumps(record))
                self.assertAlmostEqual(registration(path, role, verify_survey=True)[0, 3], 0.1)
                record["base_from_camera"][0][3] += 0.03
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    registration(path, role, verify_survey=True)
                del record["survey"]
                path.write_text(json.dumps(record))
                with self.assertRaises(ValueError):
                    registration(path, role, verify_survey=True)
