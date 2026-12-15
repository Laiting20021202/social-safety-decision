"""Geometry and invalidation on the same monitor, without hardware access."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from active.background import chest_change
from active.session import Active
from active.sweep import RouteSweep
from active.vision import CORNERS
from route import JOINTS, SHELF
from test_active_obstacle import scene, shift


def pose(x=0.0, z=1.0):
    T = np.eye(4)
    T[:3, 3] = [x, 0, z]
    return T


def at(x):
    return np.r_[x, np.zeros(14)]


def region(x, extra=None):
    mask = np.zeros((180, 320), "u1")
    pixels = mask.copy()
    pixels[85:95, x - 5 : x + 5] = 1
    if extra is not None:
        pixels[85:95, extra - 5 : extra + 5] = 1
    return {"bbox_xywh": [x - 5, 85, 10, 10], "area_px": 100}, (
        None,
        None,
        None,
        mask,
        pixels,
    )


class SweptVolume(unittest.TestCase):
    def setUp(self):
        self.chest = {
            "K": [[230, 0, 160], [0, 230, 90], [0, 0, 1]],
            "size": [180, 320],
            "base_from_chest": np.eye(4),
        }

        def frames(q):
            hand = pose(q[JOINTS[0]])
            return {
                "openarm_body_link0": np.eye(4),
                "openarm_right_hand": hand,
                SHELF["tip_link"]: hand,
                "openarm_left_hand": pose(-0.42),
            }

        self.project = NS(
            links=[("openarm_right_hand", CORNERS * 0.01)],
            model=NS(frames=frames),
            lf=0.0,
            bag=pose(0.36, 0.0),
        )
        self.still = RouteSweep(self.project, self.chest, [at(0)], False)

    def test_occupied_voxels_exclude_stationary_camera_and_empty_box_corners(self):
        self.project.links.append(("openarm_left_hand", CORNERS * .025))
        sweep = RouteSweep(self.project, self.chest, [at(0), at(.05), at(.12)], False)
        camera = [[-460, -40, 950, -380, 40, 1050]]
        self.assertEqual(sweep.metric_hit(camera, at(0), remaining=True)["component"], "openarm_left_hand")
        self.assertIsNone(sweep.occupied_voxel_hit(camera, np.array([[-.42, 0, 1]]), at(0)))

        region = [[15, -15, 950, 150, 150, 1050]]
        self.assertIsNotNone(sweep.metric_hit(region, at(0), remaining=True))
        self.assertIsNone(sweep.occupied_voxel_hit(region, np.array([[.08, .12, 1.]]), at(0)))
        self.assertIsNone(sweep.occupied_voxel_hit(region, np.array([[.08, .055, 1.]]), at(0)))
        self.assertEqual(sweep.occupied_voxel_hit(region, np.array([[.08, 0, 1.]]), at(0))["component"],
                         "openarm_right_hand")

    def test_voxel_prefilter_retains_grazing_cells_and_first_route_sample(self):
        from sim3d.temporal_pair import VOXEL_M

        sweep = RouteSweep(self.project, self.chest, [at(0), at(.10), at(.20)], False)
        region = [[50, -60, 950, 250, 60, 1050]]
        tangent = sweep.voxel_half[0, 1] + sweep.voxel_margins[1] + VOXEL_M / 2
        cells = np.array([[.20, 0., 1.], [.10, tangent, 1.]])
        hit = sweep.occupied_voxel_hit(region, cells, at(0))
        self.assertEqual(hit["route_sample"], 1)
        self.assertEqual(hit["voxel_center_m"], cells[1].tolist())
        cells[1, 1] += 1e-6
        self.assertEqual(sweep.occupied_voxel_hit(region, cells, at(0))["route_sample"], 2)

    def test_occupied_voxel_uses_rotated_part_axes(self):
        self.project.links = [("openarm_right_hand", CORNERS * [.125, .074, .112])]
        frames = self.project.model.frames
        rotation = Rotation.from_euler("xyz", [157.13, 75.56, 22.06], degrees=True).as_matrix()

        def rotated_frames(q):
            result = frames(q)
            result["openarm_right_hand"][:3, :3] = rotation
            return result

        self.project.model.frames = rotated_frames
        sweep = RouteSweep(self.project, self.chest, [at(0), at(.001)], False)
        box = [[-103, 1, 1159, -49, 55, 1212]]
        self.assertIsNotNone(sweep.metric_hit(box, at(0)))
        self.assertIsNone(sweep.occupied_voxel_hit(box, np.array([[-.076, .0279, 1.1855]]), at(0)))

    def test_occupied_voxel_meets_oriented_pouch_geometry(self):
        self.project.bag[:3, :3] = Rotation.from_euler("z", 45, degrees=True).as_matrix()
        sweep = RouteSweep(self.project, self.chest, [at(0), at(.001)], True)
        box = [[330, -30, 970, 460, 100, 1030]]
        self.assertEqual(sweep.metric_hit(box, at(0))["component"], "carried_pouch")
        self.assertIsNone(sweep.occupied_voxel_hit(box, np.array([[.43, .07, 1.]]), at(0)))
        hit = sweep.occupied_voxel_hit(box, np.array([[.36, 0., 1.]]), at(0))
        self.assertEqual(hit["component"], "carried_pouch")

    def test_rotated_pouch_empty_corner_pauses_but_measured_overlap_still_latches(self):
        c = np.sqrt(.5)
        self.project.bag[:3, :3] = [[c, 0, c], [0, 1, 0], [-c, 0, c]]
        sweep = RouteSweep(self.project, self.chest, [at(0)], True)
        corner = [285, 85, 4, 4]
        centre = [245, 85, 4, 4]
        self.assertEqual(sweep.hand_intersection([corner], at(0))[:2],
                         ("planned", "carried_pouch"))
        for boxes in ([centre], [corner, centre], [centre, corner]):
            self.assertEqual(sweep.hand_intersection(boxes, at(0))[:2],
                             ("measured", "carried_pouch"))
        self.assertEqual(sweep.hand_intersection([corner], at(.18))[0], "measured")

    def test_wrist_print_requires_carried_face_and_interior_box(self):
        self.project.wrist_rgb = {**self.chest, "hand_from_wrist": pose(.42, -1.)}
        self.project.bag = pose(0, 0)
        self.project.bag[:3, :3] = [[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]]
        q = [0.] * 16
        sweep = RouteSweep(self.project, self.chest, [at(0)], True)
        box = [155, 85, 10, 10]
        shape = [[155, 85], [165, 95]] * 10 + [[160, 90], [0, 0]]
        self.assertFalse(sweep.inside_print(box, q, None))
        self.assertFalse(sweep.inside_print(box, q, [[160, 90]] * 21 + [[0, 0]]))
        self.assertTrue(sweep.inside_print(box, q, shape))
        self.assertEqual(sweep.wrist_intersection([box], at(0), q, [shape])[1], "carried_pouch")
        self.project.links.append(("openarm_right_link7", CORNERS * .01))
        frames = self.project.model.frames
        self.project.model.frames = lambda joints: dict(frames(joints), openarm_right_link7=pose())
        extra = RouteSweep(self.project, self.chest, [at(0)], True)
        self.assertEqual(extra.wrist_intersection([box], at(0), q, [shape])[1], "openarm_right_link7")
        self.assertFalse(self.still.inside_print(box, q, shape))
        self.assertFalse(sweep.inside_print([155, 85, 30, 10], q, [[155, 85], [185, 95]] * 10 + [[160, 90], [0, 0]]))
        self.assertFalse(sweep.inside_print([0, 85, 165, 10], q, shape))
        q[0] = .2
        self.assertFalse(sweep.inside_print(box, q, shape))

    def test_wrist_forecast_is_not_current_contact(self):
        self.project.wrist_rgb = {**self.chest, "hand_from_wrist": pose(.42, -1.)}
        q = [0.] * 16
        box = [[50, 85, 115, 10]]
        points = [[50, 85], [60, 95]] * 10 + [[55, 90]]
        hit = self.still.wrist_intersection
        self.assertEqual(hit(box, at(0), q)[0], "measured")
        self.assertEqual(hit(box, at(0), q, [points + [[105, 0]]])[0], "planned")
        current = [[x+105, y] for x, y in points]
        self.assertEqual(hit(box, at(0), q, [current + [[-105, 0]]])[0], "measured")
        with self.assertRaises(ValueError):
            hit(box, at(0), q, [points + [[1, 0]]])

    def test_wrist_projection_uses_exposure_frame_and_planned_motion(self):
        box = [[245, 85, 10, 10]]
        q = [0.0] * 16
        self.assertEqual(self.still.wrist_intersection(box, at(0), q), "unknown wrist")
        self.project.wrist_rgb = {
            **self.chest,
            "hand_from_wrist": pose(0.42, -1.0),
        }
        self.assertIsNone(self.still.wrist_intersection(box, at(0), q))
        moving = RouteSweep(self.project, self.chest, [at(0), at(0.39)], False)
        self.assertEqual(moving.wrist_intersection(box, at(0), q)[0], "planned")
        self.project.wrist_rgb["hand_from_wrist"] = pose(0.03, -1.0)
        self.assertEqual(self.still.wrist_intersection(box, at(0), q)[0], "measured")

    def test_same_size_different_paths_and_measured_start(self):
        center = region(160)
        self.assertEqual(self.still.assess(center, at(0)), "intersects_3d")
        self.assertEqual(
            center[0]["potential_overlap"]["component"], "openarm_right_hand"
        )
        self.assertEqual(self.still.assess(region(250), at(0)), "outside_3d")
        self.assertEqual(self.still.assess(region(250, 160), at(0)), "intersects_3d")
        self.assertEqual(self.still.assess(region(250), at(0.39)), "intersects_3d")
        path = [at(x) for x in np.linspace(-0.4, 0.4, 121)]
        travel = RouteSweep(self.project, self.chest, path, False)
        self.assertEqual(travel.assess(region(160), at(-0.4)), "intersects_3d")
        self.assertEqual(len(travel.hand_envelope(False)), 6)
        self.assertEqual(travel.hand_envelope(True), [])

    def test_hand_cone_checks_current_future_and_payload_without_filling_the_view(self):
        outside = [[245, 85, 10, 10]]
        self.assertIsNone(self.still.hand_intersection(outside, at(0)))
        self.assertEqual(self.still.hand_intersection(outside, at(0.39))[0], "measured")
        carrying = RouteSweep(self.project, self.chest, [at(0)], True)
        self.assertEqual(carrying.hand_intersection(outside, at(0))[1], "carried_pouch")
        moving = RouteSweep(
            self.project, self.chest, [at(x) for x in np.linspace(0, 0.4, 50)], False
        )
        self.assertEqual(moving.hand_intersection(outside, at(0))[0], "planned")

    def test_tight_hand_planes_and_current_vs_forecast(self):
        # The empty corner of a diagonal palm box covers the tool.
        points = np.linspace([145., 170.], [240., 75.], 21)
        points[10, 1] += 3
        rect = [[145, 75, 95, 95]]
        self.assertEqual(self.still.hand_intersection(rect, at(0))[0], "measured")
        def hit(box, pts, shift):
            return self.still.hand_intersection([box], at(0), shapes=[np.vstack([pts, shift])])
        self.assertIsNone(hit(rect[0], points, [0, 0]))
        self.assertEqual(hit([90, 75, 150, 95], points, [-55, 0])[0], "planned")
        self.assertEqual(hit([90, 75, 95, 95], points - [55, 0], [0, 0])[0], "measured")
        with self.assertRaisesRegex(ValueError, "disagree"):
            hit(rect[0], points, [-55, 0])
        points[0, 1] = 180
        self.assertEqual(hit([145, 75, 95, 105], points, [0, 0])[0], "measured")

    def test_clipped_hand_keeps_current_rectangle_separate_from_forecast(self):
        points = np.linspace([20., -2.], [65., 110.], 21)
        shape = np.vstack([points, [140, 0]])
        box = [[20, 0, 185, 110]]
        self.assertEqual(self.still.hand_intersection(box, at(0), shapes=[shape])[0], "planned")
        self.assertEqual(self.still.hand_intersection(box, at(-.46), shapes=[shape])[0], "measured")
        # Missing landmarks cannot downgrade an ambiguous intersection.
        self.assertEqual(self.still.hand_intersection(box, at(0))[0], "measured")

    def test_metric_depth_and_detailed_display_are_independent(self):
        far = [[-10, -10, 475, 10, 10, 525]]
        near = [[-10, -10, 975, 10, 10, 1025]]
        self.assertIsNone(self.still.metric_hit(far, at(0)))
        self.assertEqual(
            self.still.metric_hit(near, at(0))["component"], "openarm_right_hand"
        )
        view = self.still.hand_envelope(False, detailed=True)[0]
        self.assertLessEqual(view[3] - view[0], 22)
        self.assertIsNotNone(self.still.metric_hit(near, at(0)))

    def test_held_bag_and_wrist_mount_are_part_of_the_sweep(self):
        self.project.links.append(("openarm_left_hand", CORNERS * [0.1, 0.1, 0.08]))
        guarded = RouteSweep(self.project, self.chest, [at(0)], True)
        for x in (60, 243):
            self.assertEqual(self.still.assess(region(x), at(0)), "outside_3d")
            self.assertEqual(guarded.assess(region(x), at(0)), "intersects_3d")
        self.assertGreater(guarded.hand_envelope(False)[0][3], 360)
        self.assertLess(guarded.hand_envelope(True)[0][0], -500)

    def test_partial_unseen_and_malformed_are_not_clear(self):
        change = region(241)
        change[1][3][85, 232] = 1
        self.assertEqual(self.still.assess(change, at(0)), "partial_view")
        change[1][3][:] = 1
        self.assertEqual(self.still.assess(change, at(0)), "limited_view")
        self.assertEqual(self.still.assess(region(6), at(0)), "partial_view")
        with self.assertRaises(ValueError):
            RouteSweep(self.project, self.chest, [at(float("nan"))], False)
        with self.assertRaises(ValueError):
            RouteSweep(self.project, self.chest, [], False)

    @patch("active.session.report")
    def test_only_current_validated_transit_can_exclude_a_change(self, report):
        trial = Active(NS(mock=False), at(0), [])
        trial.vision = cam = NS(
            reason="RGB change 100 px",
            change=region(245),
            fresh_pair=Mock(return_value=(1, 2)),
        )
        trial.transit = True
        self.assertFalse(trial.outside_route(at(0)))
        trial.sweep = self.still
        self.assertTrue(trial.outside_route(at(0)))
        report.assert_called_once()
        trial.obstacle = object()
        self.assertFalse(trial.outside_route(at(0)))
        trial.obstacle = None
        trial.transit = False
        self.assertFalse(trial.outside_route(at(0)))
        trial.transit = True
        cam.fresh_pair.side_effect = [(1, 2), None]
        self.assertFalse(trial.outside_route(at(0)))
        cam.reason = "stale RGB camera1"
        self.assertFalse(trial.outside_route(at(0)))

    def test_new_scene_discards_already_computed_sweep(self):
        trial = Active(NS(mock=False), at(0), [])
        trial.transit = True
        trial.player = NS(scene_resumes=0)
        trial.vision = Mock()
        trial.sweep = self.still

        def changed(*args, **kw):
            trial.player.scene_resumes += 1

        with (
            patch("active.session.curve_samples", return_value=[at(0)]),
            patch.object(trial, "request", changed),
        ):
            self.assertFalse(trial.validate(None))
        self.assertIsNone(trial.sweep)
        trial.vision.prepare_sweep.return_value.result.assert_not_called()

    def test_motion_of_the_print_does_not_hide_an_independent_intrusion(self):
        original = scene()
        im = shift(original, -2.4)
        mask = np.zeros(im.shape[:2], "u1")
        self.assertTrue(chest_change(original, im, mask)[1]["corrected"])
        im[77:87, 117:127] = 225
        (area, _, _), fit = chest_change(original, im, mask)
        self.assertFalse(fit["corrected"])
        self.assertGreaterEqual(area, 100)

    def test_hand_behind_arm_needs_feedback_and_sent_time_and_reentry(self):
        hand = [[65, 85, 8, 10]]
        path = [at(x) for x in np.linspace(-0.40, 0.40, 161)]
        sweep = RouteSweep(self.project, self.chest, path, False)
        sweep.times = np.linspace(0, 8, len(path))
        self.assertIsNotNone(sweep.hand_intersection(hand, at(0.29)))
        sweep.sent_time = 7
        self.assertIsNone(sweep.hand_intersection(hand, at(0.29)))
        self.assertEqual(sweep.hand_intersection(hand, at(-0.4))[0], 'measured')
        self.assertIsNotNone(sweep.hand_intersection(hand, at(1.8)))
        back = RouteSweep(self.project, self.chest, path + path[::-1], False)
        back.times = np.linspace(0, 16, 2 * len(path))
        back.sent_time = 7
        self.assertEqual(back.hand_intersection(hand, at(0.29))[0], 'planned')

    def test_measured_overlap_takes_priority_over_another_future_hand(self):
        sweep = RouteSweep(self.project, self.chest, [at(0), at(0.4)], False)
        hit = sweep.hand_intersection([[245, 85, 10, 10], [155, 85, 10, 10]], at(0))
        self.assertEqual(hit[0], "measured")


class ObserverProjection(unittest.TestCase):
    def test_static_left_cannot_mask_current_or_future_working_arm(self):
        from active.hand_stop import Guard, HandStop
        scene = SweptVolume()
        scene.setUp()
        project = scene.project
        project.links.insert(0, ("openarm_left_hand", CORNERS * .01))
        def frames(q):
            return {"openarm_body_link0": np.eye(4), "openarm_left_hand": pose(0),
                    "openarm_right_hand": pose(q[JOINTS[7]])}
        project.model = NS(frames=frames)
        def point(x):
            q = at(0)
            q[7] = x
            return q
        box = [[155, 85, 10, 10]]
        arm = point(.4)
        sweep = RouteSweep(project, scene.chest, [arm, arm], False)
        self.assertEqual(sweep.hand_intersection(box, arm)[0], "measured")
        sweep.held_observer = True
        self.assertEqual(sweep.hand_intersection(box, arm)[0], "observer")
        self.assertEqual(sweep.hand_intersection(box, point(0))[:2], ("measured", "openarm_right_hand"))
        stop = Guard("/tmp/openarm-hand-rgb-12345678")
        stop.route, stop.pose, stop.stop_only = sweep, tuple(arm), True
        with self.assertRaises(HandStop):
            stop.assess(box)
        stop.observer_still = True
        stop.assess(box)
        self.assertFalse(stop.conflict)
        stop.pose = tuple(arm + at(.006))
        with self.assertRaisesRegex(HandStop, "drifted"):
            stop.assess(box)
        stop.pose = tuple(arm)
        stop.assess([])
        with self.assertRaisesRegex(HandStop, "unresolved"):
            stop.assess([], [[0, [0, [0.] * 16], box]])
        guard = Guard("/tmp/openarm-hand-rgb-12345678")
        guard.route, guard.pose, guard.polling_transit = sweep, tuple(arm), True
        with self.assertRaises(HandStop):
            guard.assess(box)
        guard.observer_still = True
        guard.assess(box)
        self.assertTrue(guard.paused and guard.conflict)
        guard.pose = tuple(arm + at(.01))
        with self.assertRaisesRegex(HandStop, "Observer moved"):
            guard.assess([])
        moving = RouteSweep(project, scene.chest, [arm, point(0)], False)
        moving.held_observer = True
        self.assertEqual(moving.hand_intersection(box, arm)[:2], ("planned", "openarm_right_hand"))
        moving.joints[1, 0] += .01
        self.assertEqual(moving.hand_intersection(box, arm)[0], "measured")
