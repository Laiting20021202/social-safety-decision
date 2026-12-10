"""RGB-only three-packet state, fresh observer views and strict row inspection."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from scipy.spatial.transform import Rotation
from sim3d.rgb_stock import RGBStock, install


class Unseen(ValueError):
    pass


class Pose:
    def __init__(self, center, rotation):
        self.center, self.rotation = (
            np.asarray(center, float),
            np.asarray(rotation, float),
        )

    def matrix(self):
        result = np.eye(4)
        result[:3, :3], result[:3, 3] = self.rotation, self.center
        return result

    @classmethod
    def from_matrix(cls, matrix):
        return cls(matrix[:3, 3].copy(), matrix[:3, :3].copy())

    def boundary(self):
        corners = np.array(
            [
                [x, y, z]
                for x in [-0.007, 0.007]
                for y in [-0.059, 0.059]
                for z in [-0.084, 0.084]
            ]
        )
        return corners @ self.rotation.T + self.center


class Trial:
    def __init__(self):
        self.bag, self.tick = 0, 0
        self.on_shelf, self.camera_poses = [], []
        self.fixture = {
            "board_x_m": 0.5,
            "deck_z_m": 0.1,
            "chest_base_from_optical": np.eye(4),
            "left_base_from_optical": np.eye(4) * 99,
        }
        rgba = np.full((360, 640, 4), 120, np.uint8)
        camera = lambda: SimpleNamespace(
            get_rgba=lambda: rgba,
            get_intrinsics_matrix=lambda: np.array(
                [[450.0, 0, 320], [0, 450, 180], [0, 0, 1]]
            ),
        )
        self.chest, self.side = camera(), camera()
        self.ri = np.arange(7)
        self.robot = SimpleNamespace(get_joint_positions=lambda: np.zeros(16))
        self.tip = np.eye(4)
        self.arm = SimpleNamespace(fk=lambda _q: self.tip.copy())
        self.tool_from_film = Pose([0.3, 0, 0.2], np.eye(3)).matrix()
        self.predictor = self.geometry = self.standing = None
        self.nominal = ["nominal0", "nominal1", "nominal2"]

    def hold(self, seconds):
        self.tick += round(seconds * 120)

    @property
    def packets(self):
        raise AssertionError("No packet.state/GT access permitted")

    @property
    def axial_depth(self):
        raise AssertionError("No current depth access permitted")


def entry(center, released):
    return {
        "centers": [
            (np.asarray(center) + [0, 0, z]).tolist() for z in [-0.02, 0, 0.02]
        ],
        "rotations": [np.eye(3).tolist()] * 3,
        "released": released,
    }


class RGBStockTests(unittest.TestCase):
    def setup_adapter(self, *, examples=None, estimator=None):
        trial = Trial()
        stock = SimpleNamespace(avatar_pose=np.eye(4))

        def render():
            stock.avatar_pose = np.eye(4)
            stock.avatar_pose[0, 3] = 0.10 + trial.tick / 10000

        stock.wrist_render = render
        lab = SimpleNamespace(
            HZ=120,
            Target=lambda center, rotation: SimpleNamespace(
                centre=center, rotation=rotation
            ),
            StandingAudit=Mock(return_value="independent_physics_audit"),
        )
        if estimator is None:
            estimator = SimpleNamespace(
                camera_estimate=Mock(
                    side_effect=lambda _im, _k, _cam, _outline, c, r: (c, r, 12, 0.8)
                )
            )
        adapter = RGBStock(
            lab,
            trial,
            stock,
            estimator=estimator,
            examples=examples or {},
            pose_type=Pose,
            unseen_type=Unseen,
        )
        return adapter, trial, stock, lab

    def test_dynamic_fk_wrist_pose_replaces_old_fixed_camera_pose(self):
        adapter, trial, stock, _ = self.setup_adapter()
        observed = adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "hover")
        calls = adapter.estimator.camera_estimate.call_args_list
        np.testing.assert_array_equal(calls[1].args[2], stock.avatar_pose)
        self.assertNotEqual(
            calls[1].args[2][0, 3], trial.fixture["left_base_from_optical"][0, 3]
        )
        np.testing.assert_allclose(observed.center, [0.3, 0, 0.2])
        self.assertEqual(adapter.events[-1]["prior_source"], "current_encoder_fk")
        self.assertFalse(adapter.events[-1]["current_depth_used"])

    def test_read_view_has_only_rgb_and_never_reads_depth_or_packet_state(self):
        adapter, _, _, _ = self.setup_adapter()
        view = adapter.observe_cameras(settle_render=True)
        self.assertEqual(view["left_rgb"].shape, (360, 640, 3))
        self.assertNotIn("chest_depth_m", view)
        self.assertNotIn("left_depth_m", view)
        self.assertEqual(len(view["left_rgb_array_sha256"]), 64)

    def test_released_templates_reanchor_to_each_packet_not_packet_zero(self):
        examples = {
            "after_opening": [entry([8.0, 3.0, 2.0], True)],
            "after_withdrawal": [entry([8.01, 3.02, 2.03], True)],
        }
        adapter, trial, _, _ = self.setup_adapter(examples=examples)
        for bag in range(3):
            trial.bag = bag
            adapter._sync_bag()
            self.assertIsNone(adapter.release_anchor)
            self.assertEqual(adapter.count, {})
            self.assertFalse(adapter.released)
            center = np.array([0.35 - 0.025 * bag, -0.1, 0.2])
            adapter.released = True
            adapter.release_anchor = Pose(center, np.eye(3))
            predicted = adapter._template_prior("after_withdrawal")
            np.testing.assert_allclose(predicted.center, center + [0.01, 0.02, 0.03])
            adapter.count["after_withdrawal"] = 5
            adapter.last_seen = predicted

    def test_held_template_is_relative_to_current_tcp(self):
        adapter, trial, _, _ = self.setup_adapter(
            examples={"hover": [entry([0.01, 0.02, 0.03], False)]}
        )
        adapter._sync_bag()
        trial.tip[:3, 3] = [0.2, 0.3, 0.4]
        prior = adapter._template_prior("hover")
        np.testing.assert_allclose(prior.center, [0.21, 0.32, 0.43])

    def test_failed_detection_requests_checked_left_view_then_retries(self):
        adapter, _trial, stock, _ = self.setup_adapter()
        stock.calls = []

        def request(prior, phase, attempt, loaded):
            stock.calls.append((prior, phase, attempt, loaded))
            stock.visible = True
            return True

        stock.request_rgb_view = request
        stock.visible = False
        adapter.estimator.camera_estimate = Mock(
            side_effect=lambda _im, _k, _cam, _outline, c, r: (
                (c, r, 14, 0.5) if stock.visible else None
            )
        )
        result = adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "hover")
        self.assertEqual(len(stock.calls), 1)
        self.assertEqual(stock.calls[0][1:], ("hover", 1, True))
        self.assertEqual(adapter.events[-1]["attempt"], 1)
        self.assertGreater(adapter.events[-1]["tick"], adapter.events[-2]["tick"])
        np.testing.assert_allclose(result.center, [0.3, 0, 0.2])

    def test_occluded_held_print_reacquires_from_tool_memory_before_moving(self):
        adapter, trial, stock, _ = self.setup_adapter()
        pose = Pose([.30, 0, .2], np.eye(3))
        adapter.locate_film(pose, "hover")
        tick = trial.tick
        trial.tip[1, 3] += .009
        trial.tool_from_film[1, 3] = -.007
        stock.request_rgb_view = Mock(return_value=False)
        def measure(_image, _k, _cam, _outline, c, r):
            if trial.tick - tick > 20 and abs(c[1] - .009) < 1e-6:
                return c, r, 15, .4
        adapter.estimator.camera_estimate = Mock(side_effect=measure)
        actual = adapter.locate_film(pose, "after_seating")
        self.assertAlmostEqual(actual.center[1], .009)
        self.assertEqual(adapter.events[-1]["prior_source"], "last_held_rgb_fk")
        self.assertEqual(adapter.events[-2]["recovery"], "stationary_reobserve")
        stock.request_rgb_view.assert_not_called()
        trial.tick += 121
        with self.assertRaises(Unseen):
            adapter.locate_film(pose, "after_seating")

    def test_unseen_row_never_appends_or_succeeds_from_template(self):
        adapter, trial, stock, _ = self.setup_adapter()
        adapter._sync_bag()
        adapter.released = True
        stock.request_rgb_view = Mock(return_value=True)
        adapter.estimator.camera_estimate = Mock(return_value=None)
        with self.assertRaisesRegex(Unseen, "row_inspection"):
            trial.on_shelf.append(
                adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "row_inspection")
            )
        self.assertEqual(trial.on_shelf, [])
        self.assertEqual(stock.request_rgb_view.call_count, 2)
        self.assertTrue(
            all(not call.args[3] for call in stock.request_rgb_view.call_args_list)
        )
        self.assertTrue(all(not r["usable"] for r in adapter.events if "usable" in r))

    def test_blind_after_lift_keeps_shelf_view_without_claiming_measurement(self):
        adapter, trial, stock, _ = self.setup_adapter()
        stock.ensure_rgb_view = Mock()
        stock.request_rgb_view = Mock(return_value=True)
        adapter.estimator.camera_estimate = Mock(return_value=None)
        trial.film_measured_in_grip = False
        prior = Pose([0.3, 0, 0.2], np.eye(3))
        trial.last_film = prior
        with self.assertRaisesRegex(Unseen, "after_lift.*retained shelf view"):
            adapter.locate_film(prior, "after_lift")
        stock.ensure_rgb_view.assert_not_called()
        stock.request_rgb_view.assert_not_called()
        self.assertEqual(adapter.estimator.camera_estimate.call_count, 2)
        self.assertEqual(len(trial.camera_poses), 1)
        self.assertFalse(trial.camera_poses[0]["usable"])
        self.assertFalse(trial.film_measured_in_grip)
        self.assertIs(trial.last_film, prior)
        self.assertIsNone(adapter.last_seen)
        # Blind feed handling cannot bypass the fresh hover observation.
        with self.assertRaisesRegex(Unseen, "hover"):
            adapter.locate_film(prior, "hover")
        self.assertEqual(stock.request_rgb_view.call_count, 2)

    def test_measured_after_lift_uses_retained_view_without_search(self):
        adapter, trial, stock, _ = self.setup_adapter()
        adapter._sync_bag()
        stock.loaded = True
        stock.ensure_rgb_view = Mock()
        stock.request_rgb_view = Mock()
        observed = adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "after_lift")
        self.assertTrue(adapter.events[-1]["usable"])
        self.assertTrue(trial.film_measured_in_grip)
        self.assertTrue(stock.loaded)
        self.assertIs(trial.last_film, observed)
        stock.ensure_rgb_view.assert_not_called()
        stock.request_rgb_view.assert_not_called()

    def test_unsynchronized_loaded_bag_is_rejected_without_detaching(self):
        adapter, _trial, stock, _ = self.setup_adapter()
        stock.loaded = True
        with self.assertRaisesRegex(ValueError, "synchronized before grasping"):
            adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "after_lift")
        self.assertTrue(stock.loaded)
        self.assertIsNone(adapter.bag)
        self.assertEqual(adapter.events, [])
        adapter.estimator.camera_estimate.assert_not_called()

    def test_caller_sync_before_grasp_preserves_loaded_after_lift(self):
        adapter, trial, stock, _ = self.setup_adapter()
        for bag in range(3):
            trial.bag = bag
            adapter._sync_bag()  # Stock's approach entry, before closing.
            self.assertFalse(stock.loaded)
            stock.loaded = True  # The later lift phase owns this transition.
            adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "after_lift")
            self.assertTrue(stock.loaded)
            adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "after_opening")
            self.assertFalse(stock.loaded)

    def test_release_needs_backing_after_native_bracing_not_only_deck(self):
        adapter, trial, _, _ = self.setup_adapter()
        pose = Pose([0.484, 0, 0.184], np.eye(3))
        trial.tool_from_film = pose.matrix()
        adapter.locate_film(pose, "before_bracing")
        self.assertFalse(adapter.events[-1]["placement_support"]["release_blocked"])
        with self.assertRaisesRegex(ValueError, "RGB release backing unconfirmed"):
            adapter.locate_film(pose, "verify_bottom")
        report = adapter.events[-1]["placement_support"]
        self.assertTrue(report["native_bottom_ready"])
        self.assertTrue(report["release_blocked"])
        self.assertFalse(report["contact_claim"])
        self.assertFalse(adapter.released)
        self.assertTrue(adapter.events[-1]["usable"])
        self.assertAlmostEqual(report["backing_gap_m"], 0.009)

    def test_native_bottom_correction_can_run_before_release_backing_gate(self):
        adapter, trial, _, _ = self.setup_adapter()
        pose = Pose([0.484, 0, 0.199], np.eye(3))
        trial.tool_from_film = pose.matrix()
        adapter.locate_film(pose, "verify_bottom")
        report = adapter.events[-1]["placement_support"]
        self.assertFalse(report["native_bottom_ready"])
        self.assertFalse(report["backing_ready"])
        self.assertFalse(report["release_blocked"])

    def test_repair_backing_reports_fresh_gap_but_cannot_bypass_release_gate(self):
        adapter, trial, stock, _ = self.setup_adapter()
        adapter._sync_bag()
        stock.loaded = True
        pose = Pose([0.4885, 0, 0.184], np.eye(3))
        trial.tool_from_film = pose.matrix()
        adapter.locate_film(pose, "repair_backing")
        report = adapter.events[-1]["placement_support"]
        self.assertAlmostEqual(report["backing_gap_m"], 0.0045)
        self.assertFalse(report["backing_ready"])
        self.assertTrue(stock.loaded)
        self.assertFalse(adapter.released)
        self.assertEqual(adapter.last_held_fit["source_tick"], trial.tick)
        with self.assertRaisesRegex(ValueError, "RGB release backing unconfirmed"):
            adapter.locate_film(pose, "verify_bottom")

    def test_supported_current_rgb_pose_can_continue_native_release(self):
        adapter, trial, _, _ = self.setup_adapter()
        pose = Pose([0.494, 0, 0.184], np.eye(3))
        trial.tool_from_film = pose.matrix()
        adapter.locate_film(pose, "verify_bottom")
        report = adapter.events[-1]["placement_support"]
        self.assertTrue(report["native_bottom_ready"])
        self.assertTrue(report["backing_ready"])
        self.assertFalse(report["release_blocked"])
        self.assertFalse(adapter.released)

    def test_release_detaches_before_any_reobservation_or_background_probe(self):
        adapter, trial, stock, _ = self.setup_adapter()
        adapter._sync_bag()
        stock.loaded = True
        pose = Pose([0.3, 0, 0.2], np.eye(3))
        adapter.locate_film(pose, "before_bracing")
        self.assertTrue(stock.loaded)
        self.assertEqual(adapter.world_objects(), [])
        probes = []
        hold = trial.hold

        def probe_hold(seconds):
            probes.append(stock.loaded)
            hold(seconds)

        trial.hold = probe_hold
        stock.ensure_rgb_view = Mock(
            side_effect=lambda *_args: probes.append(stock.loaded)
        )
        adapter.locate_film(pose, "after_opening")
        adapter.locate_film(pose, "after_withdrawal")
        self.assertTrue(probes)
        self.assertFalse(any(probes))
        self.assertFalse(stock.loaded)
        self.assertTrue(adapter.released)
        self.assertEqual(len(adapter.world_objects()), 1)

    def test_failed_release_measurement_detaches_but_creates_no_object(self):
        adapter, trial, stock, _ = self.setup_adapter()
        adapter._sync_bag()
        stock.loaded = True
        adapter.estimator.camera_estimate = Mock(return_value=None)
        stock.request_rgb_view = Mock(return_value=True)
        with self.assertRaises(Unseen):
            adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "after_opening")
        self.assertFalse(stock.loaded)
        self.assertEqual(adapter.world_objects(), [])
        self.assertTrue(
            all(not call.args[3] for call in stock.request_rgb_view.call_args_list)
        )
        self.assertFalse(any(event["usable"] for event in trial.camera_poses))

    def test_only_successful_released_fit_refreshes_known_world_pose(self):
        adapter, trial, _, _ = self.setup_adapter()
        pose = Pose([0.3, 0, 0.2], np.eye(3))
        adapter.locate_film(pose, "after_opening")
        first = adapter.world_objects()[0]
        self.assertEqual(first["id"], "pouch_1")
        self.assertEqual(first["source_kind"], "dual_rgb_print")
        self.assertEqual(first["source_tick"], trial.tick)
        self.assertEqual(
            first["source_rgb_array_sha256"], adapter.events[-1]["rgb_array_sha256"]
        )
        adapter.estimator.camera_estimate = Mock(return_value=None)
        with self.assertRaises(Unseen):
            adapter.locate_film(pose, "after_withdrawal")
        self.assertEqual(adapter.world_objects(), [first])
        moved = Pose([0.31, 0.01, 0.205], np.eye(3))
        adapter.estimator.camera_estimate = Mock(
            return_value=(moved.center, moved.rotation, 15, 0.5)
        )
        adapter.locate_film(moved, "after_straightening")
        revised = adapter.world_objects()[0]
        self.assertGreater(revised["source_tick"], first["source_tick"])
        np.testing.assert_allclose(revised["pose"], moved.matrix())
        # A consumer cannot mutate the next map's ownership through this list.
        revised["pose"][0][3] = 99
        self.assertNotEqual(adapter.world_objects()[0]["pose"][0][3], 99)

    def test_three_packet_records_survive_new_bag_reset_with_distinct_ids(self):
        adapter, trial, stock, _ = self.setup_adapter()
        for bag in range(3):
            trial.bag = bag
            stock.loaded = True
            adapter._sync_bag()
            self.assertFalse(stock.loaded)
            self.assertEqual(len(adapter.world_objects()), bag)
            pose = Pose([0.34 - 0.025 * bag, -0.1, 0.2], np.eye(3))
            adapter.locate_film(pose, "after_opening")
            adapter.locate_film(pose, "row_inspection")
        objects = adapter.world_objects()
        self.assertEqual(
            [obj["id"] for obj in objects], ["pouch_1", "pouch_2", "pouch_3"]
        )
        np.testing.assert_allclose(
            [obj["pose"][0][3] for obj in objects], [0.34, 0.315, 0.29]
        )
        self.assertTrue(all(obj["half"] == [0.020, 0.075, 0.100] for obj in objects))

    def test_detach_prior_uses_source_rgb_and_exposure_fk_before_observation(self):
        adapter, trial, stock, _ = self.setup_adapter()
        adapter._sync_bag()
        stock.loaded = True
        source_tip = np.eye(4)
        source_tip[:3, :3] = Rotation.from_euler("z", 25, degrees=True).as_matrix()
        source_tip[:3, 3] = [0.1, -0.2, 0.3]
        trial.tip = source_tip.copy()
        film = Pose([0.3, -0.1, 0.2], np.eye(3))
        adapter.estimator.camera_estimate = Mock(
            return_value=(film.center, film.rotation, 15, 0.5)
        )
        adapter.locate_film(film, "before_bracing")
        source_tick = trial.tick
        source_hashes = adapter.events[-1]["rgb_array_sha256"]
        np.testing.assert_allclose(
            adapter.last_held_fit["source_tool_pose"], source_tip
        )
        delta = np.eye(4)
        delta[:3, :3] = Rotation.from_euler("y", 7, degrees=True).as_matrix()
        delta[:3, 3] = [0.006, -0.002, 0.003]
        trial.tip = delta @ source_tip
        trial.hold(1.4)
        detach_tick = trial.tick
        trial.tool_from_film = None  # Pinned surface clears this before calling us.
        adapter.estimator.camera_estimate = Mock(return_value=None)
        seen = []
        stock.ensure_rgb_view = Mock(
            side_effect=lambda *_args: seen.append(adapter.world_objects()[0])
        )
        with self.assertRaises(Unseen):
            adapter.locate_film(film, "after_opening")
        self.assertFalse(stock.loaded)
        self.assertTrue(seen)
        obj = adapter.world_objects()[0]
        self.assertEqual(obj["source_kind"], "released_fk_prior")
        self.assertEqual(obj["source_tick"], source_tick)
        self.assertEqual(obj["pose_tick"], detach_tick)
        self.assertEqual(obj["source_rgb_array_sha256"], source_hashes)
        np.testing.assert_allclose(obj["pose"], delta @ film.matrix(), atol=1e-12)
        np.testing.assert_allclose(obj["source_rgb_pose"], film.matrix())
        np.testing.assert_allclose(obj["source_tool_pose"], source_tip)
        np.testing.assert_allclose(obj["release_tool_pose"], trial.tip)
        self.assertTrue(all(x["source_kind"] == "released_fk_prior" for x in seen))
        self.assertFalse(adapter.events[-1]["usable"])
        # A detached object must not follow a later hand motion or failed fit.
        trial.tip[:3, 3] += [0.1, 0, 0]
        with self.assertRaises(Unseen):
            adapter.locate_film(film, "after_opening")
        self.assertEqual(adapter.world_objects()[0], obj)
        with self.assertRaises(Unseen):
            adapter.locate_film(film, "row_inspection")
        self.assertEqual(trial.on_shelf, [])

    def test_successful_release_rgb_replaces_prediction_and_its_provenance(self):
        adapter, trial, stock, _ = self.setup_adapter()
        adapter._sync_bag()
        stock.loaded = True
        film = Pose([0.3, 0, 0.2], np.eye(3))
        adapter.locate_film(film, "before_bracing")
        prior_tick = trial.tick
        observed_during_search = []
        stock.ensure_rgb_view = Mock(
            side_effect=lambda *_args: observed_during_search.extend(
                adapter.world_objects()
            )
        )
        result = adapter.locate_film(film, "after_opening")
        self.assertEqual(observed_during_search[0]["source_kind"], "released_fk_prior")
        obj = adapter.world_objects()[0]
        self.assertEqual(obj["source_kind"], "dual_rgb_print")
        self.assertGreater(obj["source_tick"], prior_tick)
        self.assertNotIn("release_tool_pose", obj)
        self.assertNotIn("pose_tick", obj)
        np.testing.assert_allclose(obj["pose"], result.matrix())

    def test_old_bag_visual_provenance_cannot_create_new_bag_prediction(self):
        adapter, trial, _, _ = self.setup_adapter()
        film = Pose([0.3, 0, 0.2], np.eye(3))
        adapter.locate_film(film, "before_bracing")
        adapter.locate_film(film, "after_opening")
        previous = adapter.world_objects()
        trial.bag = 1
        adapter._sync_bag()
        self.assertIsNone(adapter.last_held_fit)
        adapter.estimator.camera_estimate = Mock(return_value=None)
        with self.assertRaises(Unseen):
            adapter.locate_film(film, "after_opening")
        self.assertEqual(adapter.world_objects(), previous)
        self.assertTrue(
            any(
                x.get("event") == "detach_unknown" and x["bag"] == 2
                for x in adapter.events
            )
        )

    def test_previous_measured_packet_is_support_but_not_current_detection(self):
        adapter, trial, _, _ = self.setup_adapter()
        previous = Pose([0.4, 0, 0.2], np.eye(3))
        trial.on_shelf = [previous]
        normal, offset, source = adapter.support()
        self.assertEqual(source, "previous_rgb_pose")
        self.assertAlmostEqual(offset, 0.393)
        np.testing.assert_allclose(normal, [1, 0, 0])
        adapter.estimator.camera_estimate = Mock(
            return_value=(previous.center, previous.rotation, 20, 0.3)
        )
        with self.assertRaises(Unseen):
            adapter.locate_film(Pose([0.37, 0, 0.2], np.eye(3)), "hover")

    def test_conflicting_camera_estimates_do_not_pass_inspection(self):
        adapter, trial, _, _ = self.setup_adapter()
        adapter.estimator.camera_estimate = Mock(
            side_effect=lambda _im, _k, cam, _outline, c, r: (
                c + [0, 0.03 if cam[0, 3] else 0, 0],
                r,
                15,
                0.5,
            )
        )
        with self.assertRaises(Unseen):
            adapter.locate_film(Pose([0.3, 0, 0.2], np.eye(3)), "hover")
        self.assertFalse(trial.camera_poses[-1]["usable"])

    def test_install_enables_visual_trial_branches_and_registered_feed(self):
        adapter, trial, stock, lab = self.setup_adapter()
        with tempfile.TemporaryDirectory() as folder:
            lab.grip_dir = Path(folder)
            (lab.grip_dir / "taught-route.json").write_text(
                json.dumps(
                    {
                        "packets": [
                            {
                                "feed_center_m": [0.1, 0.2, 0.3],
                                "feed_rotation": np.eye(3).tolist(),
                            }
                        ]
                    }
                )
            )
            installed = install(
                lab,
                trial,
                stock,
                estimator=adapter.estimator,
                examples={},
                pose_type=Pose,
                unseen_type=Unseen,
            )
        self.assertIs(trial.film_observer, installed)
        self.assertIs(trial.src, trial.nominal)
        self.assertTrue(trial.rgb_only_visual)
        self.assertEqual(trial.on_shelf, [])
        self.assertEqual(trial.standing, "independent_physics_audit")
        np.testing.assert_allclose(trial.feed_mark.centre, [0.1, 0.2, 0.3])
        self.assertEqual(trial.locate_film, installed.locate_film)
        self.assertEqual(installed.bag, trial.bag)
        self.assertFalse(stock.loaded)
        with self.assertRaisesRegex(Unseen, "RGB-D"):
            installed.measure({}, None, None)

    def test_legacy_rgbd_predictor_cannot_be_silently_reused(self):
        _, trial, stock, lab = self.setup_adapter()
        trial.predictor = object()
        with self.assertRaisesRegex(ValueError, "legacy RGB-D"):
            install(lab, trial, stock)


class FacingInspectionTest(unittest.TestCase):
    def inspect(self, fits):
        from sim3d.film import Film

        film = Film.__new__(Film)
        film.inspected = None
        film.t = SimpleNamespace(tick=1, fixture={"board_x_m": .42, "deck_z_m": .12})
        film.np = np
        film.count, film.examples, film.inspections = {}, {}, []
        film.teach, film.released = False, True
        film.last_released = np.zeros((8, 3)), np.zeros(3), np.eye(3)
        film.semantic_observer = Mock(side_effect=fits)
        self.rise = np.arange(21).reshape(3, 7)
        return film, film.inspect_unloaded(self.rise)

    def test_open_fingers_follow_release_without_moving_row_goal(self):
        rotation = Rotation.from_euler("z", -20, degrees=True).as_matrix()
        for fit, expected in [(None, -.145), ({"center_m": [.33, -.13, .21],
                "rotation": rotation}, -.13 - .025 * rotation[1, 0]),
                ({"center_m": [.33, -.121, .21], "rotation": rotation}, -.120)]:
            film, _ = self.inspect([fit])
            film.print = None
            target, measure = film.register_stroke(-.145)
            measure("after_withdrawal")
            goal = np.array([.3, target, .16])
            self.assertAlmostEqual(goal[1], expected)
            measure("after_lower_seam")
            self.assertAlmostEqual(float(target), -.145)
            self.assertAlmostEqual(goal[1], expected)

    def test_fresh_view_avoids_extra_motion(self):
        film, steps = self.inspect([{"center_m": [.32, -.14, .21], "rotation": np.eye(3)}])
        self.assertEqual(list(steps), [])
        np.testing.assert_allclose(film("after_squaring")[1], [.32, -.14, .21])
        self.assertEqual(film.semantic_observer.call_count, 1)

    def test_revisit_reuses_connected_path_and_returns_new_measurement(self):
        film, steps = self.inspect([None, {"center_m": [.33, -.13, .21], "rotation": np.eye(3)}])
        down, up = list(steps)
        np.testing.assert_array_equal(down[1], self.rise[::-1])
        np.testing.assert_array_equal(up[1], self.rise)
        np.testing.assert_allclose(film("after_squaring")[1], [.33, -.13, .21])
        self.assertIsNone(film.inspected)
        self.assertEqual(film.semantic_observer.call_count, 2)

    def test_no_blind_press_if_both_views_fail(self):
        film, steps = self.inspect([None, None])
        self.assertEqual(next(steps)[0], "reveal_print")
        with self.assertRaisesRegex(RuntimeError, "not localized"):
            next(steps)
        self.assertIsNone(film.inspected)


if __name__ == "__main__":
    unittest.main()
