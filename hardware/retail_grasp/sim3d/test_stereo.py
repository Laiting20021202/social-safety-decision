"""Sparse stereo geometry, calibration and source binding without a GPU."""

import hashlib
import io
import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sim3d.semantic import SemanticError
from sim3d.stereo import (
    BACKBONE_SHA,
    NATIVE_HW,
    StereoError,
    StereoPair,
    calibration,
    dense_metadata,
    native_image_shape,
    native_to_raw,
    resize_intrinsics,
    triangulate,
    validate_dense,
    validate_pair,
)


def project(xyz, K, pose):
    optical = (xyz - pose[:3, 3]) @ pose[:3, :3]
    projected = optical @ K.T
    return projected[:, :2] / projected[:, 2:]


def scene():
    K0 = np.array([[400.0, 0, 256], [0, 405, 144], [0, 0, 1]])
    K1 = np.array([[420.0, 0, 250], [0, 415, 149], [0, 0, 1]])
    T0 = np.eye(4)
    T0[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.0, 0.23]))[0]
    T0[:3, 3] = [0.2, -0.1, 0.3]
    relative = np.eye(4)
    relative[:3, :3] = cv2.Rodrigues(np.array([0.0, 0.08, 0.0]))[0]
    relative[0, 3] = 0.1
    T1 = T0 @ relative
    xyz0 = np.array([[0.03, 0, 0.6], [0.10, 0.03, 0.8], [0.04, -0.03, 0.45]])
    xyz = xyz0 @ T0[:3, :3].T + T0[:3, 3]
    return xyz, K0, K1, T0, T1


def packets():
    buffer = io.BytesIO()
    Image.new("RGB", (640, 360), (60, 90, 120)).save(buffer, format="JPEG")
    data = buffer.getvalue()
    _, K0, K1, T0, T1 = scene()
    return [
        {
            "camera_id": name,
            "stamp_ns": 1_000_000_000 + i * 30_000_000,
            "rgb_sha256": hashlib.sha256(data).hexdigest(),
            "jpeg": data,
            "K": K,
            "base_from_optical": T,
        }
        for i, (name, K, T) in enumerate((("chest", K0, T0), ("wrist", K1, T1)))
    ]


def failed_worker(mode="failure"):
    module = Path(__file__).with_name("stereo.py")
    ready = {
        "op": "ready",
        "backbone_sha256": BACKBONE_SHA,
        "module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
        "native_hw": list(NATIVE_HW),
    }
    code = f"""
import json,sys
print({json.dumps(ready)!r},flush=True)
for line in sys.stdin:
 r=json.loads(line)
 if r['op']=='shutdown': break
 views=[{{k:v[k] for k in ('camera_id','stamp_ns','rgb_sha256','calibration_sha256')}} for v in r['views']]
 if {mode!r}=='sha':views[0]['rgb_sha256']='0'*64
 if {mode!r}=='stamp':views[1]['stamp_ns']+=1
 if {mode!r}=='calibration':views[0]['calibration_sha256']='0'*64
 print(json.dumps(dict(op='result',request_id=r['request_id'],views=views,processed=False,failure='descriptor model unavailable',worker_traceback='test worker traceback')),flush=True)
"""
    return [sys.executable, "-u", "-c", code]


class StereoTests(unittest.TestCase):
    def test_dpt_shape_metadata_is_fresh_cpu_array_from_actual_image_dimensions(self):
        first = native_image_shape((2, 3, 288, 512))
        self.assertEqual(first.dtype, np.int32)
        np.testing.assert_array_equal(first, [[288, 512]])
        first[:] = 0
        np.testing.assert_array_equal(
            native_image_shape((2, 3, 288, 512)), [[288, 512]]
        )
        for wrong in ((2, 3, 0, 0), (2, 3, 360, 640), (1, 3, 288, 512)):
            with self.assertRaisesRegex(StereoError, "dimensions"):
                native_image_shape(wrong)

    def dense_fixture(self):
        uv = np.stack(
            np.meshgrid(np.arange(NATIVE_HW[1]), np.arange(NATIVE_HW[0])), axis=-1
        )
        arrays = {
            "dense_pointmaps": np.zeros((2, *NATIVE_HW, 3), np.float32),
            "dense_conf": np.full((2, *NATIVE_HW), 0.01, np.float32),
            "dense_desc_conf": np.full((2, *NATIVE_HW), 1000.0, np.float32),
            "dense_pixel_uv": native_to_raw(uv).astype(np.float32),
        }
        views = [{"camera_id": "chest"}, {"camera_id": "wrist"}]
        return arrays, dense_metadata(views), views

    def test_dense_heads_both_use_first_camera_frame_without_metric_claim(self):
        arrays, metadata, views = self.dense_fixture()
        original = arrays["dense_desc_conf"].copy()
        validate_dense(arrays, metadata, views)
        self.assertEqual(metadata["point_frame_camera_id"], "chest")
        self.assertEqual(metadata["grid_camera_ids"], ["chest", "wrist"])
        self.assertEqual(metadata["pointmap_fields"][1], "pred2.pts3d_in_other_view")
        self.assertFalse(metadata["metric_scale_verified"])
        self.assertIsNone(metadata["confidence_threshold_applied"])
        np.testing.assert_array_equal(arrays["dense_desc_conf"], original)

    def test_dense_camera_or_metric_scale_relabelling_is_rejected(self):
        for key, wrong in [
            ("point_frame_camera_id", "wrist"),
            ("metric_scale_verified", True),
        ]:
            arrays, metadata, views = self.dense_fixture()
            metadata[key] = wrong
            with self.assertRaisesRegex(StereoError, "metadata"):
                validate_dense(arrays, metadata, views)

    def test_dense_raw_pixel_grid_and_full_native_shape_are_checked(self):
        arrays, metadata, views = self.dense_fixture()
        arrays["dense_pixel_uv"][0, 0, 0] += 1
        with self.assertRaisesRegex(StereoError, "original RGB"):
            validate_dense(arrays, metadata, views)
        arrays, metadata, views = self.dense_fixture()
        arrays["dense_pointmaps"] = arrays["dense_pointmaps"][:, ::2]
        with self.assertRaisesRegex(StereoError, "native dense"):
            validate_dense(arrays, metadata, views)

    def test_general_intrinsics_and_rotated_metric_extrinsics(self):
        xyz, K0, K1, T0, T1 = scene()
        result = triangulate(project(xyz, K0, T0), project(xyz, K1, T1), K0, K1, T0, T1)
        self.assertTrue(result["keep"].all())
        np.testing.assert_allclose(result["xyz_base"], xyz, atol=1e-10)
        self.assertLess(result["reprojection_px"].max(), 1e-10)
        self.assertLess(result["epipolar_px"].max(), 1e-10)

    def test_swapping_cameras_preserves_metric_world_points(self):
        xyz, K0, K1, T0, T1 = scene()
        result = triangulate(project(xyz, K1, T1), project(xyz, K0, T0), K1, K0, T1, T0)
        np.testing.assert_allclose(result["xyz_base"], xyz, atol=1e-10)

    def test_half_pixel_resize_preserves_ray_and_original_mask_coordinates(self):
        xyz, K, _, T, _ = scene()
        raw = project(xyz, K, T)
        native = project(xyz, resize_intrinsics(K), T)
        np.testing.assert_allclose(native, (raw + 0.5) * 0.8 - 0.5, atol=1e-12)
        np.testing.assert_allclose(native_to_raw(native), raw, atol=1e-12)

    def test_baseline_sign_mismatch_produces_rejected_negative_depth(self):
        K = np.array([[400.0, 0, 256], [0, 400, 144], [0, 0, 1]])
        T0, T1 = np.eye(4), np.eye(4)
        T1[0, 3] = 0.1
        xyz = np.array([[0.0, 0.0, 0.5]])
        a, b = project(xyz, K, T0), project(xyz, K, T1)
        T1[0, 3] = -0.1
        result = triangulate(a, b, K, K, T0, T1)
        self.assertFalse(result["keep"].any())
        self.assertTrue((result["depth_m"] < 0).all())

    def test_epipolar_outlier_is_not_accepted(self):
        xyz, K0, K1, T0, T1 = scene()
        a, b = project(xyz, K0, T0), project(xyz, K1, T1)
        b[0, 1] += 12
        result = triangulate(a, b, K0, K1, T0, T1)
        self.assertFalse(result["keep"][0])
        self.assertTrue(result["keep"][1:].all())

    def test_small_ray_angle_and_out_of_range_depth_are_rejected(self):
        K = np.array([[400.0, 0, 256], [0, 400, 144], [0, 0, 1]])
        T0, T1 = np.eye(4), np.eye(4)
        T1[0, 3] = 0.03
        xyz = np.array([[0, 0, 1.4], [0, 0, 1.6], [0, 0, -0.5]])
        result = triangulate(project(xyz, K, T0), project(xyz, K, T1), K, K, T0, T1)
        self.assertFalse(result["keep"].any())
        self.assertLess(result["ray_angle_deg"][0], 2)

    def test_border_and_nonfinite_correspondences_cannot_be_accepted(self):
        xyz, K0, K1, T0, T1 = scene()
        a, b = project(xyz, K0, T0), project(xyz, K1, T1)
        a[0] = [2, 50]
        a[1] = [np.nan, 100]
        result = triangulate(a, b, K0, K1, T0, T1)
        np.testing.assert_array_equal(result["keep"], [False, False, True])

    def test_empty_matches_have_no_invented_points(self):
        _, K0, K1, T0, T1 = scene()
        result = triangulate(np.empty((0, 2)), np.empty((0, 2)), K0, K1, T0, T1)
        self.assertEqual(result["xyz_base"].shape, (0, 3))
        self.assertEqual(result["keep"].dtype, bool)

    def test_stalled_camera_exposure_is_rejected_at_40ms(self):
        frames = packets()
        frames[1]["stamp_ns"] = frames[0]["stamp_ns"] + 40_000_000
        validate_pair(frames)
        frames[1]["stamp_ns"] += 1
        with self.assertRaisesRegex(StereoError, "skew"):
            validate_pair(frames)

    def test_small_baseline_and_reflected_extrinsics_are_rejected(self):
        frames = packets()
        frames[1]["base_from_optical"] = frames[0]["base_from_optical"].copy()
        frames[1]["base_from_optical"][0, 3] += 0.029
        with self.assertRaisesRegex(StereoError, "baseline"):
            validate_pair(frames)
        T = np.eye(4)
        T[0, 0] = -1
        with self.assertRaisesRegex(StereoError, "rigid"):
            calibration(np.eye(3), T)

    def test_dead_camera_empty_image_and_wrong_source_sha_are_rejected(self):
        for mode in ("empty", "sha"):
            frames = packets()
            frames[1]["jpeg" if mode == "empty" else "rgb_sha256"] = (
                b"" if mode == "empty" else "0" * 64
            )
            with self.assertRaises(SemanticError):
                validate_pair(frames)

    def test_invalid_camera_intrinsics_cannot_yield_a_metric_map(self):
        for bad in (np.zeros((3, 3)), np.diag([-400, 400, 1]), np.full((3, 3), np.nan)):
            with self.assertRaisesRegex(StereoError, "intrinsics"):
                calibration(bad, np.eye(4))

    def test_failure_keeps_unknown_and_terminates_private_process(self):
        with StereoPair(worker_command=failed_worker()) as worker:
            result = worker.infer(packets())
            process = worker._process
            self.assertFalse(result["processed"])
            self.assertEqual(result["worker_traceback"], "test worker traceback")
            self.assertIsNone(result["xyz_base"])
            self.assertFalse(result["clearance_claim"])
        self.assertIsNotNone(process.poll())

    def test_echoed_source_calibration_or_stamp_mismatch_is_rejected(self):
        for mode in ("sha", "stamp", "calibration"):
            with self.subTest(mode=mode):
                worker = StereoPair(worker_command=failed_worker(mode))
                with self.assertRaisesRegex(StereoError, "mismatch"):
                    worker.infer(packets())
                self.assertTrue(worker._closed)
                self.assertIsNotNone(worker._process.poll())


if __name__ == "__main__":
    unittest.main()
