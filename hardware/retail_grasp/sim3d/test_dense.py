"""CPU contracts for native depth, source binding and owned worker cleanup."""

import hashlib
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from sim3d.dense import (
    CHECKPOINT_SHA,
    HF_REVISION,
    NATIVE_HW,
    SOURCE_COMMIT,
    SOURCE_TREE_SHA,
    DenseError,
    DensePair,
    metadata,
    pixel_mapping,
    processed_intrinsics,
    validate_output,
)
from sim3d.semantic import SemanticError
from sim3d.stereo import validate_pair


def packets():
    stream = io.BytesIO()
    Image.new("RGB", (640, 360), (10, 30, 50)).save(stream, format="JPEG")
    jpeg = stream.getvalue()
    frames = []
    for index, camera in enumerate(("chest", "wrist")):
        pose = np.eye(4)
        pose[:3, 3] = [index * 0.15, 0.1, 0.2]
        frames.append(
            {
                "camera_id": camera,
                "stamp_ns": 1_000_000_000 + index * 30_000_000,
                "rgb_sha256": hashlib.sha256(jpeg).hexdigest(),
                "jpeg": jpeg,
                "K": np.array(
                    [[454.4 + index, 0, 319.5], [0, 455.2, 179.5], [0, 0, 1]]
                ),
                "base_from_optical": pose,
            }
        )
    return frames


def arrays(frames):
    return {
        "depth": np.full((2, *NATIVE_HW), 0.7, np.float32),
        "conf": np.full((2, *NATIVE_HW), 4.3, np.float32),
        "processed_K": np.stack([processed_intrinsics(f["K"]) for f in frames]),
        "processed_world_to_camera": np.stack(
            [np.linalg.inv(f["base_from_optical"]) for f in frames]
        ).astype(np.float32),
        "predicted_K": np.repeat(np.eye(3)[None], 2, axis=0),
        "predicted_world_to_camera": np.repeat(np.eye(4)[None, :3], 2, axis=0),
        "processed_to_original": pixel_mapping(),
    }


def fake_worker(mode="failure"):
    module = Path(__file__).with_name("dense.py")
    ready = {
        "op": "ready",
        "checkpoint_sha256": CHECKPOINT_SHA,
        "source_commit": SOURCE_COMMIT,
        "source_tree_sha256": SOURCE_TREE_SHA,
        "hf_revision": HF_REVISION,
        "module_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
        "native_hw": list(NATIVE_HW),
        "clearance_claim": False,
    }
    if mode == "handshake":
        ready["source_tree_sha256"] = "0" * 64
    code = f"""
import sys,json,base64,io,numpy as np
sys.path.insert(0,{str(module.parent.parent)!r})
from sim3d.test_dense import arrays
from sim3d.dense import metadata
print({json.dumps(ready)!r},flush=True)
for line in sys.stdin:
 r=json.loads(line)
 if r['op']=='shutdown':break
 views=[{{k:v[k] for k in ('camera_id','stamp_ns','rgb_sha256','calibration_sha256')}} for v in r['views']]
 if {mode!r}=='sha':views[0]['rgb_sha256']='0'*64
 if {mode!r}=='stamp':views[1]['stamp_ns']+=1
 if {mode!r}=='calibration':views[0]['calibration_sha256']='0'*64
 result=dict(op='result',request_id=r['request_id'],views=views,processed=False,failure='model unavailable',clearance_claim=False,worker_traceback='test traceback')
 if {mode!r} in ['success','metadata','claim']:
  data=arrays(r['views']);stream=io.BytesIO();np.savez_compressed(stream,**data)
  desc=metadata(r['views'])
  if {mode!r}=='metadata':desc['metric_scale_applied']=True
  result.update(processed=True,failure=None,arrays_npz=base64.b64encode(stream.getvalue()).decode(),depth_metadata=desc)
 if {mode!r}=='claim':result['clearance_claim']=True
 print(json.dumps(result),flush=True)
"""
    return [sys.executable, "-u", "-c", code]


class DenseTests(unittest.TestCase):
    def test_full_fov_mapping_preserves_supplied_rays_without_half_pixel_offset(self):
        frame = packets()[0]
        native = np.array([200.0, 100.0, 1.0])
        original = pixel_mapping() @ native
        native_ray = np.linalg.inv(processed_intrinsics(frame["K"])) @ native
        raw_ray = np.linalg.inv(frame["K"]) @ original
        np.testing.assert_allclose(native_ray, raw_ray, atol=1e-7)
        np.testing.assert_array_equal(pixel_mapping() @ [0, 0, 1], [0, 0, 1])
        self.assertEqual(metadata(packets())["crop_offset_xy"], [0, 0])

    def test_raw_confidence_and_nonfinite_predictions_are_preserved_not_free(self):
        frames = validate_pair(packets())
        data = arrays(frames)
        data["depth"][0, 0, 0] = np.nan
        original = data["conf"].copy()
        validate_output(data, metadata(frames), frames)
        np.testing.assert_array_equal(data["conf"], original)
        self.assertTrue(np.isnan(data["depth"][0, 0, 0]))
        self.assertFalse(metadata(frames)["clearance_claim"])
        self.assertFalse(metadata(frames)["metric_scale_applied"])
        self.assertIsNone(metadata(frames)["confidence_threshold_applied"])

    def test_predicted_intrinsics_cannot_replace_supplied_processed_intrinsics(self):
        frames = validate_pair(packets())
        data = arrays(frames)
        data["processed_K"] = data["predicted_K"].copy()
        with self.assertRaisesRegex(DenseError, "processed_K"):
            validate_output(data, metadata(frames), frames)

    def test_wrong_pose_direction_and_half_pixel_mapping_rejected(self):
        frames = validate_pair(packets())
        for key in ("processed_world_to_camera", "processed_to_original"):
            data = arrays(frames)
            if key == "processed_world_to_camera":
                data[key] = np.stack([f["base_from_optical"] for f in frames])
            else:
                data[key][0, 2] = 0.2
            with self.assertRaisesRegex(DenseError, key):
                validate_output(data, metadata(frames), frames)

    def test_model_scale_or_view_relabeling_rejected(self):
        frames = validate_pair(packets())
        for key, bad in (
            ("metric_scale_applied", True),
            ("camera_ids", ["wrist", "chest"]),
        ):
            description = metadata(frames)
            description[key] = bad
            with self.assertRaisesRegex(DenseError, "metadata"):
                validate_output(arrays(frames), description, frames)

    def test_missing_shape_or_extra_fitted_result_rejected(self):
        frames = validate_pair(packets())
        data = arrays(frames)
        data["depth"] = data["depth"][:, ::2]
        with self.assertRaisesRegex(DenseError, "array: depth"):
            validate_output(data, metadata(frames), frames)
        data = arrays(frames)
        data["metric_depth"] = data["depth"]
        with self.assertRaisesRegex(DenseError, "fields"):
            validate_output(data, metadata(frames), frames)

    def test_dead_wrong_sha_skew_and_degenerate_baseline_rejected_before_start(self):
        for mode in ("dead", "sha", "skew", "baseline"):
            worker = DensePair(worker_command=fake_worker())
            try:
                frames = packets()
                if mode == "dead":
                    frames[0]["jpeg"] = b""
                elif mode == "sha":
                    frames[0]["rgb_sha256"] = "0" * 64
                elif mode == "skew":
                    frames[1]["stamp_ns"] = frames[0]["stamp_ns"] + 40_000_001
                else:
                    frames[1]["base_from_optical"] = frames[0][
                        "base_from_optical"
                    ].copy()
                with self.assertRaises(SemanticError):
                    worker.infer(frames)
                self.assertIsNone(worker._process)
            finally:
                worker.close()

    def test_worker_failure_returns_unknown_and_context_reaps_process(self):
        with DensePair(worker_command=fake_worker()) as worker:
            result = worker.infer(packets())
            process = worker._process
            self.assertFalse(result["processed"])
            self.assertFalse(result["clearance_claim"])
            self.assertIsNone(result["depth"])
            self.assertEqual(result["worker_traceback"], "test traceback")
        self.assertIsNotNone(process.poll())

    def test_success_roundtrip_is_bound_and_unscaled(self):
        with DensePair(worker_command=fake_worker("success")) as worker:
            result = worker.infer(packets())
            self.assertTrue(result["processed"])
            self.assertFalse(result["clearance_claim"])
            np.testing.assert_array_equal(result["depth"], np.float32(0.7))
            np.testing.assert_array_equal(result["conf"], np.float32(4.3))
            self.assertEqual(result["views"][1]["camera_id"], "wrist")

    def test_wrong_response_identity_or_clearance_claim_closes_transport(self):
        for mode in ("sha", "stamp", "calibration", "metadata", "claim"):
            worker = DensePair(worker_command=fake_worker(mode))
            with self.assertRaises(DenseError):
                worker.infer(packets())
            self.assertTrue(worker._closed)

    def test_wrong_source_pin_fails_handshake(self):
        worker = DensePair(worker_command=fake_worker("handshake"))
        with self.assertRaisesRegex(DenseError, "handshake"):
            worker.start()
        self.assertTrue(worker._closed)


if __name__ == "__main__":
    unittest.main()
