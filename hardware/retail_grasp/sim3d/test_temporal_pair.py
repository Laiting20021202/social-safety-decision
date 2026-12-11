"""Causal RGB Temporal protocol and fail-closed evidence checks without a GPU."""

import base64
import io
import sys
import unittest
import zipfile

import numpy as np
from sim3d.stereo import validate_pair
from sim3d.temporal_pair import (
    JOINT_NAMES,
    MAX_ARRAY_BYTES,
    SHAPE,
    SequenceState,
    TemporalError,
    TemporalPair,
    _decode_arrays,
    _evidence,
    joint_packet,
    metric_scale_audit,
    paired_regions,
    provenance,
    validate_arrays,
)
from sim3d.test_stereo import packets


def arrays_for(frames):
    geo = np.zeros((19, *SHAPE), np.uint8)
    classes = np.zeros(SHAPE, np.uint8)
    probability = np.zeros((3, *SHAPE), np.float16)
    probability[0] = 1
    focal = 160.0 / np.tan(np.deg2rad(25.0))
    K = np.array([[focal, 0, 160], [0, focal, 120], [0, 0, 1.0]])
    return {
        "geometry": geo,
        "classes": classes,
        "probability": probability,
        "evidence": _evidence(geo, classes),
        "K": np.stack([K, K]),
        "T": np.stack([f["base_from_optical"] for f in frames]),
    }


def worker_command(mode="ok"):
    code = f"""
import base64,io,json,sys
import numpy as np
from sim3d.temporal_pair import SequenceState,provenance
from sim3d.test_temporal_pair import arrays_for
model=provenance()
print(json.dumps(dict(op="ready",model=model)),flush=True)
state=None
count=0
for line in sys.stdin:
 r=json.loads(line)
 if r["op"]=="shutdown":break
 if r["op"]=="reset":
  if state is None or r["new_session"]:state=SequenceState(r["session_id"],r["reason"])
  else:state.fail(r["reason"])
  print(json.dumps(dict(op="reset",request_id=r["request_id"],session_id=state.session_id)),flush=True)
  continue
 if state is None:state=SequenceState(r["sequence"]["session_id"],r["sequence"]["reset_reason"])
 sequence=state.admit(r["views"])
 identities=[{{k:f[k] for k in ("camera_id","stamp_ns","rgb_sha256","calibration_sha256")}} for f in r["views"]]
 result=dict(op="result",request_id=r["request_id"],views=identities,q_sha256=r["joints"]["q_sha256"],sequence=sequence,model=model,clearance_claim=False)
 count+=1
 if {mode!r}=="failure_once" and count==1:
  state.fail("inference_failure")
  result.update(processed=False,failure="metric_scale invalid: 0 support points < 32; fallback forbidden",memory_reset=True)
 else:
  arrays=arrays_for(r["views"])
  if {mode!r}=="stale_T":arrays["T"][0,0,3]+=1
  if {mode!r}=="bad_evidence":arrays["evidence"][0,0,0]=1
  if r.get("features")=="hand":
   arrays=dict(T=arrays["T"],K=arrays["K"],image_uv=np.zeros((2,60,80,2),"f4"),
               pointmap_base=np.zeros((2,60,80,3),"f4"),point_confidence=np.ones((2,60,80),"f2"))
  buffer=io.BytesIO();np.savez_compressed(buffer,**arrays)
  result.update(processed=True,failure=None,metric_scale=dict(scale=1.2,valid_points=100,fallback=False),arrays_npz=base64.b64encode(buffer.getvalue()).decode())
  state.success()
 if {mode!r}=="rgb_sha":result["views"][0]["rgb_sha256"]="0"*64
 if {mode!r}=="stamp":result["views"][0]["stamp_ns"]+=1
 if {mode!r}=="calibration":result["views"][0]["calibration_sha256"]="0"*64
 if {mode!r}=="q_sha":result["q_sha256"]="0"*64
 if {mode!r}=="head_sha":result["model"]={{**model,"head_sha256":"0"*64}}
 if {mode!r}=="sequence":result["sequence"]["memory_reused"]=True
 if {mode!r}=="fallback":result["metric_scale"]["fallback"]=True
 if {mode!r}=="few_points":result["metric_scale"]["valid_points"]=31
 if {mode!r}=="clearance":result["clearance_claim"]=True
 print(json.dumps(result),flush=True)
"""
    return [sys.executable, "-u", "-c", code]


def next_packets(delta=100_000_000):
    frames = packets()
    for frame in frames:
        frame["stamp_ns"] += delta
    return frames


class TemporalTests(unittest.TestCase):
    def test_parallel_regions_match_both_exposures_and_request(self):
        request = dict(request_id="r", sequence={"stamps_ns": [10, 12]})
        match = dict(op="regions", request_id="r", stamps=[10, 12], boxes=[[], []])
        self.assertEqual(paired_regions(match, request), [[], []])
        for change in (dict(op="other"), dict(request_id="s"), dict(stamps=[10, 14]),
                       dict(stamps=[11, 12]), dict(stamps=[12, 10])):
            with self.assertRaises(TemporalError):
                paired_regions({**match, **change}, request)

    def test_backbone_starts_before_regions_are_read(self):
        from unittest.mock import Mock
        client = Mock(timeout=2)
        client._receive.return_value = dict(request_id="r")
        def regions():
            self.assertEqual(client._send.call_count, 1)
            self.assertEqual(client._send.call_args.args[0]["hand_boxes"], "pending")
            return [[[1, 2, 3, 4]], []]
        request = dict(request_id="r", sequence={"stamps_ns": [10, 12]}, hand_boxes=regions)
        TemporalPair._request(client, request)
        self.assertEqual(client._send.call_count, 2)
        self.assertEqual(paired_regions(client._send.call_args.args[0], request),
                         [[[1, 2, 3, 4]], []])
        client._receive.assert_called_once_with(2)


    def test_hand_only_round_trip_still_rejects_stale_pose(self):
        with TemporalPair(worker_command=worker_command()) as model:
            g = model.infer(packets(), np.zeros(16), features="hand")
            self.assertNotIn("probability", g)
            self.assertFalse(g["clearance_claim"])
            self.assertEqual(g["pointmap_base"].shape, (2, 60, 80, 3))
        with TemporalPair(worker_command=worker_command("stale_T")) as model:
            with self.assertRaisesRegex(TemporalError, "stale camera"):
                model.infer(packets(), np.zeros(16), features="hand")

    def test_q16_names_hash_and_shape_are_explicit(self):
        q = np.arange(16) / 10
        packet = joint_packet(q)
        self.assertEqual(
            packet["joint_names"][:7], [f"openarm_left_joint{i}" for i in range(1, 8)]
        )
        self.assertEqual(
            packet["joint_names"][7:14],
            [f"openarm_right_joint{i}" for i in range(1, 8)],
        )
        self.assertEqual(
            JOINT_NAMES[-2:],
            ("openarm_right_finger_joint1", "openarm_left_finger_joint1"),
        )
        self.assertNotEqual(packet["q_sha256"], joint_packet(q[::-1])["q_sha256"])
        for invalid in (np.zeros(18), np.zeros((1, 16)), np.full(16, np.nan)):
            with self.assertRaises(TemporalError):
                joint_packet(invalid)

    def test_session_memory_requires_both_strictly_increasing_stamps(self):
        state = SequenceState("test")
        first = state.admit(packets())
        self.assertFalse(first["memory_reused"])
        self.assertEqual(first["reset_reason"], "session_start")
        state.success()
        second = state.admit(next_packets())
        self.assertTrue(second["memory_reused"])
        self.assertEqual(second["previous_stamps_ns"], first["stamps_ns"])
        for bad in (next_packets(), packets(), next_packets()[::-1]):
            with self.assertRaises(TemporalError):
                state.admit(bad)
        state.fail("failure")
        third = state.admit(next_packets(200_000_000))
        self.assertFalse(third["memory_reused"])
        self.assertEqual(third["reset_reason"], "failure")
        self.assertEqual(third["previous_stamps_ns"], second["stamps_ns"])

    def test_scale_fit_reports_support_and_never_uses_empty_fallback(self):
        K = np.array([[100.0, 0, 10], [0, 100.0, 10], [0, 0, 1]])
        T = np.stack([np.eye(4), np.eye(4)])
        T[1, 0, 3] = 0.1
        y, x = np.mgrid[:12, :12]
        rays = np.stack([(2 * x - 10) / 100, (2 * y - 10) / 100, np.ones_like(x)], -1)
        raw = ((rays + [0.1, 0, 0]) / 2).astype(np.float32)
        report = metric_scale_audit(raw, np.ones((12, 12)), K, T)
        self.assertGreaterEqual(report["valid_points"], 32)
        self.assertAlmostEqual(report["scale"], 2.0, places=5)
        self.assertFalse(report["fallback"])
        with self.assertRaisesRegex(TemporalError, "fallback forbidden"):
            metric_scale_audit(np.zeros_like(raw), np.ones((12, 12)), K, T)
        raw[0, 0, 0] = np.nan
        with self.assertRaisesRegex(TemporalError, "Non-finite"):
            metric_scale_audit(raw, np.ones((12, 12)), K, T)

    def test_schema_and_geometry_evidence_are_bound(self):
        frames = validate_pair(packets())
        arrays = arrays_for(frames)
        arrays["geometry"][0, 0, 0, 0] = 200
        arrays["geometry"][15, 0, 0, 1] = 200
        arrays["geometry"][1, 0, 0, 2] = 255
        arrays["evidence"] = _evidence(arrays["geometry"], arrays["classes"])
        validate_arrays(arrays, frames)
        np.testing.assert_array_equal(arrays["evidence"][0, 0, :3], [1, 2, 4])
        arrays["geometry"] = arrays["geometry"][:18]
        with self.assertRaisesRegex(TemporalError, "geometry"):
            validate_arrays(arrays, frames)

    def test_output_expansion_is_bounded_before_numpy_load(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("geometry.npy", b"0" * (MAX_ARRAY_BYTES + 1))
            for key in ("classes", "evidence", "probability", "K", "T"):
                archive.writestr(f"{key}.npy", b"")
        with self.assertRaisesRegex(TemporalError, "expanded"):
            _decode_arrays(base64.b64encode(buffer.getvalue()).decode())

    def test_full_success_preserves_causal_memory_and_learned_empty_is_not_clearance(
        self,
    ):
        with TemporalPair(worker_command=worker_command()) as model:
            first = model.infer(packets(), np.zeros(16))
            second = model.infer(next_packets(), np.ones(16))
            self.assertTrue(first["processed"])
            self.assertEqual(first["geometry"].shape, (19, *SHAPE))
            self.assertEqual(second["model"], provenance())
            self.assertTrue(second["sequence"]["memory_reused"])
            self.assertFalse(first["clearance_claim"])
            self.assertFalse(first["classes"].any())
            self.assertNotEqual(first["q_sha256"], second["q_sha256"])
            self.assertEqual(
                second["sequence"]["previous_stamps_ns"], first["sequence"]["stamps_ns"]
            )

    def test_worker_failure_resets_memory_and_retains_stamp_watermark(self):
        with TemporalPair(worker_command=worker_command("failure_once")) as model:
            first = model.infer(packets(), np.zeros(16))
            self.assertFalse(first["processed"])
            self.assertTrue(first["memory_reset"])
            self.assertIsNone(first["geometry"])
            second = model.infer(next_packets(), np.zeros(16))
            self.assertTrue(second["processed"])
            self.assertFalse(second["sequence"]["memory_reused"])
            self.assertEqual(second["sequence"]["reset_reason"], "inference_failure")
            self.assertEqual(
                second["sequence"]["previous_stamps_ns"], first["sequence"]["stamps_ns"]
            )

    def test_duplicate_reverse_and_single_stalled_camera_reset_before_failure(self):
        for mode in ("duplicate", "reverse", "one_stalled"):
            with (
                self.subTest(mode=mode),
                TemporalPair(worker_command=worker_command()) as model,
            ):
                model.infer(packets(), np.zeros(16))
                bad = packets()
                if mode == "reverse":
                    bad[0]["stamp_ns"] -= 1
                elif mode == "one_stalled":
                    bad[1]["stamp_ns"] += 1
                with self.assertRaisesRegex(TemporalError, "increase strictly"):
                    model.infer(bad, np.zeros(16))
                good = model.infer(next_packets(), np.zeros(16))
                self.assertFalse(good["sequence"]["memory_reused"])
                self.assertIn("input_rejected", good["sequence"]["reset_reason"])

    def test_missing_or_reordered_camera_never_succeeds_and_clears_memory(self):
        for bad in (packets()[:1], packets()[::-1]):
            with TemporalPair(worker_command=worker_command()) as model:
                model.infer(packets(), np.zeros(16))
                with self.assertRaises(TemporalError):
                    model.infer(bad, np.zeros(16))
                self.assertFalse(
                    model.infer(next_packets(), np.zeros(16))["sequence"][
                        "memory_reused"
                    ]
                )

    def test_explicit_reset_starts_a_new_session_with_no_previous_stamps(self):
        with TemporalPair(worker_command=worker_command()) as model:
            first = model.infer(packets(), np.zeros(16))
            model.reset("episode_restart")
            second = model.infer(packets(), np.zeros(16))
            self.assertNotEqual(
                first["sequence"]["session_id"], second["sequence"]["session_id"]
            )
            self.assertIsNone(second["sequence"]["previous_stamps_ns"])
            self.assertFalse(second["sequence"]["memory_reused"])
            self.assertEqual(second["sequence"]["reset_reason"], "episode_restart")

    def test_source_pose_evidence_scale_and_clearance_tampering_close_transport(self):
        for mode in (
            "rgb_sha",
            "stamp",
            "calibration",
            "q_sha",
            "head_sha",
            "sequence",
            "stale_T",
            "bad_evidence",
            "fallback",
            "few_points",
            "clearance",
        ):
            with self.subTest(mode=mode):
                model = TemporalPair(worker_command=worker_command(mode))
                with self.assertRaises(TemporalError):
                    model.infer(packets(), np.zeros(16))
                self.assertTrue(model._closed)
                self.assertIsNotNone(model._process.poll())


if __name__ == "__main__":
    unittest.main()
