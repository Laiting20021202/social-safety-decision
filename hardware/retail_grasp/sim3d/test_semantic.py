"""Evidence binding, human mask semantics, and owned subprocess lifecycle."""

import base64
import hashlib
import io
import json
import sys
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from sim3d.semantic import (
    CHECKPOINT_SHA,
    POUCH_PROMPT,
    PROMPT,
    PROMPTS,
    SOURCE_COMMIT,
    TASK_PROMPTS,
    SemanticError,
    SemanticPair,
    _decode_concepts,
    _native_concept,
    _normalize_output,
    _pack,
    _unpack,
)


def frames():
    buffer = io.BytesIO()
    Image.new("RGB", (8, 6), (60, 90, 120)).save(buffer, format="JPEG")
    data = buffer.getvalue()
    return [
        {
            "camera_id": camera,
            "stamp_ns": 1000 + i,
            "jpeg": data,
            "rgb_sha256": hashlib.sha256(data).hexdigest(),
        }
        for i, camera in enumerate(("chest", "wrist"))
    ]


def command(mode="normal"):
    ready = {
        "op": "ready",
        "checkpoint_sha256": CHECKPOINT_SHA,
        "source_commit": SOURCE_COMMIT,
        "prompt": PROMPT,
        "prompts": list(PROMPTS),
        "image_embedding": "shared_per_image",
        "threshold": 0.5,
    }
    code = f"""
import json, sys, time
print({json.dumps(ready)!r}, flush=True)
for line in sys.stdin:
 r=json.loads(line)
 if r['op']=='shutdown': break
 if {mode!r}=='timeout': time.sleep(3)
 rows=[]
 for i,v in enumerate(r['views']):
  row={{k:v[k] for k in ('camera_id','stamp_ns','rgb_sha256')}}
  row.update(processed=True,failure=None,shape=[6,8],mask_bits='AAAAAAAA',boxes=[],scores=[],latency_ms=1.,embedding_ms=.2)
  if {mode!r}=='hand': row.update(mask_bits='/wAAAAAA',boxes=[[0,0,8,1]],scores=[.8])
  if {mode!r}=='failure' and i==1: row.update(processed=False,failure='model failed')
  if {mode!r}=='stamp': row['stamp_ns']+=1
  if {mode!r}=='sha': row['rgb_sha256']='0'*64
  if {mode!r}=='camera': row['camera_id']='unknown'
  if {mode!r}=='shape': row['shape']=[8,6]
  if {mode!r}=='mask': row['mask_bits']='AA=='
  if {mode!r}=='badbox': row.update(mask_bits='/wAAAAAA',boxes=[[0,0,9,1]],scores=[.8])
  if {mode!r}=='ambiguous': row.update(processed=None,failure=None)
  concepts=[dict(prompt=p,source='sam3',processed=True,failure=None,mask_bits='AAAAAAAA',boxes=[],scores=[],latency_ms=.1) for p in {list(PROMPTS)!r}]
  concepts[0].update(mask_bits=row['mask_bits'],boxes=row['boxes'],scores=row['scores'])
  row['human_mask_bits']=row['mask_bits']
  if {mode!r} in ('person','wrongunion'):
   concepts[2].update(mask_bits='/wAAAAAA',boxes=[[0,0,8,1]],scores=[.9])
   if {mode!r}=='person':row['human_mask_bits']='/wAAAAAA'
  if {mode!r} in ('failure','partial_success') and i==1:concepts[2].update(processed=False,failure='person model failed')
  if {mode!r}=='missing':concepts.pop()
  if {mode!r}=='conceptsource':concepts[1]['source']='unknown'
  row['concepts']=concepts
  rows.append(row)
 print(json.dumps(dict(op='result',request_id=r['request_id'] if {mode!r}!='request' else 'wrong',views=rows)),flush=True)
"""
    return [sys.executable, "-u", "-c", code]


def output():
    return {
        "source": "sam3",
        "task": "image_concept_segmentation",
        "image_height": 2,
        "image_width": 3,
        "detections": [
            {
                "source": "sam3",
                "label": "human hand",
                "class_name": "unknown",
                "confidence": 0.8,
                "bounding_box": [-2, 0, 5, 2],
                "mask_area": 2,
                "mask_rle": {"size": [2, 3], "counts": [0, 2, 4]},
            }
        ],
    }


class SemanticTests(unittest.TestCase):
    def test_pouch_mask_never_enters_human_evidence(self):
        shape = [2, 3]
        nothing = np.zeros(shape, bool)
        package = np.ones(shape, bool)
        row = {
            "processed": True,
            "failure": None,
            "shape": shape,
            "mask_bits": _pack(nothing),
            "human_mask_bits": _pack(nothing),
            "boxes": [],
            "scores": [],
            "concepts": [
                {
                    "prompt": prompt,
                    "source": "sam3",
                    "processed": True,
                    "failure": None,
                    "latency_ms": 0.1,
                    "mask_bits": _pack(mask),
                    "boxes": boxes,
                    "scores": scores,
                }
                for prompt, mask, boxes, scores in (
                    (PROMPT, nothing, [], []),
                    (POUCH_PROMPT, package, [[0, 0, 3, 2]], [0.9]),
                )
            ],
        }
        decoded = _decode_concepts(row, shape, TASK_PROMPTS)
        self.assertFalse(decoded["human_mask"].any())
        np.testing.assert_array_equal(decoded["concept_masks"][POUCH_PROMPT], package)
        row["human_mask_bits"] = _pack(package)
        with self.assertRaisesRegex(SemanticError, "union"):
            _decode_concepts(row, shape, TASK_PROMPTS)

    def test_fixed_prompt_maps_unknown_navigation_class_and_clips_box(self):
        mask, boxes, scores = _normalize_output(output(), [2, 3])
        np.testing.assert_array_equal(mask, [[1, 0, 0], [1, 0, 0]])
        self.assertEqual(boxes, [[0, 0, 3, 2]])
        self.assertEqual(scores, [0.8])

    def test_other_prompt_is_rejected_even_if_class_name_says_hand(self):
        data = output()
        data["detections"][0].update(label="person", class_name="human_hand")
        with self.assertRaisesRegex(SemanticError, "concept"):
            _normalize_output(data, [2, 3])

    def test_invalid_mask_run_lengths_are_rejected(self):
        data = output()
        data["detections"][0]["mask_rle"]["counts"] = [0, 2, 5]
        with self.assertRaisesRegex(SemanticError, "RLE"):
            _normalize_output(data, [2, 3])

    def test_empty_semantic_result_has_empty_mask_not_clearance(self):
        with SemanticPair(worker_command=command()) as model:
            result = model.infer(frames())
            process = model._process
            self.assertFalse(result["clearance_claim"])
            self.assertEqual(len(result["views"]), 2)
            for view in result["views"]:
                self.assertTrue(view["processed"])
                self.assertIsNone(view["failure"])
                self.assertFalse(view["hand_mask"].any())
                self.assertFalse(view["human_mask"].any())
                self.assertEqual(list(view["concept_masks"]), list(PROMPTS))
                self.assertFalse(view["clearance_claim"])
        self.assertIsNotNone(process.poll())

    def test_hand_mask_preserves_original_pixels_and_sensor_identity(self):
        source = frames()
        with SemanticPair(worker_command=command("hand")) as model:
            result = model.infer(source)
        for frame, view in zip(source, result["views"]):
            for key in ("camera_id", "stamp_ns", "rgb_sha256"):
                self.assertEqual(frame[key], view[key])
            self.assertEqual(view["hand_mask"].dtype, bool)
            self.assertEqual(int(view["hand_mask"].sum()), 8)
            self.assertTrue(view["hand_mask"][0].all())
            np.testing.assert_array_equal(view["human_mask"], view["hand_mask"])

    def test_model_failure_is_not_an_empty_successful_mask(self):
        with SemanticPair(worker_command=command("failure")) as model:
            views = model.infer(frames())["views"]
        self.assertTrue(views[0]["processed"])
        self.assertFalse(views[1]["processed"])
        self.assertIsNone(views[1]["hand_mask"])
        self.assertIsNone(views[1]["human_mask"])
        self.assertIsNone(views[1]["concept_masks"]["person"])
        self.assertEqual(views[1]["failure"], "model failed")

    def test_source_sha_rejected_before_worker_starts(self):
        source = frames()
        source[0]["rgb_sha256"] = "0" * 64
        model = SemanticPair(worker_command=command())
        try:
            with patch("sim3d.semantic.subprocess.Popen") as popen:
                with self.assertRaisesRegex(SemanticError, "SHA256 mismatch"):
                    model.infer(source)
                popen.assert_not_called()
        finally:
            model.close()

    def test_stamp_must_be_original_positive_integer(self):
        for stamp in (0, -1, 1.5, True):
            source = frames()
            source[0]["stamp_ns"] = stamp
            model = SemanticPair(worker_command=command())
            try:
                with self.assertRaisesRegex(SemanticError, "stamp"):
                    model.infer(source)
            finally:
                model.close()

    def test_pair_cannot_repeat_camera_identity(self):
        source = frames()
        source[1]["camera_id"] = source[0]["camera_id"]
        model = SemanticPair(worker_command=command())
        try:
            with self.assertRaisesRegex(SemanticError, "distinct"):
                model.infer(source)
        finally:
            model.close()

    def test_wrong_response_identity_or_mask_kills_owned_worker(self):
        for mode in (
            "stamp",
            "sha",
            "camera",
            "request",
            "shape",
            "mask",
            "badbox",
            "ambiguous",
            "wrongunion",
            "partial_success",
            "missing",
            "conceptsource",
        ):
            with self.subTest(mode=mode):
                model = SemanticPair(worker_command=command(mode))
                with self.assertRaises(SemanticError):
                    model.infer(frames())
                self.assertTrue(model._closed)
                self.assertIsNotNone(model._process.poll())

    def test_person_coverage_expands_human_without_relabelling_hand(self):
        with SemanticPair(worker_command=command("person")) as model:
            views = model.infer(frames())["views"]
        for view in views:
            self.assertFalse(view["hand_mask"].any())
            self.assertEqual(view["boxes"], [])
            self.assertEqual(int(view["human_mask"].sum()), 8)
            self.assertEqual(view["concepts"][2]["prompt"], "person")
            self.assertEqual(view["concepts"][2]["source"], "sam3")
            self.assertEqual(view["concepts"][2]["scores"], [0.9])

    def test_native_concept_retains_binary_mask_and_clips_box(self):
        part = np.array([[[[True, False], [True, False]]]])
        data = {"masks": part, "boxes": [[-1, 0, 3, 2]], "scores": [0.8]}
        concept = _native_concept(data, [2, 2], "human arm", 2.0)
        np.testing.assert_array_equal(_unpack(concept["mask_bits"], [2, 2]), part[0, 0])
        self.assertEqual(concept["boxes"], [[0, 0, 2, 2]])
        self.assertEqual(concept["prompt"], "human arm")
        data["masks"] = np.full((1, 1, 2, 2), 0.3)
        with self.assertRaisesRegex(SemanticError, "binary"):
            _native_concept(data, [2, 2], "human arm", 2.0)

    def test_legacy_hand_bits_cannot_be_replaced_with_union(self):
        blank = np.zeros((2, 2), bool)
        person = blank.copy()
        person[0, 0] = True
        concepts = []
        for prompt in PROMPTS:
            mask = person if prompt == "person" else blank
            concepts.append(
                {
                    "prompt": prompt,
                    "source": "sam3",
                    "processed": True,
                    "failure": None,
                    "latency_ms": 0.0,
                    "mask_bits": _pack(mask),
                    "boxes": [[0, 0, 1, 1]] if mask.any() else [],
                    "scores": [0.8] if mask.any() else [],
                }
            )
        row = {
            "processed": True,
            "failure": None,
            "shape": [2, 2],
            "concepts": concepts,
            "mask_bits": _pack(person),
            "human_mask_bits": _pack(person),
            "boxes": [[0, 0, 1, 1]],
            "scores": [0.8],
        }
        with self.assertRaisesRegex(SemanticError, "hand/union"):
            _decode_concepts(row, [2, 2])

    def test_timeout_ends_only_owned_process(self):
        model = SemanticPair(worker_command=command("timeout"), timeout=0.02)
        with self.assertRaisesRegex(SemanticError, "timeout"):
            model.infer(frames())
        self.assertIsNotNone(model._process.poll())

    def test_mask_transport_padding_cannot_hide_extra_pixels(self):
        mask = np.array([[True, False, True]], bool)
        np.testing.assert_array_equal(_unpack(_pack(mask), [1, 3]), mask)
        with self.assertRaisesRegex(SemanticError, "padding"):
            _unpack(base64.b64encode(b"\xff").decode(), [1, 3])

    def test_default_container_has_private_lifecycle_and_read_only_cache(self):
        a, b = SemanticPair(), SemanticPair()
        try:
            self.assertNotEqual(a._name, b._name)
            self.assertIn("--read-only", a.command)
            self.assertIn("none", a.command)
            self.assertIn(
                "social-safety-amr_hf_cache:/models/huggingface:ro", a.command
            )
            self.assertIn("--rm", a.command)
            self.assertNotIn("social-safety-amr-sam3-service-1", a.command)
        finally:
            a.close()
            b.close()


if __name__ == "__main__":
    unittest.main()
