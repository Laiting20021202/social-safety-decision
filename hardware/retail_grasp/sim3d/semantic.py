"""Timestamp-bound SAM3 human evidence in an isolated, explicitly owned worker.

``with SemanticPair() as model: result = model.infer([chest, wrist])``
Each input has camera_id, stamp_ns, rgb_sha256 (SHA256 of original JPEG bytes),
and jpeg: bytes. Results contain two views with original-resolution bool
hand_mask and legacy boxes/scores (hand only), human_mask (hand/arm/person union),
concept_masks and per-concept sources/scores/status. All three fixed concepts
share one official image embedding. Any concept failure makes the view incomplete.
No detection, failed processing and stale evidence are never clearance claims.
The caller must independently check sensor age before using these slow results.
"""

import atexit
import base64
import contextlib
import hashlib
import io
import json
import math
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

IMAGE = "sha256:aa0826b50be79db2bd869cd9249f36d8c9947681d7ff7b9693d32e8abec98ce3"
CACHE_VOLUME = "social-safety-amr_hf_cache"
REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
CHECKPOINT = f"/models/huggingface/models--facebook--sam3/snapshots/{REVISION}/sam3.pt"
CHECKPOINT_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
SOURCE_COMMIT = "5dd401d1c5c1d5c3eedff06d41b77af824517619"
RUNTIME_SHA = "0ac365f27aa997e8e5c4b53de42309a7795e718efaa72876a4e68687fcf5714e"
PROMPT = "human hand"
PROMPTS = (PROMPT, "human arm", "person")
POUCH_PROMPT = "snack bag"
TASK_PROMPTS = (PROMPT, POUCH_PROMPT)
PROFILES = {None: PROMPTS, "hand_pouch": TASK_PROMPTS, "hand_only": (PROMPT,),
            "handoff": TASK_PROMPTS}
MAX_LINE = 32 * 1024 * 1024
MAX_JPEG = 8 * 1024 * 1024
MAX_PIXELS = 4 * 1024 * 1024


class SemanticError(RuntimeError):
    """Worker unavailable, invalid evidence, or inference protocol failure."""


def _identity(frame):
    camera = frame.get("camera_id")
    stamp = frame.get("stamp_ns")
    digest = frame.get("rgb_sha256")
    if not isinstance(camera, str) or not camera or len(camera) > 80:
        raise SemanticError("Invalid camera identity")
    if type(stamp) is not int or stamp <= 0:
        raise SemanticError("A positive original sensor stamp_ns is required")
    if not isinstance(digest, str) or len(digest) != 64:
        raise SemanticError("Original JPEG SHA256 is required")
    if any(c not in "0123456789abcdef" for c in digest):
        raise SemanticError("Invalid JPEG SHA256")
    return {"camera_id": camera, "stamp_ns": stamp, "rgb_sha256": digest}


def _jpeg_shape(data, identity):
    if not isinstance(data, bytes) or not data or len(data) > MAX_JPEG:
        raise SemanticError("Original JPEG bytes missing or oversized")
    if hashlib.sha256(data).hexdigest() != identity["rgb_sha256"]:
        raise SemanticError("Original JPEG SHA256 mismatch")
    with Image.open(io.BytesIO(data)) as image:
        if image.format != "JPEG":
            raise SemanticError("Original packet must contain JPEG")
        width, height = image.size
        if width <= 0 or height <= 0 or width * height > MAX_PIXELS:
            raise SemanticError("Invalid image dimensions")
        image.verify()
    return [height, width]


def _pack(mask):
    return base64.b64encode(np.packbits(mask.ravel(), bitorder="little")).decode()


def _unpack(payload, shape):
    if not isinstance(payload, str):
        raise SemanticError("Missing hand mask")
    data = base64.b64decode(payload, validate=True)
    pixels = math.prod(shape)
    if len(data) != (pixels + 7) // 8:
        raise SemanticError("Hand mask length mismatch")
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    if bits[pixels:].any():
        raise SemanticError("Unexpected hand mask padding")
    return bits[:pixels].reshape(shape).astype(bool)


def _normalize_output(output, shape, prompt=PROMPT):
    """Normalize one fixed concept; the legacy default remains hand only."""
    if prompt not in (*PROMPTS, POUCH_PROMPT):
        raise SemanticError("Unexpected concept prompt")
    height, width = shape
    if (
        output.get("source") != "sam3"
        or output.get("task") != "image_concept_segmentation"
    ):
        raise SemanticError("Unexpected semantic source")
    if [output.get("image_height"), output.get("image_width")] != shape:
        raise SemanticError("Semantic image dimensions mismatch")
    mask = np.zeros(shape, bool)
    boxes, scores = [], []
    for detection in output["detections"]:
        # The existing navigation service labels this concept class_name=unknown.
        if detection.get("label") != prompt or detection.get("source") != "sam3":
            raise SemanticError("Unexpected concept label")
        score = float(detection["confidence"])
        box = np.asarray(detection["bounding_box"], dtype=float)
        if not math.isfinite(score) or not 0.5 <= score <= 1:
            raise SemanticError("Invalid semantic confidence")
        if box.shape != (4,) or not np.isfinite(box).all():
            raise SemanticError("Invalid hand box")
        box[[0, 2]] = np.clip(box[[0, 2]], 0, width)
        box[[1, 3]] = np.clip(box[[1, 3]], 0, height)
        if np.any(box[2:] <= box[:2]):
            raise SemanticError("Empty hand box")
        rle = detection["mask_rle"]
        counts = rle["counts"]
        if rle["size"] != shape or not isinstance(counts, list):
            raise SemanticError("Invalid hand RLE shape")
        if (
            any(type(c) is not int or c < 0 for c in counts)
            or sum(counts) != height * width
        ):
            raise SemanticError("Invalid hand RLE counts")
        flat = np.zeros(height * width, bool)
        offset = 0
        for index, count in enumerate(counts):
            if index % 2:
                flat[offset : offset + count] = True
            offset += count
        part = flat.reshape(shape, order="F")
        if not part.any() or int(part.sum()) != detection["mask_area"]:
            raise SemanticError("Invalid hand mask area")
        mask |= part
        boxes.append(box.tolist())
        scores.append(score)
    return mask, boxes, scores


def _validate_boxes(mask, boxes, scores, shape):
    boxes = np.asarray(boxes, float).reshape((-1, 4))
    scores = np.asarray(scores, float)
    if (
        scores.ndim != 1
        or len(boxes) != len(scores)
        or not np.isfinite(boxes).all()
        or not np.isfinite(scores).all()
        or (boxes < 0).any()
        or (boxes[:, [0, 2]] > shape[1]).any()
        or (boxes[:, [1, 3]] > shape[0]).any()
        or (boxes[:, 2:] <= boxes[:, :2]).any()
        or (scores < 0.5).any()
        or (scores > 1).any()
        or bool(len(boxes)) != bool(mask.any())
    ):
        raise SemanticError("Semantic mask/box consistency failure")
    return boxes.tolist(), scores.tolist()


def _native_concept(output, shape, prompt, latency_ms):
    """Pack official processor masks without relabelling hand or threshold tuning."""
    if prompt not in (*PROMPTS, POUCH_PROMPT):
        raise SemanticError("Unexpected concept prompt")

    def numpy_value(value):
        if hasattr(value, "detach"):
            value = value.detach().float().cpu().numpy()
        return np.asarray(value)

    raw = numpy_value(output["masks"])
    if raw.ndim == 4 and raw.shape[1] == 1:
        raw = raw[:, 0]
    if raw.ndim != 3 or list(raw.shape[-2:]) != shape:
        raise SemanticError("Native concept mask dimensions mismatch")
    # Sam3Processor already supplies thresholded masks. Do not threshold logits
    # or reinterpret probabilities as binary masks if its output contract changes.
    if not np.isin(raw, [0, 1]).all():
        raise SemanticError("Expected official binary concept masks")
    parts = raw.astype(bool)
    mask = parts.any(axis=0)
    boxes = numpy_value(output["boxes"]).reshape((-1, 4)).astype(float)
    scores = numpy_value(output["scores"]).reshape(-1)
    if len(parts) != len(boxes) or len(parts) != len(scores):
        raise SemanticError("Native concept instance count mismatch")
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, shape[1])
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, shape[0])
    # The old normalizer skips empty instances. Preserve that exact behavior.
    keep = parts.any(axis=(1, 2))
    boxes, scores = _validate_boxes(mask, boxes[keep], scores[keep], shape)
    return {
        "prompt": prompt,
        "source": "sam3",
        "processed": True,
        "failure": None,
        "mask_bits": _pack(mask),
        "boxes": boxes,
        "scores": scores,
        "latency_ms": latency_ms,
    }


def _decode_concepts(row, shape, prompts=PROMPTS):
    """Enforce completeness and exact unions before exposing per-view evidence."""
    concepts = row.get("concepts")
    if not isinstance(concepts, list) or [c.get("prompt") for c in concepts] != list(
        prompts
    ):
        raise SemanticError("Incomplete or relabelled semantic concepts")
    masks, details = {}, []
    for concept in concepts:
        prompt = concept["prompt"]
        if concept.get("source") != "sam3":
            raise SemanticError("Unexpected semantic concept source")
        latency = concept.get("latency_ms")
        if (
            not isinstance(latency, (int, float))
            or not math.isfinite(latency)
            or latency < 0
        ):
            raise SemanticError("Invalid concept latency")
        if concept.get("processed") is True and concept.get("failure") is None:
            mask = _unpack(concept.get("mask_bits"), shape)
            boxes, scores = _validate_boxes(
                mask, concept["boxes"], concept["scores"], shape
            )
        elif (
            concept.get("processed") is False
            and isinstance(concept.get("failure"), str)
            and concept["failure"]
        ):
            mask, boxes, scores = None, [], []
        else:
            raise SemanticError("Ambiguous semantic concept processing state")
        masks[prompt] = mask
        details.append(
            {
                k: concept[k]
                for k in ("prompt", "source", "processed", "failure", "latency_ms")
            }
        )
        details[-1].update(boxes=boxes, scores=scores)
    complete = all(c["processed"] is True for c in concepts)
    if row.get("processed") is True:
        if not complete or row.get("failure") is not None or row.get("shape") != shape:
            raise SemanticError("Incomplete concepts cannot claim processed success")
        hand = _unpack(row.get("mask_bits"), shape)
        human = _unpack(row.get("human_mask_bits"), shape)
        if not np.array_equal(hand, masks[PROMPT]) or not np.array_equal(
            human, np.logical_or.reduce([masks[p] for p in prompts if p in PROMPTS])
        ):
            raise SemanticError("Semantic hand/union mask mismatch")
        boxes, scores = _validate_boxes(hand, row["boxes"], row["scores"], shape)
        if boxes != details[0]["boxes"] or scores != details[0]["scores"]:
            raise SemanticError("Legacy hand boxes/scores changed meaning")
    elif (
        row.get("processed") is False
        and isinstance(row.get("failure"), str)
        and row["failure"]
    ):
        hand, human, boxes, scores = None, None, [], []
    else:
        raise SemanticError("Ambiguous semantic processing state")
    return {
        "hand_mask": hand,
        "human_mask": human,
        "boxes": boxes,
        "scores": scores,
        "concept_masks": masks,
        "concepts": details,
    }


class SemanticPair:
    """Own a dedicated Docker worker; no ROS or existing HTTP model/session calls.

    A custom worker_command supports a separately managed remote transport and
    CPU protocol tests. That command must implement the same pinned handshake.
    The owner of a custom transport is responsible for its remote cleanup.
    Default Docker lifecycle is fully owned and removed by close/context exit.
    """

    def __init__(self, *, worker_command=None, startup_timeout=90, timeout=30):
        self.startup_timeout, self.timeout = startup_timeout, timeout
        self._name = None if worker_command else f"openarm-semantic-{uuid.uuid4().hex}"
        self.command = (
            list(worker_command) if worker_command else self._docker_command()
        )
        self._process = None
        self._stderr = None
        self._closed = False
        self._lock = threading.RLock()
        self._lines = queue.Queue()
        self.model = None
        atexit.register(self.close)

    def _docker_command(self):
        return [
            "docker",
            "run",
            "--rm",
            "--init",
            "-i",
            "--name",
            self._name,
            "--pull",
            "never",
            "--network",
            "none",
            "--gpus",
            "all",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,size=512m",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "TRANSFORMERS_OFFLINE=1",
            "-e",
            "TORCH_HOME=/tmp/torch",
            "-v",
            f"{CACHE_VOLUME}:/models/huggingface:ro",
            "-v",
            f"{Path(__file__).resolve()}:/task/semantic.py:ro",
            "--entrypoint",
            "python3.12",
            IMAGE,
            "-u",
            "/task/semantic.py",
            "--worker",
        ]

    def _reader(self):
        while True:
            line = self._process.stdout.readline(MAX_LINE + 1)
            self._lines.put(line)
            if not line or len(line) > MAX_LINE:
                break

    def _receive(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise SemanticError("Semantic worker timeout") from exc
        if not line or len(line) > MAX_LINE:
            raise SemanticError("Semantic worker closed or oversized response")
        try:
            result = json.loads(line)
        except (ValueError, UnicodeError) as exc:
            raise SemanticError("Invalid semantic JSONL response") from exc
        if not isinstance(result, dict):
            raise SemanticError("Invalid semantic response object")
        return result

    def start(self):
        with self._lock:
            if self._closed:
                raise SemanticError("SemanticPair is closed")
            if self._process is not None:
                return self
            # This file spans calls and is owned by close(), like the subprocess.
            self._stderr = tempfile.TemporaryFile()  # noqa: SIM115
            try:
                self._process = subprocess.Popen(
                    self.command,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=self._stderr,
                )
                threading.Thread(target=self._reader, daemon=True).start()
                ready = self._receive(self.startup_timeout)
                if (
                    ready.get("op") != "ready"
                    or ready.get("checkpoint_sha256") != CHECKPOINT_SHA
                ):
                    raise SemanticError("Semantic model handshake mismatch")
                if (
                    ready.get("source_commit") != SOURCE_COMMIT
                    or ready.get("prompt") != PROMPT
                    or ready.get("prompts") != list(PROMPTS)
                    or ready.get("image_embedding") != "shared_per_image"
                    or ready.get("threshold") != 0.5
                ):
                    raise SemanticError("Semantic source handshake mismatch")
                self.model = ready
                return self
            except Exception as exc:
                self._stderr.seek(0)
                detail = self._stderr.read()[-4000:].decode(errors="replace")
                self.close()
                raise SemanticError(
                    f"Cannot start semantic worker: {exc}\n{detail}"
                ) from exc

    def infer(self, views, *, profile=None):
        """The handoff display also accepts a single camera with its original stamp."""
        if profile not in PROFILES:
            raise SemanticError("Unknown semantic profile")
        if len(views) != 2 and not (profile == "handoff" and len(views) == 1):
            raise SemanticError("Exactly two camera packets are required")
        packets, shapes = [], []
        for frame in views:
            identity = _identity(frame)
            shape = _jpeg_shape(frame.get("jpeg"), identity)
            packets.append(
                dict(**identity, jpeg_b64=base64.b64encode(frame["jpeg"]).decode())
            )
            shapes.append(shape)
        if len({p["camera_id"] for p in packets}) != len(packets):
            raise SemanticError("Pair requires distinct camera identities")
        with self._lock:
            self.start()
            request_id = uuid.uuid4().hex
            payload = (
                json.dumps(
                    {
                        "op": "infer",
                        "request_id": request_id,
                        "views": packets,
                        "profile": profile,
                    }
                ).encode()
                + b"\n"
            )
            if len(payload) > MAX_LINE:
                raise SemanticError("Pair packet exceeds transport limit")
            started = time.perf_counter()
            try:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
                response = self._receive(self.timeout)
                if (
                    response.get("request_id") != request_id
                    or response.get("op") != "result"
                ):
                    raise SemanticError("Semantic request identity mismatch")
                rows = response.get("views", [])
                if len(rows) != len(packets):
                    raise SemanticError("Incomplete semantic pair")
                results = []
                for expected, shape, row in zip(packets, shapes, rows):
                    if _identity(row) != _identity(expected):
                        raise SemanticError("Semantic camera/stamp/SHA mismatch")
                    latency = row.get("latency_ms")
                    if (
                        not isinstance(latency, (int, float))
                        or not math.isfinite(latency)
                        or latency < 0
                    ):
                        raise SemanticError("Invalid semantic latency")
                    decoded = _decode_concepts(
                        row, shape, PROFILES[profile]
                    )
                    embedding = row.get("embedding_ms")
                    if (
                        not isinstance(embedding, (int, float))
                        or not math.isfinite(embedding)
                        or embedding < 0
                    ):
                        raise SemanticError("Invalid image embedding latency")
                    results.append(
                        dict(
                            **_identity(row),
                            processed=row["processed"],
                            failure=row["failure"],
                            **decoded,
                            latency_ms=latency,
                            embedding_ms=embedding,
                            clearance_claim=False,
                        )
                    )
                return {
                    "views": results,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                    "model": self.model,
                    "clearance_claim": False,
                }
            except Exception as exc:
                self.close()
                if isinstance(exc, SemanticError):
                    raise
                raise SemanticError(f"Semantic pair failed: {exc}") from exc

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            atexit.unregister(self.close)
            process = self._process
            if process is not None:
                try:
                    if process.poll() is None:
                        process.stdin.write(b'{"op":"shutdown"}\n')
                        process.stdin.flush()
                        process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=2)
                finally:
                    if self._name:
                        subprocess.run(
                            ["docker", "rm", "-f", self._name],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=10,
                            check=False,
                        )
                    process.stdin.close()
                    process.stdout.close()
            if self._stderr is not None:
                self._stderr.close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.close()


def _worker():
    """JSONL worker entrypoint; stdout is exclusively protocol, stderr diagnostics."""
    import os

    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "SAM3_IMAGE_CHECKPOINT": CHECKPOINT,
        "SAM3_IMAGE_REVISION": REVISION,
        "SAM3_IMAGE_CONFIDENCE": "0.5",
        "SAM3_IMAGE_RESOLUTION": "1008",
    }.items():
        os.environ[key] = value
    sys.path.insert(0, "/app")
    with contextlib.redirect_stdout(sys.stderr):
        source = Path("/app/services/sam3_service/runtime.py")
        if hashlib.sha256(source.read_bytes()).hexdigest() != RUNTIME_SHA:
            raise SemanticError("SAM3 service implementation changed")
        commit = subprocess.check_output(
            ["git", "-C", "/opt/sam3", "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != SOURCE_COMMIT:
            raise SemanticError("SAM3 source revision changed")
        digest = hashlib.sha256()
        with open(CHECKPOINT, "rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != CHECKPOINT_SHA:
            raise SemanticError("SAM3 checkpoint SHA mismatch")
        import torch
        from services.sam3_service.runtime import Sam3ImageRuntime, _sam3_image_autocast

        runtime = Sam3ImageRuntime()
        started = time.perf_counter()
        runtime.load()
        # Only immutable text encodings are shared. Image and prompt state stay local.
        text_cache = {}
        torch.cuda.synchronize()
        load_ms = (time.perf_counter() - started) * 1000
    print(
        json.dumps(
            {
                "op": "ready",
                "checkpoint_sha256": CHECKPOINT_SHA,
                "source_commit": SOURCE_COMMIT,
                "prompt": PROMPT,
                "prompts": list(PROMPTS),
                "image_embedding": "shared_per_image",
                "threshold": 0.5,
                "load_ms": load_ms,
            }
        ),
        flush=True,
    )
    while True:
        line = sys.stdin.buffer.readline(MAX_LINE + 1)
        if not line:
            return
        if len(line) > MAX_LINE:
            raise SemanticError("Oversized semantic request")
        request = json.loads(line)
        if request.get("op") == "shutdown":
            return
        count = len(request.get("views", []))
        if request.get("op") != "infer" or (count != 2 and not (request.get("profile") == "handoff" and count == 1)):
            raise SemanticError("Invalid semantic request")
        profile = request.get("profile")
        if profile not in PROFILES:
            raise SemanticError("Unknown semantic profile")
        prompts = PROFILES[profile]
        results = []
        for frame in request["views"]:
            identity = _identity(frame)
            started = time.perf_counter()
            concepts = []
            embedding_ms = 0.0
            try:
                data = base64.b64decode(frame["jpeg_b64"], validate=True)
                shape = _jpeg_shape(data, identity)
                image = Image.open(io.BytesIO(data)).convert("RGB")
                processor = runtime._processor
                if processor is None:
                    raise SemanticError("SAM3 processor unavailable")
                with (
                    contextlib.redirect_stdout(sys.stderr),
                    torch.inference_mode(),
                    _sam3_image_autocast(runtime.device),
                ):
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    state = processor.set_image(image)
                    torch.cuda.synchronize()
                    embedding_ms = (time.perf_counter() - begin) * 1000
                    for prompt in prompts:
                        begin = time.perf_counter()
                        try:
                            if prompt not in text_cache:
                                text_cache[prompt] = processor.model.backbone.forward_text(
                                    [prompt], device=processor.device
                                )
                            state["backbone_out"].update(text_cache[prompt])
                            if "geometric_prompt" not in state:
                                state["geometric_prompt"] = processor.model._get_dummy_prompt()
                            output = processor._forward_grounding(state)
                            torch.cuda.synchronize()
                            concepts.append(
                                _native_concept(
                                    output,
                                    shape,
                                    prompt,
                                    (time.perf_counter() - begin) * 1000,
                                )
                            )
                        except Exception as exc:  # noqa: BLE001 - partial concepts are never complete evidence
                            concepts.append(
                                {
                                    "prompt": prompt,
                                    "source": "sam3",
                                    "processed": False,
                                    "failure": f"{type(exc).__name__}: {exc}",
                                    "latency_ms": (time.perf_counter() - begin) * 1000,
                                }
                            )
                if all(c["processed"] for c in concepts):
                    masks = [
                        _unpack(c["mask_bits"], shape)
                        for c in concepts
                        if c["prompt"] in PROMPTS
                    ]
                    result = dict(
                        **identity,
                        processed=True,
                        failure=None,
                        shape=shape,
                        mask_bits=concepts[0]["mask_bits"],
                        human_mask_bits=_pack(np.logical_or.reduce(masks)),
                        boxes=concepts[0]["boxes"],
                        scores=concepts[0]["scores"],
                    )
                else:
                    result = dict(
                        **identity,
                        processed=False,
                        failure="Incomplete human concepts: "
                        + "; ".join(
                            f"{c['prompt']}: {c['failure']}"
                            for c in concepts
                            if not c["processed"]
                        ),
                    )
            except Exception as exc:  # noqa: BLE001 - model failure becomes explicit non-evidence
                result = dict(
                    **identity, processed=False, failure=f"{type(exc).__name__}: {exc}"
                )
                concepts = [
                    {
                        "prompt": prompt,
                        "source": "sam3",
                        "processed": False,
                        "failure": result["failure"],
                        "latency_ms": 0.0,
                    }
                    for prompt in prompts
                ]
            result["concepts"] = concepts
            result["embedding_ms"] = embedding_ms
            result["latency_ms"] = (time.perf_counter() - started) * 1000
            results.append(result)
        print(
            json.dumps(
                {"op": "result", "request_id": request["request_id"], "views": results}
            ),
            flush=True,
        )


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Use SemanticPair from Python; worker option is --worker")
    _worker()
