"""Causal, paired RGB Temporal-MASt3R inference in an owned Thor worker.

The only observations are original chest/wrist JPEGs, measured K/T and q16
(left 7, right 7, right finger 1, left finger 1). No depth or GT enters this
interface. Geometry/free-ray labels derive from learned RGB pointmaps and never
establish clearance. The trained recurrent head and decoder tail are used as-is.
"""

import argparse
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sim3d.semantic import MAX_LINE, SemanticPair, _identity
from sim3d.stereo import (
    BACKBONE_SHA,
    IMAGE,
    SSH,
    StereoError,
    _ThorLease,
    validate_pair,
)

HEAD_SHA = "5cd7d82fd3ae0bc7058c99d88e7f47119803eee22cf3b75305e87ad1f01f5670"
RUNTIME_SHA = "29bbb5a754371c34837d1228128a9a36a8ff02a86323070cc90fe94b4c63290d"
SOURCE_SHAS = {
    "joint.py": "a8e1c389020f8213ee790a33948c75e0719b12f423428d84b0ada259de63b6d4",
    "live.py": "ff0adaceb0fdbfa686467ade1f307db1d282cbd1e144c8d1fc589a08ec8ca124",
    "network.py": "15da87e62e14d5504e1b7d45ff1bafca4819b81e0c7069e902b5d5ddf104f918",
    "packed_cad.py": "da931c1a17fc860e3ee1690b91d899b993b807216934812a574694c0b1641f68",
    "rectify.py": "656e4b947c80afadc06e843a0288c226832fb89ff9e6e514185f4519f9134d5d",
    "volume.py": "2a651cf0427726070946524ebab59720d06abdd85090772cee62a263e8228e47",
}
LIVE_CPU_SHA = "066b93487737ba944a895f2b20b0d8228adfd97688cf51555ebc9a05933ab46e"
RIG_SHA = "2c3684e4229ba74df5d17de99e05e34bbfcd7166fe7ea9e87478b798b2da2d04"
CAD_SHA = "daf5e16c840aa93472d7bd57bbde5bdc2f15230ca0abbaadbd97c794569fbb80"
SHAPE = (48, 64, 32)
ORIGIN = (0.10, -0.44, 0.08)
VOXEL_M = 0.0125
MAX_OUTPUT = 8 * 1024 * 1024
MAX_ARRAY_BYTES = 4 * 1024 * 1024
FEATURE_GRID = (2, 60, 80)
FEATURE_DIM = 72
FEATURE_ARRAYS = {
    "descriptors": (FEATURE_DIM, np.dtype("float16")),
    "image_uv": (2, np.dtype("float32")),
    "pointmap_base": (3, np.dtype("float32")),
    "point_confidence": (None, np.dtype("float16")),
}
JOINT_NAMES = tuple(
    f"openarm_{side}_joint{i}" for side in ("left", "right") for i in range(1, 8)
) + ("openarm_right_finger_joint1", "openarm_left_finger_joint1")


class TemporalError(StereoError):
    """Invalid causal observations, scale, or Temporal worker evidence."""


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def joint_packet(q):
    q = np.asarray(q, dtype=np.float64)
    if q.shape != (16,) or not np.isfinite(q).all():
        raise TemporalError(
            "Expected finite q16: left7,right7,right_finger1,left_finger1"
        )
    packet = {"joint_names": list(JOINT_NAMES), "positions": q.tolist()}
    digest = hashlib.sha256(
        json.dumps(
            packet, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return {**packet, "q_sha256": digest}


def _view_identity(frame):
    return {**_identity(frame), "calibration_sha256": frame["calibration_sha256"]}


def provenance(hand_sha=None):
    return {
        **({"hand_head_sha256": hand_sha, "attention": "torch_sdpa_eval",
            "hand_readout_sha256": {name: _sha(Path(__file__).with_name(name))
                                    for name in ("hand_voxels.py", "hand_rays.py", "hand_presence.py", "hand_extent.py")}}
           if hand_sha else {}),
        "head_sha256": HEAD_SHA,
        "backbone_sha256": BACKBONE_SHA,
        "runtime_sha256": RUNTIME_SHA,
        "runtime_source_sha256": SOURCE_SHAS,
        "runtime_effective_sha256": {**SOURCE_SHAS, "live.py": LIVE_CPU_SHA},
        "runtime_patch": "live.rgb_features true_shape metadata device=cuda -> cpu only",
        "rig_sha256": RIG_SHA,
        "robot_link_samples_sha256": CAD_SHA,
        "module_sha256": _sha(__file__),
        "transport_sha256": {
            name: _sha(Path(__file__).with_name(name))
            for name in ("semantic.py", "stereo.py")
        },
        "mode": "rgb",
        "class_names": ["empty", "static", "target"],
        "shape": list(SHAPE),
        "origin_m": list(ORIGIN),
        "voxel_m": VOXEL_M,
        "joint_names": list(JOINT_NAMES),
        "geometry_source": "learned_rgb_pointmaps_with_calibrated_baseline_scale",
        "optional_feature_source": "24 DPT channels and fixed 48-D projection of shared encoder tokens",
        "clearance_claim": False,
    }


class SequenceState:
    """Watermarks survive failed inference; only an explicit new session clears them."""

    def __init__(self, session_id, reason="session_start"):
        self.session_id = session_id
        self.camera_ids = None
        self.last_stamps = None
        self.has_memory = False
        self.reset_reason = reason

    def fail(self, reason):
        self.has_memory = False
        self.reset_reason = reason

    def admit(self, frames):
        cameras = [f["camera_id"] for f in frames]
        stamps = [f["stamp_ns"] for f in frames]
        if len(frames) != 2:
            raise TemporalError("Missing paired camera")
        if self.camera_ids is not None and cameras != self.camera_ids:
            raise TemporalError("Camera ordering changed within Temporal session")
        if self.last_stamps is not None and any(
            now <= old for now, old in zip(stamps, self.last_stamps)
        ):
            raise TemporalError("Both camera stamps must increase strictly")
        record = {
            "session_id": self.session_id,
            "previous_stamps_ns": self.last_stamps,
            "stamps_ns": stamps,
            "memory_reused": self.has_memory,
            "reset_reason": self.reset_reason,
        }
        self.camera_ids, self.last_stamps = cameras, stamps
        return record

    def success(self):
        self.has_memory, self.reset_reason = True, None


def metric_scale_audit(raw, conf, K, transforms):
    """Mirror the pinned scale-fit support gate and reject its silent 1.0 fallback."""
    raw, conf = np.asarray(raw), np.asarray(conf)
    if raw.ndim != 3 or raw.shape[-1] != 3 or conf.shape != raw.shape[:2]:
        raise TemporalError("Invalid metric-scale pointmap shape")
    if not np.isfinite(raw).all() or not np.isfinite(conf).all():
        raise TemporalError("Non-finite metric-scale pointmap")
    y, x = np.mgrid[: raw.shape[0], : raw.shape[1]]
    rays = np.stack(
        [(2 * x - K[0, 2]) / K[0, 0], (2 * y - K[1, 2]) / K[1, 1], np.ones_like(x)], -1
    )
    relative = np.linalg.inv(transforms[0]) @ transforms[1]
    rays = rays @ relative[:3, :3].T
    p = np.cross(raw.astype(np.float32), rays)
    c = np.cross(relative[:3, 3], rays)
    denom = (p * p).sum(-1)
    factors = (p * c).sum(-1) / np.maximum(denom, 1e-8)
    keep = (
        (conf >= np.quantile(conf, 0.65))
        & (denom > 1e-4)
        & (factors > 0.16)
        & (factors < 6)
    )
    count = int(keep.sum())
    if count < 32:
        raise TemporalError(
            f"metric_scale invalid: {count} support points < 32; fallback forbidden"
        )
    return {
        "scale": float(np.median(factors[keep])),
        "valid_points": count,
        "fallback": False,
    }


def _evidence(geometry, classes):
    return np.select(
        [geometry[0] > 76, geometry[15] > 76, classes > 0, geometry[1] > 0],
        [1, 2, 3, 4],
        default=0,
    ).astype(np.uint8)


def validate_arrays(arrays, frames):
    specs = {
        "geometry": ((19, *SHAPE), np.dtype("uint8")),
        "classes": (SHAPE, np.dtype("uint8")),
        "evidence": (SHAPE, np.dtype("uint8")),
        "probability": ((3, *SHAPE), np.dtype("float16")),
        "T": ((2, 4, 4), np.dtype("float64")),
        "K": ((2, 3, 3), np.dtype("float64")),
    }
    if set(arrays) != set(specs):
        raise TemporalError("Unexpected Temporal array fields")
    for key, (shape, dtype) in specs.items():
        a = arrays[key]
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise TemporalError(f"Invalid Temporal array: {key}")
    probability = arrays["probability"].astype(np.float32)
    if (
        (probability < 0).any()
        or (probability > 1).any()
        or not np.allclose(probability.sum(0), 1, atol=0.002)
    ):
        raise TemporalError("Invalid Temporal class probabilities")
    # Quantization may tie adjacent float16 probabilities; accept only maxima.
    chosen = np.take_along_axis(
        probability, arrays["classes"][None].clip(0, 2), axis=0
    )[0]
    if (arrays["classes"] > 2).any() or (chosen < probability.max(0)).any():
        raise TemporalError("Temporal class/probability mismatch")
    if not np.array_equal(
        arrays["evidence"], _evidence(arrays["geometry"], arrays["classes"])
    ):
        raise TemporalError("Temporal geometry/evidence mismatch")
    validate_cameras(arrays, frames)


def validate_cameras(arrays, frames):
    for name, size in (("K", 3), ("T", 4)):
        a = arrays[name]
        if a.shape != (2, size, size) or a.dtype != np.float64 or not np.isfinite(a).all():
            raise TemporalError("Invalid camera arrays")
    if not np.array_equal(
        arrays["T"], np.stack([f["base_from_optical"] for f in frames])
    ):
        raise TemporalError("Temporal output used stale camera poses")
    focal = 160.0 / np.tan(np.deg2rad(25.0))
    virtual = np.array([[focal, 0, 160], [0, focal, 120], [0, 0, 1.0]])
    if not np.allclose(arrays["K"], np.stack([virtual, virtual]), atol=1e-10):
        raise TemporalError("Temporal virtual calibration mismatch")


def shared_features(arrays, *, geometry_only=False):
    """Separate the optional descriptor output from the existing volume protocol."""
    features = {}
    for key, (channels, dtype) in FEATURE_ARRAYS.items():
        if geometry_only and key == "descriptors":
            continue
        value = arrays.pop(key, None)
        expected = FEATURE_GRID if channels is None else (*FEATURE_GRID, channels)
        if value is None or value.shape != expected or value.dtype != dtype:
            raise TemporalError(f"Invalid shared Temporal feature: {key}")
        if not np.isfinite(value).all():
            raise TemporalError(f"Non-finite shared Temporal feature: {key}")
        features[key] = value
    return features


def scene_packet(arrays, occupied):
    """Only the current surface, hand cells and pouch support are needed by RViz."""
    geo = arrays["geometry"]
    surface = geo[0] > 76
    # Keep all pointmap samples for print registration and all class-2 candidates
    # used by PouchTrack, including candidates behind the measured surface.
    return {
        **{k: arrays[k] for k in ("K", "T", "image_uv", "pointmap_base", "point_confidence")},
        "surface_ijk": np.argwhere(surface).astype("u1"),
        "surface_values": np.column_stack((geo[0, surface], geo[4:7, surface].T,
                                            arrays["classes"][surface])),
        "target_ijk": np.argwhere(arrays["probability"][2] >= .60).astype("u1"),
        "hand_ijk": occupied.astype("u1"),
    }


def validate_scene(arrays, frames, hand):
    from sim3d.hand_voxels import ORIGIN as hand_origin, SHAPE as hand_shape

    if set(arrays) != {"K", "T", "surface_ijk", "surface_values", "target_ijk", "hand_ijk"}:
        raise TemporalError("Unexpected scene packet fields")
    validate_cameras(arrays, frames)
    for name, shape in (("surface_ijk", SHAPE), ("target_ijk", SHAPE), ("hand_ijk", hand_shape)):
        cells = arrays[name]
        if (cells.dtype != np.uint8 or cells.ndim != 2 or cells.shape[1] != 3
                or len(cells) > np.prod(shape) or np.any(cells >= shape)):
            raise TemporalError("Invalid scene indices: " + name)
        flat = np.ravel_multi_index(cells.T, shape)
        if np.any(flat[1:] <= flat[:-1]):
            raise TemporalError("Scene cells must be unique and ordered")
    values = arrays["surface_values"]
    if (values.shape != (len(arrays["surface_ijk"]), 5) or values.dtype != np.uint8
            or np.any(values[:, 0] <= 76) or np.any(values[:, 4] > 2)):
        raise TemporalError("Invalid surface evidence")
    if (not isinstance(hand, dict) or hand.get("voxels") != len(arrays["hand_ijk"])
            or not isinstance(hand.get("boxes_m"), list)):
        raise TemporalError("Hand and point cloud disagree")
    points = hand_origin + (arrays["hand_ijk"] + .5) * VOXEL_M
    for bound in hand["boxes_m"]:
        box = np.asarray(bound, dtype=np.float64)
        if (box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[1] <= box[0])
                or not len(arrays["hand_ijk"])):
            raise TemporalError("Invalid hand extent")
        # A marker may enclose a subset of cells for a particular hand. All
        # six faces still have to be supported by that response's voxel grid.
        inside = points[np.all((box[0] <= points) & (points <= box[1]), axis=1)]
        if len(inside) < 6 or not np.allclose(
            box, [inside.min(0) - VOXEL_M / 2, inside.max(0) + VOXEL_M / 2], atol=1e-7, rtol=0
        ):
            raise TemporalError("Hand extent not supported by E cells")


def _decode_arrays(payload, *, features=False):
    if not isinstance(payload, str) or len(payload) > MAX_OUTPUT:
        raise TemporalError("Oversized Temporal arrays")
    raw = base64.b64decode(payload, validate=True)
    extra = 3 if features in ("rgbd", "hand", "hand_train") else len(FEATURE_ARRAYS) if features is True else 0
    expected = {"hand_train": 3, "hand": 2, "hand_box": 2, "scene_hand": 9}.get(features, 6)
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        members = archive.infolist()
        if (
            len(members) != expected + extra
            or sum(f.file_size for f in members)
            > MAX_ARRAY_BYTES + int(bool(features)) * 512 * 1024
        ):
            raise TemporalError("Oversized expanded Temporal arrays")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


class _TemporalLease(_ThorLease):
    def __init__(self, head_checkpoint, hand_checkpoint):
        super().__init__()
        self.name = f"openarm-temporal-pair-{uuid.uuid4().hex}"
        self.head_checkpoint = Path(head_checkpoint).resolve()
        self.hand_checkpoint = hand_checkpoint

    def prepare(self):
        from single import station

        vendor, runtime, backbone = station.temporal_sources()
        if (
            backbone != BACKBONE_SHA
            or runtime.name != RUNTIME_SHA
            or _sha(self.head_checkpoint) != HEAD_SHA
        ):
            raise TemporalError("Unexpected RGB Temporal runtime/head checkpoint")
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            archive.add(vendor, "vendor")
            archive.add(self.head_checkpoint, "weights/mast3r_joint_rgb.pt")
            if self.hand_checkpoint:
                archive.add(self.hand_checkpoint, "weights/hand-readout.pt")
                for name in ("hand_voxels.py", "hand_rays.py", "hand_presence.py", "hand_extent.py"):
                    archive.add(Path(__file__).with_name(name), f"task/sim3d/{name}")
            for name, expected in SOURCE_SHAS.items():
                source = (runtime / "src" / name).read_bytes()
                if hashlib.sha256(source).hexdigest() != expected:
                    raise TemporalError(f"Temporal source changed: {name}")
                if name == "live.py":
                    old = b'shape=torch.tensor([[384,512]],dtype=torch.int32,device="cuda")'
                    new = b'shape=torch.tensor([[384,512]],dtype=torch.int32,device="cpu")'
                    if source.count(old) != 1:
                        raise TemporalError(
                            "Cannot apply sole CPU true_shape metadata patch"
                        )
                    source = source.replace(old, new)
                    if hashlib.sha256(source).hexdigest() != LIVE_CPU_SHA:
                        raise TemporalError("Unexpected effective live.py")
                info = tarfile.TarInfo(f"src/{name}")
                info.size, info.mode = len(source), 0o644
                archive.addfile(info, io.BytesIO(source))
            for name in ("semantic.py", "stereo.py", "temporal_pair.py"):
                archive.add(Path(__file__).with_name(name), f"task/sim3d/{name}")
        self.stage = subprocess.check_output(
            [*SSH, "umask 077; mktemp -d /tmp/openarm-temporal-pair-XXXXXXXX"],
            text=True,
            timeout=12,
        ).strip()
        if not re.fullmatch(r"/tmp/openarm-temporal-pair-[A-Za-z0-9]{8}", self.stage):
            self.stage = None
            raise TemporalError("Unexpected Thor Temporal staging path")
        subprocess.run(
            [*SSH, shlex.join(["tar", "-xmzf", "-", "-C", self.stage])],
            input=stream.getvalue(),
            check=True,
            timeout=45,
        )
        docker = [
            "docker",
            "run",
            "--rm",
            "--init",
            "-i",
            "--name",
            self.name,
            "--pull",
            "never",
            "--network",
            "none",
            "--runtime",
            "nvidia",
            "--user",
            "1000:1000",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-e",
            "XDG_CACHE_HOME=/tmp/openarm-temporal-cache",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "OPENARM_ROPE_FP32=1",
            "-e",
            "PYTHONPATH=/task:/probe/src:/opt/single-deps:/vendor:/vendor/dust3r",
            "-e",
            "OPENARM_RECON_RESULTS=/probe/weights",
            "-v",
            f"{self.stage}/vendor:/vendor:ro",
            "-v",
            f"{self.stage}/task:/task:ro",
            "-v",
            f"{self.stage}/src:/probe/src:ro",
            "-v",
            f"{self.stage}/weights:/probe/weights:ro",
            "--entrypoint",
            "python3",
            IMAGE,
            "-u",
            "/task/sim3d/temporal_pair.py",
            "--worker",
        ]
        cleanup = (
            shlex.join(["docker", "rm", "-f", self.name])
            + " >/dev/null 2>&1; "
            + shlex.join(["rm", "-rf", "--", self.stage])
        )
        return [*SSH, f"trap {shlex.quote(cleanup)} EXIT; {shlex.join(docker)}"]


class TemporalPair(SemanticPair):
    """Original JPEG pair + q16 -> trained recurrent geometry and class evidence."""

    def __init__(
        self,
        *,
        worker_command=None,
        head_checkpoint=None,
        hand_checkpoint=None,
        startup_timeout=180,
        timeout=60,
    ):
        super().__init__(
            worker_command=worker_command or ["false"],
            startup_timeout=startup_timeout,
            timeout=timeout,
        )
        head = (
            head_checkpoint
            or os.environ.get("OPENARM_TEMPORAL_RGB_HEAD")
            or (
                Path(__file__).resolve().parents[3]
                / "openarm-temporal-mast3r/weights/mast3r_joint_rgb.pt"
            )
        )
        if (not head_checkpoint and not os.environ.get("OPENARM_TEMPORAL_RGB_HEAD")
                and not Path(head).exists()):
            head = Path.home() / ".cache/openarm-multimodal/head/mast3r_joint_rgb.pt"
        hand = Path(hand_checkpoint).resolve() if hand_checkpoint else None
        hand_sha = _sha(hand) if hand else None
        self._lease = None if worker_command else _TemporalLease(head, hand)
        self._state = SequenceState(uuid.uuid4().hex)
        self._expected_model = provenance(hand_sha)

    def _reader(self):
        while True:
            line = self._process.stdout.readline(MAX_OUTPUT + 1)
            self._lines.put(line if len(line) <= MAX_OUTPUT else b"")
            if not line or len(line) > MAX_OUTPUT:
                return

    def start(self):
        with self._lock:
            if self._closed:
                raise TemporalError("TemporalPair is closed")
            if self._process is not None:
                return self
            self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 - close owns it
            try:
                if self._lease:
                    self.command = self._lease.prepare()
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
                    or ready.get("model") != self._expected_model
                ):
                    raise TemporalError(
                        "Temporal checkpoint/runtime handshake mismatch"
                    )
                self.model = ready["model"]
                return self
            except Exception as exc:
                self._stderr.seek(0)
                detail = self._stderr.read()[-4000:].decode(errors="replace")
                self.close()
                raise TemporalError(
                    f"Cannot start Temporal worker: {exc}\n{detail}"
                ) from exc

    def close(self):
        try:
            super().close()
        finally:
            if self._lease:
                self._lease.close()

    def _send(self, payload):
        wire = json.dumps(payload, allow_nan=False).encode() + b"\n"
        if len(wire) > MAX_LINE:
            raise TemporalError("Temporal request exceeds transport limit")
        self._process.stdin.write(wire)
        self._process.stdin.flush()

    def _request(self, payload):
        regions = payload.get("hand_boxes")
        if callable(regions):
            # Start the backbone while MediaPipe analyses this same pair.
            self._send({**payload, "hand_boxes": "pending"})
            self._send(dict(op="regions", request_id=payload["request_id"],
                            stamps=payload["sequence"]["stamps_ns"], boxes=regions()))
        else:
            self._send(payload)
        result = self._receive(self.timeout)
        if result.get("request_id") != payload["request_id"]:
            raise TemporalError("Temporal response request mismatch")
        return result

    def _reset_memory(self, reason, *, new_session=False):
        if new_session:
            self._state = SequenceState(uuid.uuid4().hex, reason)
        else:
            self._state.fail(reason)
        if self._process is not None and not self._closed:
            result = self._request(
                {
                    "op": "reset",
                    "request_id": uuid.uuid4().hex,
                    "session_id": self._state.session_id,
                    "reason": reason,
                    "new_session": new_session,
                }
            )
            if (
                result.get("op") != "reset"
                or result.get("session_id") != self._state.session_id
            ):
                raise TemporalError("Temporal memory reset not acknowledged")

    def reset(self, reason="explicit_reset"):
        """Start a fresh session; no recurrent memory or timestamp survives."""
        if not isinstance(reason, str) or not reason or len(reason) > 160:
            raise TemporalError("Invalid Temporal reset reason")
        with self._lock:
            try:
                self._reset_memory(reason, new_session=True)
            except Exception:
                self.close()
                raise

    def chest_depth(self, previous, current):
        """Thor's relative optical Z on two chronological frames from the fixed camera."""
        from sim3d.semantic import _jpeg_shape
        from sim3d.stereo import RAW_HW, calibration

        k, _ = calibration(current["K"], np.eye(4))
        if (not 0 < current["stamp_ns"] - previous["stamp_ns"] <= 1_000_000_000
                or not np.array_equal(k, previous["K"])):
            raise TemporalError("Chest frames must share calibration and be less than one second apart")
        frames = []
        for f in (current, previous):
            identity = _identity(f)
            if identity["camera_id"] != "chest" or tuple(_jpeg_shape(f["jpeg"], identity)) != RAW_HW:
                raise TemporalError("Invalid fixed-chest frame")
            frames.append(dict(**identity, jpeg=base64.b64encode(f["jpeg"]).decode()))
        with self._lock:
            self.start()
            result = self._request(dict(op="chest", request_id=uuid.uuid4().hex, views=frames, K=k.tolist()))
        if result.get("views") != [_identity(f) for f in (current, previous)] or result.get("op") != "chest":
            raise TemporalError("Chest pointmap does not match the input exposures")
        data = base64.b64decode(result["optical_z"], validate=True)
        if len(data) != 120*160*4:
            raise TemporalError("Invalid chest pointmap size")
        return np.frombuffer(data, "<f4").reshape(120, 160)

    def infer(self, views, q, *, features=False, hand_boxes=None):
        if features not in (False, True, "rgbd", "hand", "hand_train", "hand_box", "scene_hand"):
            raise TemporalError("Invalid Temporal output profile")
        if features in ("hand_box", "scene_hand") and hand_boxes is None:
            raise TemporalError("Compact hand output requires hand regions")
        with self._lock:
            try:
                frames = validate_pair(views)
                joints = joint_packet(q)
                sequence = self._state.admit(frames)
            except Exception as exc:
                try:
                    self._reset_memory(f"input_rejected:{type(exc).__name__}")
                except Exception:  # noqa: BLE001 - failed reset must kill owned transport
                    self.close()
                raise TemporalError(f"Temporal input rejected: {exc}") from exc
            packets = [
                dict(
                    **_view_identity(f),
                    K=f["K"].tolist(),
                    base_from_optical=f["base_from_optical"].tolist(),
                    jpeg_b64=base64.b64encode(f["jpeg"]).decode(),
                )
                for f in frames
            ]
            started = time.perf_counter()
            try:
                self.start()
                result = self._request(
                    {
                        "op": "infer",
                        "request_id": uuid.uuid4().hex,
                        "views": packets,
                        "joints": joints,
                        "sequence": sequence,
                        **({"features": features} if features else {}),
                        **({"hand_boxes": hand_boxes} if hand_boxes is not None else {}),
                    }
                )
                if (
                    result.get("op") != "result"
                    or result.get("views") != [_view_identity(f) for f in frames]
                    or result.get("q_sha256") != joints["q_sha256"]
                    or result.get("sequence") != sequence
                    or result.get("model") != self.model
                ):
                    raise TemporalError(
                        "Temporal response source/calibration/joint/sequence identity mismatch"
                    )
                if result.get("clearance_claim") is not False:
                    raise TemporalError(
                        "Learned Temporal occupancy cannot establish clearance"
                    )
                if (
                    result.get("processed") is False
                    and isinstance(result.get("failure"), str)
                    and result["failure"]
                ):
                    if result.get("memory_reset") is not True or "arrays_npz" in result:
                        raise TemporalError(
                            "Failed Temporal inference retained memory or arrays"
                        )
                    self._state.fail("inference_failure")
                    return {
                        **result,
                        "geometry": None,
                        "classes": None,
                        "probability": None,
                        "evidence": None,
                        "elapsed_ms": (time.perf_counter() - started) * 1000,
                    }
                if (
                    result.get("processed") is not True
                    or result.get("failure") is not None
                ):
                    raise TemporalError("Ambiguous Temporal processing state")
                scale = result.get("metric_scale", {})
                if (
                    scale.get("fallback") is not False
                    or type(scale.get("valid_points")) is not int
                    or scale["valid_points"] < 32
                    or not isinstance(scale.get("scale"), (int, float))
                    or not np.isfinite(scale["scale"])
                    or not 0.16 < scale["scale"] < 6
                ):
                    raise TemporalError("Temporal metric scale invalid or fallback")
                arrays = _decode_arrays(result.pop("arrays_npz"), features=features)
                feature_arrays = (
                    shared_features(arrays, geometry_only=features in ("rgbd", "hand", "hand_train", "scene_hand"))
                    if features and features != "hand_box"
                    else {}
                )
                if features == "scene_hand":
                    validate_scene(arrays, frames, result.get("hand_geometry"))
                elif features in ("hand", "hand_train", "hand_box"):
                    if features == "hand_train":
                        decoder = arrays.pop("decoder", None)
                        if (decoder is None or decoder.shape != (12, *SHAPE)
                                or decoder.dtype != np.float16 or not np.isfinite(decoder).all()):
                            raise TemporalError("Invalid 3D decoder features")
                        feature_arrays["decoder"] = decoder
                    if set(arrays) != {"K", "T"}:
                        raise TemporalError("Unexpected hand camera fields")
                    validate_cameras(arrays, frames)
                else:
                    validate_arrays(arrays, frames)
                self._state.success()
                return {
                    **result,
                    **arrays,
                    **feature_arrays,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                }
            except Exception as exc:
                self._state.fail("transport_failure")
                self.close()
                if isinstance(exc, TemporalError):
                    raise
                raise TemporalError(f"Temporal inference failed: {exc}") from exc


def _emit(payload):
    line = json.dumps(payload, allow_nan=False)
    if len(line.encode()) + 1 > MAX_OUTPUT:
        raise TemporalError("Oversized Temporal worker output")
    print(line, flush=True)


@contextlib.contextmanager
def capture_dpt(model, *, descriptors=True):
    """Expose existing DPT heads while the causal decoder runs once."""
    import torch
    import torch.nn.functional as F

    original = model.backbone._downstream_head
    captured = {}

    def capture(index, tokens, shape):
        output = original(index, tokens, shape)

        def sample(tensor):
            data = F.interpolate(
                tensor.permute(0, 3, 1, 2).float(),
                (240, 320),
                mode="bilinear",
                align_corners=False,
            )
            return data[0, :, ::4, ::4].permute(1, 2, 0).cpu().numpy()

        captured[index] = {
            "xyz": sample(output["pts3d"]),
            "conf": sample(output["conf"][..., None])[..., 0],
        }
        if descriptors:
            encoded = tokens[0].float()
            if encoded.ndim != 3 or encoded.shape[:2] != (1, 24 * 32):
                raise TemporalError("Unexpected MASt3R encoder token grid")
            width = encoded.shape[-1]
            rng = np.random.default_rng(24)
            matrix = rng.standard_normal((width, FEATURE_DIM - 24)) / np.sqrt(width)
            pooled = F.layer_norm(encoded, (width,)) @ torch.as_tensor(
                matrix, device=encoded.device, dtype=encoded.dtype
            )
            encoded_grid = pooled.reshape(1, 24, 32, FEATURE_DIM - 24)
            captured[index]["desc"] = np.concatenate(
                (sample(output["desc"]), sample(encoded_grid)), axis=-1
            )
        return output

    model.backbone._downstream_head = capture
    try:
        yield captured
    finally:
        model.backbone._downstream_head = original


def paired_regions(message, request):
    if (message.get("op") != "regions" or message.get("request_id") != request["request_id"]
            or message.get("stamps") != request["sequence"]["stamps_ns"]):
        raise TemporalError("Hand regions do not belong to this exposure pair")
    return message["boxes"]


def _paired_attention(module, query, *args):
    """Inference-only SDPA for the pinned CroCo blocks. Keep both RoPE positions."""
    from torch.nn.functional import scaled_dot_product_attention

    batch, length, width = query.shape
    heads = module.num_heads
    if len(args) == 1:
        qpos = kpos = args[0]
        q, k, v = module.qkv(query).reshape(batch, length, 3, heads, width//heads).transpose(1, 3).unbind(2)
    else:
        key, value, qpos, kpos = args
        q, k, v = (proj(x).reshape(batch, x.shape[1], heads, width//heads).transpose(1, 2)
                   for proj, x in zip((module.projq, module.projk, module.projv), (query, key, value)))
    if module.rope is not None:
        q = module.rope(q, qpos)
        k = module.rope(k, kpos)
    out = scaled_dot_product_attention(q, k, v, scale=module.scale)
    return module.proj_drop(module.proj(out.transpose(1, 2).reshape(batch, length, width)))


def _fuse_attention(backbone):
    from types import MethodType

    count = 0
    for block in (*backbone.enc_blocks, *backbone.dec_blocks, *backbone.dec_blocks2):
        for layer in (block.attn, getattr(block, "cross_attn", None)):
            if layer is None:
                continue
            if layer.training or type(layer).__name__ not in ("Attention", "CrossAttention"):
                raise TemporalError("Unexpected attention implementation")
            layer.forward = MethodType(_paired_attention, layer)
            count += 1
    return count


def _worker():
    with contextlib.redirect_stdout(sys.stderr):
        import live
        import torch
        import volume
        from rectify import K, maps

        for name, expected in provenance()["runtime_effective_sha256"].items():
            if _sha(Path(live.__file__).with_name(name)) != expected:
                raise TemporalError(f"Temporal runtime SHA mismatch: {name}")
        if (
            _sha(os.environ["MAST3R_WEIGHTS"]) != BACKBONE_SHA
            or _sha(Path(os.environ["OPENARM_RECON_RESULTS"]) / "mast3r_joint_rgb.pt")
            != HEAD_SHA
        ):
            raise TemporalError("Temporal checkpoint SHA mismatch")
        if (
            _sha(os.environ["OPENARM_RIG_FILE"]) != RIG_SHA
            or _sha(os.environ["OPENARM_LINK_SAMPLES"]) != CAD_SHA
        ):
            raise TemporalError("Temporal rig/CAD SHA mismatch")
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        model = live.CameraReconstructor("rgb", Path(os.environ["MAST3R_WEIGHTS"]))
        if (
            model.ck["mode"] != "rgb"
            or model.ck.get("comparison") is not None
            or tuple(model.ck["shape"]) != SHAPE
            or not np.allclose(model.ck["origin_m"], ORIGIN)
            or model.ck["voxel_m"] != VOXEL_M
        ):
            raise TemporalError("Unexpected trained RGB head grid")
        model.net.requires_grad_(False)
        model.reset()
        original_scale = volume.metric_scale
        scale_log = []

        def audited_scale(raw, conf, intrinsics, transforms):
            report = metric_scale_audit(raw, conf, intrinsics, transforms)
            scale = original_scale(raw, conf, intrinsics, transforms)
            if scale != report["scale"]:
                raise TemporalError("Pinned metric-scale implementation changed")
            scale_log.append(report)
            return scale

        volume.metric_scale = audited_scale
    checkpoint = Path(os.environ["OPENARM_RECON_RESULTS"]) / "hand-readout.pt"
    hand_head = hand_rays = completion = None
    if checkpoint.is_file():
        from sim3d.hand_voxels import CHANNELS, make_head

        _fuse_attention(model.backbone)

        hand_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (hand_state["scene_head_sha256"] != HEAD_SHA or hand_state["channels"] != CHANNELS
                or not 0 < hand_state["threshold"] < 1):
            raise TemporalError("Hand readout does not match the RGB decoder")
        hand_head = make_head().cuda().eval().requires_grad_(False)
        hand_head.load_state_dict(hand_state["state"])
        if "rgb_ray_depth" in hand_state:
            from sim3d.hand_rays import RGBHandRays

            hand_rays = RGBHandRays(hand_state["rgb_presence"], hand_state["rgb_ray_depth"], "cuda")
        if "hand_completion" in hand_state:
            from sim3d.hand_extent import CompleteHandBox

            completion = CompleteHandBox(hand_state["rgb_presence"], hand_state["hand_completion"], "cuda")
    metadata = provenance(_sha(checkpoint) if hand_head is not None else None)
    _emit({"op": "ready", "model": metadata})
    state = None
    while True:
        line = sys.stdin.buffer.readline(MAX_LINE + 1)
        if not line:
            return
        if len(line) > MAX_LINE:
            raise TemporalError("Oversized Temporal request")
        request = json.loads(line)
        if request.get("op") == "shutdown":
            return
        if request.get("op") == "chest":
            from sim3d.semantic import _jpeg_shape
            from sim3d.stereo import RAW_HW, calibration

            k, _ = calibration(request["K"], np.eye(4))
            mx, my = maps(tuple(k.ravel()), (), "")
            images = []
            for frame in request["views"]:
                identity = _identity(frame)
                jpeg = base64.b64decode(frame["jpeg"], validate=True)
                if identity["camera_id"] != "chest" or tuple(_jpeg_shape(jpeg, identity)) != RAW_HW:
                    raise TemporalError("Invalid Thor chest input")
                images.append(cv2.remap(np.asarray(Image.open(io.BytesIO(jpeg)).convert("RGB")), mx, my, cv2.INTER_LINEAR))
            if len(images) != 2 or not 0 < request["views"][0]["stamp_ns"] - request["views"][1]["stamp_ns"] <= 1_000_000_000:
                raise TemporalError("Invalid fixed-chest exposure interval")
            with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
                _, frozen = model.rgb_features(np.stack(images))
                z = frozen["raw"][0, :, :, 2]
                z = np.where((frozen["raw_conf"][0] > 1.) & np.isfinite(z) & (z > 0), z, 0).astype("<f4")
            _emit(dict(op="chest", request_id=request["request_id"], views=[_identity(f) for f in request["views"]],
                       optical_z=base64.b64encode(z.tobytes()).decode()))
            continue
        if request.get("op") == "reset":
            model.reset()
            if state is None or request.get("new_session") is True:
                state = SequenceState(request["session_id"], request["reason"])
            elif state.session_id != request["session_id"]:
                raise TemporalError("Temporal reset session mismatch")
            else:
                state.fail(request["reason"])
            _emit(
                {
                    "op": "reset",
                    "request_id": request["request_id"],
                    "session_id": state.session_id,
                }
            )
            continue
        if request.get("op") != "infer":
            raise TemporalError("Unexpected Temporal request")
        response = {
            "op": "result",
            "request_id": request.get("request_id"),
            "views": [_view_identity(f) for f in request["views"]],
            "q_sha256": request["joints"]["q_sha256"],
            "sequence": request["sequence"],
            "model": metadata,
            "clearance_claim": False,
        }
        pending_regions = request.get("hand_boxes") == "pending"
        try:
            output_profile = request.get("features", False)
            hand_boxes = request.get("hand_boxes")
            if hand_boxes is not None and (hand_head is None or not output_profile):
                raise TemporalError("Hand readout requires its checkpoint and paired geometry")
            if output_profile not in (False, True, "rgbd", "hand", "hand_train", "hand_box", "scene_hand"):
                raise TemporalError("Invalid Temporal output profile")
            if output_profile in ("hand_box", "scene_hand") and hand_boxes is None:
                raise TemporalError("Compact hand output requires hand regions")
            frames = validate_pair(
                [
                    {**f, "jpeg": base64.b64decode(f["jpeg_b64"], validate=True)}
                    for f in request["views"]
                ]
            )
            if [_view_identity(f) for f in frames] != response["views"]:
                raise TemporalError("Temporal input calibration SHA mismatch")
            joints = joint_packet(request["joints"]["positions"])
            if joints != request["joints"]:
                raise TemporalError("Temporal q16 names/hash mismatch")
            if state is None:
                state = SequenceState(
                    request["sequence"]["session_id"],
                    request["sequence"]["reset_reason"],
                )
            if state.admit(frames) != request["sequence"]:
                raise TemporalError("Temporal causal sequence mismatch")
            scale_log.clear()
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                images, source_uv = [], []
                for frame in frames:
                    image = np.asarray(
                        Image.open(io.BytesIO(frame["jpeg"])).convert("RGB")
                    )
                    mx, my = maps(tuple(frame["K"].ravel()), (), "")
                    images.append(cv2.remap(image, mx, my, cv2.INTER_LINEAR))
                    if output_profile:
                        source_uv.append(
                            np.stack((mx[::4, ::4], my[::4, ::4]), axis=-1)
                        )
                images = np.stack(images)
                transforms = np.stack([f["base_from_optical"] for f in frames])
                intrinsics = np.stack([K, K])
                robot_points = model.cad.points(JOINT_NAMES, joints["positions"])
                started = time.perf_counter()
                previous_geometry, previous_features = model.geometry_memory, model.learned_memory
                if output_profile:
                    decoder = []
                    hook = None
                    if output_profile == "hand_train" or hand_boxes is not None:
                        hook = model.net.head.output[-1].register_forward_pre_hook(
                            lambda _, args: decoder.append(args[0][0].half().cpu().numpy())
                        )
                    try:
                        with capture_dpt(model, descriptors=output_profile is True) as dense:
                            logits, geometry, output_T = model._decode_views(
                                images, None, intrinsics, transforms, robot_points
                            )
                    finally:
                        if hook is not None:
                            hook.remove()
                    if set(dense) != {1, 2} or len(scale_log) != 1:
                        raise TemporalError("Missing shared DPT output")
                else:
                    logits, geometry, output_T = model._decode_views(
                        images, None, intrinsics, transforms, robot_points
                    )
                torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - started) * 1000
                probability = logits.softmax(0).cpu().numpy()
                classes = probability.argmax(0).astype(np.uint8)
                arrays = {
                    "geometry": geometry,
                    "classes": classes,
                    "probability": probability.astype(np.float16),
                    "evidence": _evidence(geometry, classes),
                    "T": np.asarray(output_T, np.float64),
                    "K": np.asarray(intrinsics, np.float64),
                }
                validate_arrays(arrays, frames)
                if len(scale_log) != 1:
                    raise TemporalError("Missing metric-scale audit")
                if output_profile:
                    projected = (
                        np.stack([dense[i]["xyz"] for i in (1, 2)])
                        * scale_log[0]["scale"]
                    )
                    projected = (
                        projected @ transforms[0, :3, :3].T + transforms[0, :3, 3]
                    )
                    arrays.update(
                        shared_features(
                            {
                                **(
                                    {
                                        "descriptors": np.stack(
                                            [dense[i]["desc"] for i in (1, 2)]
                                        ).astype("f2")
                                    }
                                    if output_profile is True
                                    else {}
                                ),
                                "image_uv": np.stack(source_uv).astype("f4"),
                                "pointmap_base": projected.astype("f4"),
                                "point_confidence": np.stack(
                                    [dense[i]["conf"] for i in (1, 2)]
                                ).astype("f2"),
                            },
                            geometry_only=output_profile in ("rgbd", "hand", "hand_train", "hand_box", "scene_hand"),
                        )
                    )
                hand_result = None
                if hand_boxes is not None:
                    from sim3d.hand_voxels import SCENE_START, localize, validate_boxes

                    if pending_regions:
                        line = sys.stdin.buffer.readline(MAX_LINE + 1)
                        pending_regions = False
                        hand_boxes = paired_regions(json.loads(line), request)
                    hand_boxes = validate_boxes(hand_boxes)
                    hand_inputs = {**arrays, "decoder": decoder[0]}
                    if hand_rays is not None:
                        hand_inputs, hand_boxes = hand_rays.evidence(hand_inputs, frames, hand_boxes)
                    hand_result, occupied = localize(
                        hand_head, hand_state["threshold"], hand_inputs, frames, hand_boxes,
                    )
                    if completion is not None and output_profile != "scene_hand":
                        hand_result = completion.complete(hand_inputs, frames, hand_boxes, hand_head,
                                                          hand_state["threshold"], hand_result)
                    # Skip this hand update without erasing fixed objects previously seen there.
                    local = occupied - SCENE_START
                    local = local[np.all((local >= 0) & (local < SHAPE), axis=1)]
                    if len(local):
                        mask = np.zeros(SHAPE, dtype=bool)
                        mask[tuple(local.T)] = True
                        columns = mask.ravel()
                        model.geometry_memory[:, columns] = (0 if previous_geometry is None
                                                            else previous_geometry[:, columns])
                        mask_gpu = torch.as_tensor(mask, device="cuda")
                        if previous_features is None:
                            model.learned_memory.masked_fill_(mask_gpu, 0)
                        else:
                            model.learned_memory = torch.where(mask_gpu, previous_features, model.learned_memory)
                buffer = io.BytesIO()
                if output_profile == "scene_hand":
                    np.savez(buffer, **scene_packet(arrays, occupied))
                elif output_profile == "hand_box":
                    np.savez(buffer, K=arrays["K"], T=arrays["T"])
                elif output_profile in ("hand", "hand_train"):
                    # The full volume was checked above. Keep hand inputs tied to this request.
                    hand_arrays = {key: arrays[key] for key in
                                   ("K", "T", "image_uv", "pointmap_base", "point_confidence")}
                    if output_profile == "hand_train":
                        hand_arrays["decoder"] = decoder[0]
                    if output_profile == "hand_train":
                        np.savez_compressed(buffer, **hand_arrays)
                    else:
                        np.savez(buffer, **hand_arrays)
                else:
                    np.savez_compressed(buffer, **arrays)
            result = dict(
                **response,
                processed=True,
                failure=None,
                metric_scale=scale_log[0],
                inference_ms=inference_ms,
                arrays_npz=base64.b64encode(buffer.getvalue()).decode(),
                **({"hand_geometry": hand_result} if hand_result is not None else {}),
            )
            _emit(result)
            state.success()
        except Exception as exc:  # noqa: BLE001 - worker boundary resets both recurrent states
            if pending_regions:
                # An earlier decode failure must consume its own region message.
                paired_regions(json.loads(sys.stdin.buffer.readline(MAX_LINE + 1)), request)
            model.reset()
            if state is not None:
                state.fail("inference_failure")
            _emit(
                dict(
                    **response,
                    processed=False,
                    failure=f"{type(exc).__name__}: {exc}",
                    memory_reset=True,
                    reset_reason_after="inference_failure",
                    worker_traceback=traceback.format_exc()[-4000:],
                )
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", required=True)
    parser.parse_args()
    _worker()
