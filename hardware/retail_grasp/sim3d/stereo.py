"""Frozen MASt3R reciprocal descriptors and calibrated sparse stereo evidence.

StereoPair consumes two original JPEG packets as SemanticPair does, plus each
camera's pinhole K and base_from_optical. Triangulation never uses learned depth,
current GT, LK, texture gates, or an assumption that unmatched pixels are free.
K must describe the supplied distortion-free 640x360 image. Native matching uses
the complete image resized to 512x288 with the half-pixel sampling convention.
Returned pixel_uv is always in the ORIGINAL images, for semantic-mask lookup.
Native dense pointmaps/confidences are also returned without scale correction or
confidence filtering. Both pointmaps use camera 0's optical frame; their model
scale is unverified and their coverage does not establish free space.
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
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sim3d.semantic import MAX_LINE, SemanticError, SemanticPair, _identity, _jpeg_shape

BACKBONE_SHA = "e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2"
RAW_HW = (360, 640)
NATIVE_HW = (288, 512)
MAX_SKEW_NS = 40_000_000
MIN_BASELINE_M = 0.030
SSH = [
    "ssh",
    "-T",
    "-x",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=5",
    "-o",
    "ServerAliveInterval=5",
    "-o",
    "ServerAliveCountMax=2",
    "thor",
]
IMAGE = "openarm-temporal-mast3r:thin-chest"


class StereoError(SemanticError):
    """Invalid calibration, sparse evidence, or stereo worker response."""


def calibration(K, pose):
    K, pose = np.asarray(K, float), np.asarray(pose, float)
    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or not np.allclose(K[2], [0, 0, 1], atol=1e-8)
        or K[0, 0] <= 0
        or K[1, 1] <= 0
        or np.linalg.det(K) <= 0
        or np.linalg.cond(K) > 1e8
    ):
        raise StereoError("Invalid pinhole intrinsics")
    if (
        pose.shape != (4, 4)
        or not np.isfinite(pose).all()
        or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-8)
        or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)
    ):
        raise StereoError("Invalid base_from_optical rigid transform")
    return K, pose


def calibration_sha(K, pose):
    return hashlib.sha256(
        json.dumps(
            {
                "K": np.asarray(K, float).tolist(),
                "base_from_optical": np.asarray(pose, float).tolist(),
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def resize_intrinsics(K, raw_hw=RAW_HW, native_hw=NATIVE_HW):
    scale = np.array(native_hw[::-1], float) / np.array(raw_hw[::-1], float)
    transform = np.diag([*scale, 1.0])
    transform[:2, 2] = (scale - 1) / 2
    return transform @ np.asarray(K, float)


def native_to_raw(uv, raw_hw=RAW_HW, native_hw=NATIVE_HW):
    scale = np.array(native_hw[::-1], float) / np.array(raw_hw[::-1], float)
    return (np.asarray(uv, float) + 0.5) / scale - 0.5


def native_image_shape(image_shape):
    """Fresh CPU shape metadata, following the official forward default.

    DPT uses these values as integer reshape dimensions. They must not be a
    long-lived CUDA tensor or be inferred from image content/descriptor values.
    """
    if tuple(image_shape) != (2, 3, *NATIVE_HW):
        raise StereoError("Unexpected native stereo image tensor dimensions")
    return np.array([image_shape[-2:]], dtype=np.int32)


def dense_metadata(views):
    """Official head2 points are expressed in view1, not in head2's camera."""
    return {
        "grid_hw": list(NATIVE_HW),
        "pointmap_fields": ["pred1.pts3d", "pred2.pts3d_in_other_view"],
        "grid_camera_ids": [view["camera_id"] for view in views],
        "point_frame_camera_id": views[0]["camera_id"],
        "point_frame": "first_camera_optical",
        "units": "native_model_scale_unverified",
        "metric_scale_verified": False,
        "confidence_threshold_applied": None,
        "pixel_uv_frame": "original_rgb_pixels",
    }


def validate_dense(arrays, metadata, views):
    """Validate schema/coordinate identity without changing predictions or gating."""
    if metadata != dense_metadata(views):
        raise StereoError("Dense pointmap frame/scale metadata mismatch")
    shapes = {
        "dense_pointmaps": (2, *NATIVE_HW, 3),
        "dense_conf": (2, *NATIVE_HW),
        "dense_desc_conf": (2, *NATIVE_HW),
        "dense_pixel_uv": (*NATIVE_HW, 2),
    }
    for key, shape in shapes.items():
        value = arrays.get(key)
        if (
            not isinstance(value, np.ndarray)
            or value.shape != shape
            or not np.issubdtype(value.dtype, np.floating)
        ):
            raise StereoError(f"Invalid native dense array: {key}")
    uv = np.stack(
        np.meshgrid(np.arange(NATIVE_HW[1]), np.arange(NATIVE_HW[0])), axis=-1
    )
    if not np.allclose(arrays["dense_pixel_uv"], native_to_raw(uv), atol=1e-5, rtol=0):
        raise StereoError("Dense grid does not map to original RGB pixels")


def validate_pair(views):
    if len(views) != 2:
        raise StereoError("Exactly two stereo camera packets are required")
    result = []
    for frame in views:
        identity = _identity(frame)
        if tuple(_jpeg_shape(frame.get("jpeg"), identity)) != RAW_HW:
            raise StereoError("Stereo requires complete 640x360 RGB images")
        K, pose = calibration(frame["K"], frame["base_from_optical"])
        result.append(
            {
                **identity,
                "jpeg": frame["jpeg"],
                "K": K,
                "base_from_optical": pose,
                "calibration_sha256": calibration_sha(K, pose),
            }
        )
    if result[0]["camera_id"] == result[1]["camera_id"]:
        raise StereoError("Stereo pair has duplicate camera identity")
    if abs(result[0]["stamp_ns"] - result[1]["stamp_ns"]) > MAX_SKEW_NS:
        raise StereoError("Stereo exposure skew exceeds 40 ms")
    centres = [r["base_from_optical"][:3, 3] for r in result]
    if np.linalg.norm(centres[0] - centres[1]) < MIN_BASELINE_M:
        raise StereoError("Stereo baseline is below 30 mm")
    return result


def triangulate(uv0, uv1, K0, K1, base_from_0, base_from_1, *, image_hw=NATIVE_HW):
    """Fixed geometric gates on native pixels, without GT or learned-depth scale.

    Quality arrays describe ALL correspondences, xyz_base only the accepted ones.
    No conclusion about free space follows from zero points or any rejection.
    """
    K0, T0 = calibration(K0, base_from_0)
    K1, T1 = calibration(K1, base_from_1)
    if np.linalg.norm(T0[:3, 3] - T1[:3, 3]) < MIN_BASELINE_M:
        raise StereoError("Stereo baseline is below 30 mm")
    a, b = np.asarray(uv0, float), np.asarray(uv1, float)
    if a.ndim != 2 or a.shape[1:] != (2,) or b.shape != a.shape:
        raise StereoError("Correspondence shapes must be matching Nx2 arrays")
    n = len(a)
    if not n:
        return {
            "xyz_base": np.empty((0, 3)),
            "keep": np.empty(0, bool),
            "epipolar_px": np.empty((0, 2)),
            "reprojection_px": np.empty((0, 2)),
            "ray_angle_deg": np.empty(0),
            "depth_m": np.empty((0, 2)),
            "border_ok": np.empty(0, bool),
        }
    finite = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    aa, bb = np.where(np.isfinite(a), a, 0), np.where(np.isfinite(b), b, 0)
    T = np.linalg.solve(T1, T0)
    R, t = T[:3, :3], T[:3, 3]
    cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    fundamental = np.linalg.inv(K1).T @ cross @ R @ np.linalg.inv(K0)
    ah, bh = np.column_stack([aa, np.ones(n)]), np.column_stack([bb, np.ones(n)])
    line0, line1 = bh @ fundamental, ah @ fundamental.T
    residual = abs(np.sum(bh * line1, axis=1))
    homogeneous = cv2.triangulatePoints(K0 @ np.eye(4)[:3], K1 @ T[:3], aa.T, bb.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        xyz = homogeneous[:, :3] / homogeneous[:, 3:]
        xyz1 = xyz @ R.T + t
        projection0, projection1 = xyz @ K0.T, xyz1 @ K1.T
        reprojection = np.column_stack(
            [
                np.linalg.norm(projection0[:, :2] / projection0[:, 2:] - aa, axis=1),
                np.linalg.norm(projection1[:, :2] / projection1[:, 2:] - bb, axis=1),
            ]
        )
        epipolar = np.column_stack(
            [
                residual / np.linalg.norm(line0[:, :2], axis=1),
                residual / np.linalg.norm(line1[:, :2], axis=1),
            ]
        )
        centre1 = -R.T @ t
        ray0 = xyz / np.linalg.norm(xyz, axis=1)[:, None]
        ray1 = (xyz - centre1) / np.linalg.norm(xyz - centre1, axis=1)[:, None]
        angle = np.degrees(np.arccos(np.clip(np.sum(ray0 * ray1, axis=1), -1, 1)))
    depth = np.column_stack([xyz[:, 2], xyz1[:, 2]])
    h, w = image_hw
    border = (
        (a >= 3).all(1)
        & (b >= 3).all(1)
        & (a < [w - 3, h - 3]).all(1)
        & (b < [w - 3, h - 3]).all(1)
    )
    keep = (
        finite
        & np.isfinite(xyz).all(1)
        & (epipolar <= 2).all(1)
        & (reprojection <= 2).all(1)
        & (angle >= 2)
        & (depth > 0.12).all(1)
        & (depth < 1.5).all(1)
        & border
    )
    return {
        "xyz_base": xyz[keep] @ T0[:3, :3].T + T0[:3, 3],
        "keep": keep,
        "epipolar_px": epipolar,
        "reprojection_px": reprojection,
        "ray_angle_deg": angle,
        "depth_m": depth,
        "border_ok": border,
    }


class _ThorLease:
    """Only own random-named scratch directory and inference container on Thor."""

    def __init__(self):
        self.stage = None
        self.name = f"openarm-stereo-{uuid.uuid4().hex}"

    def prepare(self):
        from single import station

        vendor, _, backbone = station.temporal_sources()
        if backbone != BACKBONE_SHA:
            raise StereoError("Unexpected frozen MASt3R checkpoint in runtime manifest")
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            archive.add(vendor, "vendor")
            for name in ("semantic.py", "stereo.py"):
                archive.add(Path(__file__).with_name(name), f"task/sim3d/{name}")
        self.stage = subprocess.check_output(
            [*SSH, "umask 077; mktemp -d /tmp/openarm-stereo-XXXXXXXX"],
            text=True,
            timeout=12,
        ).strip()
        if not re.fullmatch(r"/tmp/openarm-stereo-[A-Za-z0-9]{8}", self.stage):
            self.stage = None
            raise StereoError("Unexpected Thor stereo staging path")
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
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "-e",
            "HOME=/tmp",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "PYTHONPATH=/task:/vendor:/vendor/dust3r",
            "-v",
            f"{self.stage}/vendor:/vendor:ro",
            "-v",
            f"{self.stage}/task:/task:ro",
            "--entrypoint",
            "python3",
            IMAGE,
            "-u",
            "/task/sim3d/stereo.py",
            "--worker",
        ]
        cleanup = (
            shlex.join(["docker", "rm", "-f", self.name])
            + " >/dev/null 2>&1; "
            + shlex.join(["rm", "-rf", "--", self.stage])
        )
        return [*SSH, f"trap {shlex.quote(cleanup)} EXIT; {shlex.join(docker)}"]

    def close(self):
        if self.stage is not None:
            cleanup = (
                shlex.join(["docker", "rm", "-f", self.name])
                + " >/dev/null 2>&1; "
                + shlex.join(["rm", "-rf", "--", self.stage])
            )
            subprocess.run([*SSH, cleanup], check=True, timeout=15)
            self.stage = None


class StereoPair(SemanticPair):
    """CPU host transport, isolated Thor descriptor worker; use as a context manager."""

    def __init__(self, *, worker_command=None, startup_timeout=120, timeout=45):
        super().__init__(
            worker_command=worker_command or ["false"],
            startup_timeout=startup_timeout,
            timeout=timeout,
        )
        self._lease = None if worker_command else _ThorLease()
        self._module_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def start(self):
        with self._lock:
            if self._closed:
                raise StereoError("StereoPair is closed")
            if self._process is not None:
                return self
            self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 - close owns file lifetime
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
                    or ready.get("backbone_sha256") != BACKBONE_SHA
                    or ready.get("module_sha256") != self._module_sha
                    or ready.get("native_hw") != list(NATIVE_HW)
                ):
                    raise StereoError("Frozen stereo worker handshake mismatch")
                self.model = ready
                return self
            except Exception as exc:
                self._stderr.seek(0)
                detail = self._stderr.read()[-4000:].decode(errors="replace")
                self.close()
                raise StereoError(
                    f"Cannot start stereo worker: {exc}\n{detail}"
                ) from exc

    def close(self):
        try:
            super().close()
        finally:
            if self._lease:
                self._lease.close()

    def infer(self, views):
        frames = validate_pair(views)
        packets = [
            {
                **_identity(f),
                "calibration_sha256": f["calibration_sha256"],
                "K": f["K"].tolist(),
                "base_from_optical": f["base_from_optical"].tolist(),
                "jpeg_b64": base64.b64encode(f["jpeg"]).decode(),
            }
            for f in frames
        ]
        with self._lock:
            self.start()
            request_id = uuid.uuid4().hex
            payload = (
                json.dumps(
                    {"op": "infer", "request_id": request_id, "views": packets}
                ).encode()
                + b"\n"
            )
            if len(payload) > MAX_LINE:
                raise StereoError("Stereo packet exceeds transport limit")
            started = time.perf_counter()
            try:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
                result = self._receive(self.timeout)
                if (
                    result.get("op") != "result"
                    or result.get("request_id") != request_id
                ):
                    raise StereoError("Stereo response request mismatch")
                identities = result.get("views", [])
                if len(identities) != 2:
                    raise StereoError("Stereo response lacks two source identities")
                for expected, received in zip(frames, identities):
                    if _identity(expected) != _identity(received) or expected[
                        "calibration_sha256"
                    ] != received.get("calibration_sha256"):
                        raise StereoError(
                            "Stereo camera/stamp/SHA/calibration mismatch"
                        )
                if result.get("processed") is False and result.get("failure"):
                    return {
                        "views": identities,
                        "processed": False,
                        "failure": result["failure"],
                        "worker_traceback": result.get("worker_traceback"),
                        "xyz_base": None,
                        "pixel_uv": None,
                        "clearance_claim": False,
                        "elapsed_ms": (time.perf_counter() - started) * 1000,
                    }
                if (
                    result.get("processed") is not True
                    or result.get("failure") is not None
                ):
                    raise StereoError("Ambiguous stereo processing state")
                raw = base64.b64decode(result.pop("arrays_npz"), validate=True)
                with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                validate_dense(arrays, result.get("dense_metadata"), identities)
                n = len(arrays["keep"])
                count = int(arrays["keep"].sum())
                shapes = {
                    "keep": (n,),
                    "xyz_base": (count, 3),
                    "pixel_uv": (2, count, 2),
                    "candidate_uv": (2, n, 2),
                    "epipolar_px": (n, 2),
                    "reprojection_px": (n, 2),
                    "ray_angle_deg": (n,),
                    "depth_m": (n, 2),
                    "border_ok": (n,),
                    "desc_conf": (n, 2),
                }
                if n > 20000 or any(
                    arrays[k].shape != shape for k, shape in shapes.items()
                ):
                    raise StereoError("Invalid stereo array shapes")
                if (
                    arrays["keep"].dtype != bool
                    or not np.isfinite(arrays["xyz_base"]).all()
                ):
                    raise StereoError("Invalid accepted stereo points")
                uv = arrays["pixel_uv"]
                if (
                    not np.isfinite(uv).all()
                    or (uv < 0).any()
                    or (uv >= [RAW_HW[1], RAW_HW[0]]).any()
                ):
                    raise StereoError("Stereo pixels outside original image")
                return {
                    **result,
                    **arrays,
                    "model": self.model,
                    "clearance_claim": False,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                }
            except Exception as exc:
                self.close()
                if isinstance(exc, StereoError):
                    raise
                raise StereoError(f"Stereo worker failure: {exc}") from exc


def _worker():
    """Official nonzero 24D descriptors; JSONL only on stdout."""
    with contextlib.redirect_stdout(sys.stderr):
        import torch
        import torch.nn.functional as F
        from mast3r.fast_nn import fast_reciprocal_NNs
        from mast3r.model import AsymmetricMASt3R

        checkpoint = Path(os.environ["MAST3R_WEIGHTS"])
        digest = hashlib.sha256()
        with checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != BACKBONE_SHA:
            raise StereoError("Frozen MASt3R backbone SHA mismatch")
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        cv2.setRNGSeed(24)
        torch.serialization.add_safe_globals([argparse.Namespace])
        started = time.perf_counter()
        model = (
            AsymmetricMASt3R.from_pretrained(str(checkpoint))
            .cuda()
            .eval()
            .requires_grad_(False)
        )
        for module in model.modules():
            if module.__class__.__name__ in ("RoPE2D", "cuRoPE2D"):
                forward = module.forward

                def rotate(tensor, positions, original=forward):
                    return original(tensor.float(), positions).to(tensor.dtype)

                module.forward = rotate
        torch.cuda.synchronize()
        load_ms = (time.perf_counter() - started) * 1000
    print(
        json.dumps(
            {
                "op": "ready",
                "backbone_sha256": BACKBONE_SHA,
                "module_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "native_hw": list(NATIVE_HW),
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
            raise StereoError("Oversized stereo request")
        request = json.loads(line)
        if request.get("op") == "shutdown":
            return
        if request.get("op") != "infer":
            raise StereoError("Unexpected stereo request")
        identities = [
            {**_identity(f), "calibration_sha256": f.get("calibration_sha256")}
            for f in request["views"]
        ]
        started = time.perf_counter()
        try:
            decoded = [
                {**f, "jpeg": base64.b64decode(f["jpeg_b64"], validate=True)}
                for f in request["views"]
            ]
            frames = validate_pair(decoded)
            if any(
                f["calibration_sha256"] != r["calibration_sha256"]
                for f, r in zip(frames, identities)
            ):
                raise StereoError("Input calibration SHA mismatch")
            images = np.stack(
                [
                    np.asarray(Image.open(io.BytesIO(f["jpeg"])).convert("RGB"))
                    for f in frames
                ]
            )
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                rgb = (
                    torch.from_numpy(np.ascontiguousarray(images))
                    .cuda()
                    .permute(0, 3, 1, 2)
                    .float()
                    / 127.5
                    - 1
                )
                rgb = F.interpolate(
                    rgb, NATIVE_HW, mode="bicubic", align_corners=False, antialias=True
                )
                # The official forward API treats true_shape as host metadata.
                # Rebuild it from each image instead of retaining a CUDA tensor.
                shape = torch.from_numpy(native_image_shape(tuple(rgb.shape)))
                torch.cuda.synchronize()
                begin = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    a, b, pa, pb = model._encode_image_pairs(
                        rgb[:1], rgb[1:], shape, shape
                    )
                    ca, cb = model._decoder(a, pa, b, pb)
                if shape.device.type != "cpu" or shape.tolist() != [list(NATIVE_HW)]:
                    raise StereoError("Invalid CPU shape metadata before DPT heads")
                heads = [
                    model._downstream_head(i + 1, [t.float() for t in tokens], shape)
                    for i, tokens in enumerate((ca, cb))
                ]
                torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - begin) * 1000
                if any(
                    tuple(head["desc"].shape) != (1, *NATIVE_HW, 24)
                    or not bool(torch.isfinite(head["desc"]).all())
                    or not bool(head["desc"].abs().max() > 0)
                    for head in heads
                ):
                    raise StereoError("Missing actual frozen 24D descriptors")
                begin = time.perf_counter()
                uv0, uv1 = fast_reciprocal_NNs(
                    heads[0]["desc"][0],
                    heads[1]["desc"][0],
                    subsample_or_initxy1=8,
                    device="cuda",
                    dist="dot",
                    block_size=8192,
                )
                torch.cuda.synchronize()
                matching_ms = (time.perf_counter() - begin) * 1000
                uvs = [np.asarray(uv0), np.asarray(uv1)]
                confidences = np.column_stack(
                    [
                        head["desc_conf"][0, uv[:, 1], uv[:, 0]].float().cpu().numpy()
                        for head, uv in zip(heads, uvs)
                    ]
                )
            arrays = triangulate(
                *uvs,
                *(resize_intrinsics(f["K"]) for f in frames),
                *(f["base_from_optical"] for f in frames),
            )
            candidate_uv = np.stack([native_to_raw(uv) for uv in uvs])
            arrays.update(
                candidate_uv=candidate_uv,
                pixel_uv=candidate_uv[:, arrays["keep"]],
                desc_conf=confidences,
            )
            # dust3r.model.forward renames head2['pts3d'] to
            # pred2['pts3d_in_other_view']; both heads are in camera0's frame.
            # Preserve their unmodified model scale and confidences for auditing.
            dense_uv = np.stack(
                np.meshgrid(np.arange(NATIVE_HW[1]), np.arange(NATIVE_HW[0])), axis=-1
            )
            arrays.update(
                dense_pointmaps=np.stack(
                    [head["pts3d"][0].float().cpu().numpy() for head in heads]
                ),
                dense_conf=np.stack(
                    [head["conf"][0].float().cpu().numpy() for head in heads]
                ),
                dense_desc_conf=np.stack(
                    [head["desc_conf"][0].float().cpu().numpy() for head in heads]
                ),
                dense_pixel_uv=native_to_raw(dense_uv).astype(np.float32),
            )
            metadata = dense_metadata(identities)
            validate_dense(arrays, metadata, identities)
            output = io.BytesIO()
            np.savez_compressed(output, **arrays)
            result = {
                "processed": True,
                "failure": None,
                "arrays_npz": base64.b64encode(output.getvalue()).decode(),
                "inference_ms": inference_ms,
                "matching_ms": matching_ms,
                "descriptor_shape": [1, *NATIVE_HW, 24],
                "shape_metadata_device": "cpu",
                "dense_metadata": metadata,
            }
        except Exception as exc:  # noqa: BLE001 - explicit failed evidence, never empty success
            traceback.print_exc(file=sys.stderr)
            result = {
                "processed": False,
                "failure": f"{type(exc).__name__}: {exc}",
                "worker_traceback": traceback.format_exc(),
            }
        result.update(
            op="result",
            request_id=request["request_id"],
            views=identities,
            latency_ms=(time.perf_counter() - started) * 1000,
            clearance_claim=False,
        )
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("Use StereoPair from Python; worker option is --worker")
    _worker()
