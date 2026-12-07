"""Timestamp-bound native DA3 depth from an isolated Thor worker.

DensePair accepts the exact original JPEG/K/base_from_optical packets used by
StereoPair. Depth remains in the model's relative scale. The official two-view
Umeyama post-alignment is deliberately not called: it fails on rank-one camera
centres. No GT, metric fitting, confidence cut, ownership or clearance decision
occurs here. Consumers must bind independent scale evidence to the same images.

Thor cache layout is source/, weights/, deps/ at ~/.local/state/openarm-readiness/
da3-small-3d835ec1. It contains the pinned official source and checkpoint plus
omegaconf 2.3.0, antlr4-python3-runtime 4.9.3, addict 2.4.0 and imageio 2.37.0.
No downloads/installations occur during worker startup. Use a context manager to
release the owned container and staging directory; the read-only cache remains.
"""

import argparse
import base64
import contextlib
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import types
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
from sim3d.semantic import MAX_LINE, SemanticPair, _identity
from sim3d.stereo import RAW_HW, SSH, StereoError, _ThorLease, validate_pair

SOURCE_COMMIT = "3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
SOURCE_TREE_SHA = "6f59f53173802531c5a3247d6e0e385f127d6c98faeaae318165e4714d295985"
HF_REVISION = "e08cab65ca0ec38e7826075418411ab90cab4da3"
CHECKPOINT_SHA = "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf"
CONFIG_SHA = "a486e29e82b7ab4a7d4cefc1ea4526cfe2ae438a572c8ca98917cfbcde7447d2"
IMAGE = "sha256:4f33bc82039e609860f0d1f72083d6c86ac9f18b761bb977036bc489ed8c48b3"
NATIVE_HW = (280, 504)
CACHE_RELATIVE = ".local/state/openarm-readiness/da3-small-3d835ec1"
DEPENDENCIES = {
    "omegaconf": "2.3.0",
    "antlr4-python3-runtime": "4.9.3",
    "addict": "2.4.0",
    "imageio": "2.37.0",
}


class DenseError(StereoError):
    """Missing pinned runtime or invalid dense evidence/source binding."""


def pixel_mapping():
    """Official K row scaling; distinct from MASt3R's half-pixel convention."""
    return np.diag([RAW_HW[1] / NATIVE_HW[1], RAW_HW[0] / NATIVE_HW[0], 1.0])


def processed_intrinsics(K):
    """Reproduce the two official float32 K updates, without image inference."""
    result = np.array(K, np.float32, copy=True)
    result[0] *= 504 / 640
    result[1] *= 284 / 360
    result[1] *= 280 / 284
    return result


def metadata(views):
    return {
        "grid_hw": list(NATIVE_HW),
        "raw_hw": list(RAW_HW),
        "camera_ids": [view["camera_id"] for view in views],
        "depth_coordinate": "per_view_optical_z",
        "depth_units": "native_model_relative_scale_unverified",
        "resize_steps_wh": [[640, 360], [504, 284], [504, 280]],
        "crop_offset_xy": [0, 0],
        "pixel_mapping": "official_K_row_scaling_no_half_pixel_offset",
        "camera_conditioning": "known_input_K_and_world_to_camera",
        "official_pose_postalignment": "omitted_two_view_umeyama_rank_deficient",
        "metric_scale_applied": False,
        "confidence_threshold_applied": None,
        "clearance_claim": False,
    }


def validate_output(arrays, description, frames):
    """Check coordinates/schema; preserve raw depth and confidence unchanged."""
    if description != metadata(frames):
        raise DenseError("Dense frame/scale/resize metadata mismatch")
    shapes = {
        "depth": (2, *NATIVE_HW),
        "conf": (2, *NATIVE_HW),
        "processed_K": (2, 3, 3),
        "processed_world_to_camera": (2, 4, 4),
        "predicted_K": (2, 3, 3),
        "predicted_world_to_camera": (2, 3, 4),
        "processed_to_original": (3, 3),
    }
    if set(arrays) != set(shapes):
        raise DenseError("Unexpected dense result fields")
    for key, shape in shapes.items():
        value = arrays[key]
        if (
            not isinstance(value, np.ndarray)
            or value.shape != shape
            or not np.issubdtype(value.dtype, np.floating)
        ):
            raise DenseError(f"Invalid dense array: {key}")
    checks = {
        "processed_K": np.stack([processed_intrinsics(f["K"]) for f in frames]),
        "processed_world_to_camera": np.stack(
            [np.linalg.inv(f["base_from_optical"]).astype(np.float32) for f in frames]
        ),
        "processed_to_original": pixel_mapping(),
    }
    for key, expected in checks.items():
        if not np.allclose(arrays[key], expected, atol=1e-5, rtol=1e-6):
            raise DenseError(f"Dense input calibration/pixel mapping mismatch: {key}")
    # No confidence/depth cleanup. Nonfinite predictions remain raw evidence and
    # must be rejected by consumers; processed=True never certifies valid space.


def source_tree_sha(root):
    files = {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    return hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


class _DenseLease(_ThorLease):
    def __init__(self, cache_dir=None):
        super().__init__()
        self.name = f"openarm-dense-{uuid.uuid4().hex}"
        self.cache_dir = cache_dir

    def prepare(self):
        cache = self.cache_dir
        if cache is None:
            script = (
                f"from pathlib import Path; print(Path.home() / {CACHE_RELATIVE!r})"
            )
            cache = subprocess.check_output(
                [*SSH, shlex.join(["python3", "-c", script])], text=True, timeout=12
            ).strip()
        if not isinstance(cache, str) or not cache.startswith("/") or "\n" in cache:
            raise DenseError("DA3 cache must be an absolute Thor path")
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for name in ("semantic.py", "stereo.py", "dense.py"):
                archive.add(Path(__file__).with_name(name), f"task/sim3d/{name}")
        self.stage = subprocess.check_output(
            [*SSH, "umask 077; mktemp -d /tmp/openarm-dense-XXXXXXXX"],
            text=True,
            timeout=12,
        ).strip()
        if not re.fullmatch(r"/tmp/openarm-dense-[A-Za-z0-9]{8}", self.stage):
            self.stage = None
            raise DenseError("Unexpected Thor dense staging path")
        subprocess.run(
            [*SSH, shlex.join(["tar", "-xmzf", "-", "-C", self.stage])],
            input=stream.getvalue(),
            check=True,
            timeout=20,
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
            "--read-only",
            "--tmpfs",
            "/tmp:rw,nosuid,size=512m",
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
            "OMP_NUM_THREADS=4",
            "-e",
            "PYTHONPATH=/task:/cache/deps:/cache/source/src",
            "--mount",
            f"type=bind,source={cache},target=/cache,readonly",
            "--mount",
            f"type=bind,source={self.stage}/task,target=/task,readonly",
            "--entrypoint",
            "python3",
            IMAGE,
            "-u",
            "/task/sim3d/dense.py",
            "--worker",
        ]
        cleanup = (
            shlex.join(["docker", "rm", "-f", self.name])
            + " >/dev/null 2>&1; "
            + shlex.join(["rm", "-rf", "--", self.stage])
        )
        return [*SSH, f"trap {shlex.quote(cleanup)} EXIT; {shlex.join(docker)}"]


class DensePair(SemanticPair):
    """CPU host transport with an explicitly owned, offline Thor DA3 process."""

    def __init__(
        self, *, cache_dir=None, worker_command=None, startup_timeout=90, timeout=30
    ):
        super().__init__(
            worker_command=worker_command or ["false"],
            startup_timeout=startup_timeout,
            timeout=timeout,
        )
        self._lease = None if worker_command else _DenseLease(cache_dir)
        self._module_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def start(self):
        with self._lock:
            if self._closed:
                raise DenseError("DensePair is closed")
            if self._process is not None:
                return self
            self._stderr = tempfile.TemporaryFile()  # noqa: SIM115 - close owns file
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
                expected = {
                    "op": "ready",
                    "checkpoint_sha256": CHECKPOINT_SHA,
                    "source_commit": SOURCE_COMMIT,
                    "source_tree_sha256": SOURCE_TREE_SHA,
                    "hf_revision": HF_REVISION,
                    "module_sha256": self._module_sha,
                    "native_hw": list(NATIVE_HW),
                    "clearance_claim": False,
                }
                if any(ready.get(k) != v for k, v in expected.items()):
                    raise DenseError("Pinned DA3 worker handshake mismatch")
                self.model = ready
                return self
            except Exception as exc:
                self._stderr.seek(0)
                detail = self._stderr.read()[-4000:].decode(errors="replace")
                self.close()
                raise DenseError(f"Cannot start dense worker: {exc}\n{detail}") from exc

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
                raise DenseError("Dense packet exceeds transport limit")
            started = time.perf_counter()
            try:
                self._process.stdin.write(payload)
                self._process.stdin.flush()
                result = self._receive(self.timeout)
                if (
                    result.get("op") != "result"
                    or result.get("request_id") != request_id
                ):
                    raise DenseError("Dense response request mismatch")
                identities = result.get("views", [])
                if len(identities) != 2:
                    raise DenseError("Dense response lacks two source identities")
                for expected, received in zip(frames, identities):
                    if _identity(expected) != _identity(received) or expected[
                        "calibration_sha256"
                    ] != received.get("calibration_sha256"):
                        raise DenseError("Dense camera/stamp/SHA/calibration mismatch")
                if result.get("clearance_claim") is not False:
                    raise DenseError("Dense worker cannot claim clearance")
                if result.get("processed") is False and result.get("failure"):
                    return {
                        "views": identities,
                        "processed": False,
                        "failure": result["failure"],
                        "worker_traceback": result.get("worker_traceback"),
                        "depth": None,
                        "conf": None,
                        "clearance_claim": False,
                        "elapsed_ms": (time.perf_counter() - started) * 1000,
                    }
                if (
                    result.get("processed") is not True
                    or result.get("failure") is not None
                ):
                    raise DenseError("Ambiguous dense processing state")
                raw = base64.b64decode(result.pop("arrays_npz"), validate=True)
                with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                    arrays = {key: archive[key] for key in archive.files}
                validate_output(arrays, result.get("depth_metadata"), frames)
                return {
                    **result,
                    **arrays,
                    "model": self.model,
                    "clearance_claim": False,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                }
            except Exception as exc:
                self.close()
                if isinstance(exc, DenseError):
                    raise
                raise DenseError(f"Dense worker failure: {exc}") from exc


def _worker():
    with contextlib.redirect_stdout(sys.stderr):
        import importlib.metadata

        import torch

        cache = Path("/cache")
        if source_tree_sha(cache / "source") != SOURCE_TREE_SHA:
            raise DenseError("DA3 official source tree SHA mismatch")
        for filename, expected in (
            ("model.safetensors", CHECKPOINT_SHA),
            ("config.json", CONFIG_SHA),
        ):
            if (
                hashlib.sha256((cache / "weights" / filename).read_bytes()).hexdigest()
                != expected
            ):
                raise DenseError(f"DA3 checkpoint/config SHA mismatch: {filename}")
        for package, version in DEPENDENCIES.items():
            if importlib.metadata.version(package) != version:
                raise DenseError(f"Unexpected DA3 dependency: {package}")
        # Official API eagerly imports unrelated COLMAP/video exporters. This
        # fail-closed shim prevents importing/building unused ARM64 export deps.
        exporter = types.ModuleType("depth_anything_3.utils.export")

        def forbidden_export(*args, **kwargs):
            raise DenseError("Export disabled in inference-only DA3 worker")

        exporter.export = forbidden_export
        sys.modules[exporter.__name__] = exporter
        from depth_anything_3.api import DepthAnything3

        torch.set_num_threads(4)
        started = time.perf_counter()
        model = (
            DepthAnything3.from_pretrained(
                str(cache / "weights"), local_files_only=True
            )
            .eval()
            .to("cuda")
        )
        torch.cuda.synchronize()
        load_ms = (time.perf_counter() - started) * 1000
    print(
        json.dumps(
            {
                "op": "ready",
                "checkpoint_sha256": CHECKPOINT_SHA,
                "source_commit": SOURCE_COMMIT,
                "source_tree_sha256": SOURCE_TREE_SHA,
                "hf_revision": HF_REVISION,
                "module_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                ).hexdigest(),
                "native_hw": list(NATIVE_HW),
                "clearance_claim": False,
                "load_ms": load_ms,
                "parameters": sum(p.numel() for p in model.parameters()),
                "torch": torch.__version__,
                "dependencies": DEPENDENCIES,
                "exporter": "disabled_fail_closed_unused_optional_export_stack",
            }
        ),
        flush=True,
    )
    while True:
        line = sys.stdin.buffer.readline(MAX_LINE + 1)
        if not line:
            return
        if len(line) > MAX_LINE:
            raise DenseError("Oversized dense request")
        request = json.loads(line)
        if request.get("op") == "shutdown":
            return
        if request.get("op") != "infer":
            raise DenseError("Unexpected dense request")
        identities = [
            {**_identity(f), "calibration_sha256": f.get("calibration_sha256")}
            for f in request["views"]
        ]
        started = time.perf_counter()
        try:
            frames = validate_pair(
                [
                    {**f, "jpeg": base64.b64decode(f["jpeg_b64"], validate=True)}
                    for f in request["views"]
                ]
            )
            if any(
                f["calibration_sha256"] != identity["calibration_sha256"]
                for f, identity in zip(frames, identities)
            ):
                raise DenseError("Input calibration SHA mismatch")
            images = [Image.open(io.BytesIO(f["jpeg"])).convert("RGB") for f in frames]
            K = np.stack([f["K"] for f in frames]).astype(np.float32)
            ext = np.stack(
                [np.linalg.inv(f["base_from_optical"]) for f in frames]
            ).astype(np.float32)
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode():
                begin = time.perf_counter()
                imgs_cpu, ext_cpu, K_cpu = model._preprocess_inputs(
                    images, ext, K, 504, "upper_bound_resize"
                )
                preprocessing_ms = (time.perf_counter() - begin) * 1000
                imgs, ex_t, in_t = model._prepare_model_inputs(imgs_cpu, ext_cpu, K_cpu)
                normalized_ext = model._normalize_extrinsics(ex_t.clone())
                torch.cuda.synchronize()
                begin = time.perf_counter()
                raw_output = model._run_model_forward(
                    imgs, normalized_ext, in_t, [], False, False, "saddle_balanced"
                )
                torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - begin) * 1000
                prediction = model._convert_to_prediction(raw_output)
            arrays = {
                "depth": prediction.depth,
                "conf": prediction.conf,
                "predicted_K": prediction.intrinsics,
                "predicted_world_to_camera": prediction.extrinsics,
                "processed_K": K_cpu.numpy(),
                "processed_world_to_camera": ext_cpu.numpy(),
                "processed_to_original": pixel_mapping(),
            }
            description = metadata(frames)
            validate_output(arrays, description, frames)
            stream = io.BytesIO()
            np.savez_compressed(stream, **arrays)
            result = {
                "processed": True,
                "failure": None,
                "clearance_claim": False,
                "arrays_npz": base64.b64encode(stream.getvalue()).decode(),
                "depth_metadata": description,
                "preprocessing_ms": preprocessing_ms,
                "inference_ms": inference_ms,
                "worker_ms": (time.perf_counter() - started) * 1000,
            }
        except Exception as exc:  # noqa: BLE001 - report model failure as unknown
            trace = traceback.format_exc()
            print(trace, file=sys.stderr, flush=True)
            result = {
                "processed": False,
                "failure": f"{type(exc).__name__}: {exc}",
                "worker_traceback": trace,
                "clearance_claim": False,
            }
        result.update(
            op="result", request_id=request.get("request_id"), views=identities
        )
        print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    if not args.worker:
        parser.error(
            "Use DensePair from a CPU host; --worker is internal to its Thor container"
        )
    _worker()
