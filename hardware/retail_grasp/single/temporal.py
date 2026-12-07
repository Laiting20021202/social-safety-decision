"""Local thin-chest initialization diagnostic, one current depth map, two RGB frames."""

# ruff: noqa: E402
# Mount paths and offline model settings must precede vendor imports.
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import zlib

sys.path[:0] = ["/opt/single-deps", "/vendor", "/vendor/dust3r", "/runtime/src"]
import cv2
import numpy as np
import torch

os.environ.update(
    OPENARM_RECON_RESULTS="/tmp",
    OPENARM_RIG_FILE="/runtime/config/camera-calibration.json",
    OPENARM_LINK_SAMPLES="/runtime/config/openarm-samples.npz",
)
from live import CameraReconstructor
from rectify import K, rectify
from volume import ORIGIN, VOXEL


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    Path("/tmp/mast3r_joint_rgbd.pt").symlink_to("/runtime/weights/thin/chest.pt")
    if sys.argv[1:] == ["--rgb-matches"]:
        from rgb_matches import serve

        return serve(CameraReconstructor("rgbd", Path("/model.pth")))
    pose = np.array(json.loads(Path("/survey.json").read_text())["base_from_camera"])
    with np.load("/scan.npz", allow_pickle=False) as data:
        if not 0 < data["camera1_stamps"][0] - int(data["previous_ns"]) < 1_000_000_000:
            raise ValueError("no adjacent chest frame")
        if sys.argv[1:] in (["--rgb-stream"], ["--rgb-init"]):
            from temporal_stream import rgb_rectify, stream

            if any(key.endswith("_depth") for key in data.files):
                raise ValueError("RGB-only archive required")
            args = (data["camera1_K"], data["camera1_D"], str(data["camera1_model"]))
            current, previous = [rgb_rectify(cv2.imdecode(data[key], 1), args)
                                 for key in ("camera1_jpeg", "previous")]
            model = CameraReconstructor("rgbd", Path("/model.pth"))
            return stream(model, current, previous, None, pose, args, current.shape[:2],
                          init_only=sys.argv[1:] == ["--rgb-init"])
        z = cv2.imdecode(data["camera1_depth"], -1).astype("f4") * 0.001
        args = (data["camera1_K"], data["camera1_D"], str(data["camera1_model"]))
        pair = [
            rectify(cv2.imdecode(data[key], 1)[:, :, ::-1], z, *args)
            for key in ("camera1_jpeg", "previous")
        ]
        current, depth = pair[0]
        if np.count_nonzero(depth) < 200:
            raise ValueError("insufficient depth coverage")
    backbone = Path(os.environ.get("OPENARM_TEMPORAL_BACKBONE", "/model.pth"))
    model = CameraReconstructor("rgbd", backbone)
    if sys.argv[1:] == ["--stream"]:
        from temporal_stream import stream

        return stream(model, current, pair[1][0], depth, pose, args, z.shape)
    samples = []
    for i in range(6):
        # Identical t0 input to isolate latency. Never add repeated observations to memory.
        model.reset()
        torch.cuda.synchronize()
        begin = time.perf_counter()
        scores, _, _ = model._decode_views(
            np.stack([current, pair[1][0]]),
            np.stack([depth, np.zeros_like(depth)]),
            np.stack([K, K]),
            np.stack([pose, pose]),
            np.empty((0, 3), dtype="f4"),
        )
        if not torch.isfinite(scores).all().item():
            raise ValueError("non-finite model output")
        labels = scores.argmax(0).cpu().numpy()
        torch.cuda.synchronize()
        samples.append(round((time.perf_counter() - begin) * 1000, 2))
    report = dict(
        engine="temporal MASt3R thin-chest",
        device=torch.cuda.get_device_name(),
        torch=torch.__version__,
        peak_allocated_mib=round(torch.cuda.max_memory_allocated() / 2**20),
        capture_sha256=hashlib.sha256(Path("/scan.npz").read_bytes()).hexdigest(),
        input="one recorded t0 RGB-D + preceding RGB, historical chest transform",
        cold_ms=samples[0],
        warm_ms=samples[1:],
        warm_median_ms=float(np.median(samples[1:])),
        shape=list(labels.shape),
        origin_m=ORIGIN.tolist(),
        voxel_m=VOXEL,
        fixture_voxels=int((labels == 1).sum()),
        pouch_voxels=int((labels == 2).sum()),
        motion_authority=False,
    )
    print("TEMPORAL_LABELS " + base64.b64encode(zlib.compress(labels.astype("u1").tobytes())).decode())
    print("TEMPORAL_RESULT " + json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
