"""Apply the Isaac hand-perception pipeline to live NUC RGB without actuator IO."""

import argparse
import base64
import hashlib
import json
import os
import re
import select
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

RETAIL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RETAIL))
import station
from capture import CAMERAS, PAIR_NS
from geometry import rigid, wrist_pose
from kinematics import Model
from route import JOINTS, LEFT_FINGER
from sim3d.hand_pipeline import HandPipeline, live_decision
from sim3d.stereo import RAW_HW


@contextmanager
def source():
    camera_dir = station.ROOT / "hardware" / "hand_guided"
    staged = subprocess.check_output(
        [
            *station.SSH,
            "docker exec openarm-dev mktemp -d /tmp/openarm-hand-rgb-XXXXXXXX",
        ],
        text=True,
        timeout=12,
    ).strip()
    if not re.fullmatch(r"/tmp/openarm-hand-rgb-[A-Za-z0-9]{8}", staged):
        raise RuntimeError("Unexpected NUC capture directory")
    try:
        files = [
            "-C",
            str(station.HERE),
            "hand_camera_source.py",
            "capture.py",
            "-C",
            str(RETAIL),
            "active/hand_stop.py",
            "ros_domains.py",
            "route.py",
            "shelf-route.json",
            "-C",
            str(camera_dir),
            "chest_depth.py",
            "camera_domains.py",
        ]
        archive = subprocess.check_output(["tar", "cf", "-", *files], timeout=10)
        subprocess.run(
            [*station.SSH, f"docker exec -i -w {staged} openarm-dev tar xf -"],
            input=archive,
            check=True,
            timeout=12,
        )
        cmd = (
            f"docker exec -i -w {staged} -e LC_ALL=C.UTF-8 openarm-dev bash -ec "
            "'source /root/openarm/environment.sh 4 >/dev/null; "
            "export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; "
            "exec python3 -u hand_camera_source.py'"
        )
        with subprocess.Popen(
            [*station.SSH, cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE
        ) as feed:
            try:
                if read(feed) != b"READY":
                    raise RuntimeError("Camera source initialization failed")
                feed.staged = staged
                yield feed
            finally:
                feed.stdin.close()
                try:
                    feed.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    feed.terminate()
                    feed.wait(timeout=3)
    finally:
        subprocess.run(
            [*station.SSH, f"docker exec openarm-dev rm -r -- {staged}"],
            timeout=10,
            check=False,
        )


def read(feed):
    if not select.select([feed.stdout], [], [], 12)[0]:
        raise TimeoutError("NUC camera source timeout")
    row = feed.stdout.readline(6_000_001)
    if not row.endswith(b"\n") or len(row) > 6_000_000:
        raise RuntimeError("Invalid or closed camera source packet")
    return row.rstrip(b"\n")


def canonical(row, name):
    data = base64.b64decode(row["jpeg_b64"], validate=True)
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    K = np.asarray(row["K"], float).reshape(3, 3)
    D = np.asarray(row["D"], float)
    if (
        frame is None
        or frame.shape[1::-1] != tuple(row["size"])
        or not np.isfinite(K).all()
        or not np.isfinite(D).all()
        or min(K[0, 0], K[1, 1]) <= 0
        or not np.array_equal(K[2], [0, 0, 1])
        or row["distortion_model"] not in ("plumb_bob", "rational_polynomial")
    ):
        raise ValueError("Invalid RGB and CameraInfo pair")
    source_sha = hashlib.sha256(data).hexdigest()
    if np.any(D):
        frame = cv2.undistort(frame, K, D)
    if frame.shape[:2] != RAW_HW:
        sy, sx = np.asarray(RAW_HW) / frame.shape[:2]
        offset = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
        frame = cv2.resize(frame, RAW_HW[::-1], interpolation=cv2.INTER_AREA)
        K = offset @ K
    if tuple(row["size"][::-1]) != RAW_HW or np.any(D):
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("Unable to encode common rectified RGB")
        data = jpeg.tobytes()
    return {
        "camera_id": name,
        "stamp_ns": row["stamp_ns"],
        "source_rgb_sha256": source_sha,
        "rgb_sha256": hashlib.sha256(data).hexdigest(),
        "jpeg": data,
        "K": K,
    }


def calibrated(mount, urdf, *, cameras=CAMERAS):
    data = json.loads(mount.read_text())
    xml = urdf.read_text()
    if (
        data["cameras"] != cameras
        or data["robot_sha256"] != hashlib.sha256(urdf.read_bytes()).hexdigest()
    ):
        raise ValueError(
            "Calibration does not match real camera serials and URDF SHA-256"
        )
    errors_mm, errors_deg = (
        np.asarray(data[key], float) for key in ("errors_mm", "errors_deg")
    )
    if (
        errors_mm.ndim != 1
        or len(errors_mm) < 6
        or errors_deg.shape != errors_mm.shape
        or (
            not np.isfinite([errors_mm, errors_deg]).all()
            or np.any(errors_mm < 0)
            or np.any(errors_deg < 0)
            or errors_mm.max() > 15
            or errors_deg.max() > 2
        )
    ):
        raise ValueError(
            "Calibration fit and held-out errors unavailable or out of bounds"
        )
    return Model(xml), rigid(data["base_from_chest"]), rigid(data["hand_from_wrist"])


def exposure_pose(views, joints, calibration):
    model, chest, hand_from_wrist = calibration
    q = np.asarray([row[1] for row in joints], float)
    if q.shape != (2, 16) or not np.isfinite(q).all():
        raise ValueError("Invalid exposure-matched joint vectors")
    for view, row in zip(views, joints):
        if abs(view["stamp_ns"] - row[0]) > 25_000_000:
            raise ValueError("Joint feedback does not match exposure")
    views[0]["base_from_optical"] = chest
    views[1]["base_from_optical"] = wrist_pose(
        model, dict(zip((*JOINTS, LEFT_FINGER), q[1])), hand_from_wrist
    )
    return q[0]


def save_pair(folder, index, prepared, raw, decision, hand, pouch):
    case = folder / f"pair-{index:03d}"
    case.mkdir()
    for i, (row, view) in enumerate(zip(raw["views"], prepared)):
        label = view["camera_id"]
        (case / f"{label}.jpg").write_bytes(base64.b64decode(row["jpeg_b64"]))
        frame = cv2.imdecode(np.frombuffer(view["jpeg"], np.uint8), 1)
        if hand is not None:
            frame[hand[i]] = 0.5 * frame[hand[i]] + [30, 15, 120]
        if pouch is not None:
            frame[pouch[i]] = 0.5 * frame[pouch[i]] + [20, 100, 30]
        if not cv2.imwrite(str(case / f"{label}-labels.jpg"), frame):
            raise OSError("Cannot save RGB overlay")
    (case / "decision.json").write_text(json.dumps(decision, allow_nan=False) + "\n")


def next_rgb(feed, last):
    started = time.monotonic_ns()
    feed.stdin.write(b"NEXT\n")
    feed.stdin.flush()
    raw = json.loads(read(feed))
    received = time.monotonic_ns()
    rows = raw["views"]
    if [(row["topic_camera"], row["serial"]) for row in rows] != list(CAMERAS.items()):
        raise ValueError("Mismatch in chest and left wrist source identities")
    stamps = tuple(row["stamp_ns"] for row in rows)
    capture_age = raw["nuc_now_ns"] - min(stamps)
    if (
        any(abs(row["info_stamp_ns"] - row["stamp_ns"]) > 25_000_000 for row in rows)
        or abs(stamps[0] - stamps[1]) > PAIR_NS
        or any(stamp <= old for stamp, old in zip(stamps, last))
        or not 0 <= capture_age <= 220_000_000
    ):
        raise ValueError("Stale, unpaired or repeated RGB exposure")
    views = [canonical(row, name) for row, name in zip(rows, ("chest", "wrist"))]
    return raw, views, stamps, started, received, capture_age


def observation(out, feed, pipeline, index, last, calibration):
    raw, views, stamps, started, received, capture_age = next_rgb(feed, last)
    rows = raw["views"]
    q = None
    if calibration is not None and raw["joints"] is not None:
        q = exposure_pose(views, raw["joints"], calibration)
    reconstruction, semantic, hand, pouch = pipeline.infer(views, q)
    result, _ = pipeline.decide(views, reconstruction, hand)
    age_upper = (time.monotonic_ns() - started + capture_age) / 1e6
    result = live_decision(result, age_upper)
    result.update(
        stamp_ns=list(stamps),
        skew_ms=abs(stamps[0] - stamps[1]) / 1e6,
        rgb_ms=(received - started) / 1e6,
        age_upper_ms=age_upper,
        semantic_ms=semantic["elapsed_ms"],
        semantic_model=semantic["model"],
        temporal_processed=reconstruction is not None and reconstruction["processed"],
        temporal_failure=None if reconstruction is None else reconstruction["failure"],
        calibration_supplied=calibration is not None,
        matched_joint_states=raw["joints"] is not None,
        motion_authority=False,
        hand_pixels=None if hand is None else [int(m.sum()) for m in hand],
        pouch_prompt=None,
        pouch_pixels=None if pouch is None else [int(m.sum()) for m in pouch],
        views=[
            dict(
                {
                    k: v
                    for k, v in view.items()
                    if k not in ("jpeg", "K", "base_from_optical")
                },
                serial=row["serial"],
                source_size=row["size"],
                K=view["K"].tolist(),
                info_stamp_ns=row["info_stamp_ns"],
                frame_id=row["frame_id"],
            )
            for view, row in zip(views, rows)
        ],
    )
    if reconstruction is not None and reconstruction["processed"]:
        np.savez_compressed(
            out / f"pair-{index:03d}-rgbd.npz",
            **{
                k: reconstruction[k]
                for k in ("pointmap_base", "point_confidence", "image_uv", "K", "T")
            },
        )
    save_pair(out, index, views, raw, result, hand, pouch)
    print(json.dumps(result, allow_nan=False), flush=True)
    return stamps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mount", type=Path)
    parser.add_argument("--urdf", type=Path)
    args = parser.parse_args()
    if not 1 <= args.pairs <= 60 or bool(args.mount) != bool(args.urdf):
        parser.error("Use 1–60 pairs and provide --mount and --urdf together")
    if args.mount:
        cal = calibrated(args.mount, args.urdf)
    else:
        cal = None
    if args.out:
        args.out.mkdir(mode=0o700)
        out = args.out
    else:
        state = Path(os.getenv("XDG_STATE_HOME", Path.home() / ".local" / "state"))
        state = state / "openarm-hand-observer"
        state.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(dir=state, prefix="real-"))
    print(f"HAND_OBSERVE {out}", flush=True)
    cv2.setNumThreads(1)
    with source() as feed, HandPipeline(hand_only=True) as pipeline:
        stamps = (0, 0)
        for index in range(1, args.pairs + 1):
            stamps = observation(out, feed, pipeline, index, stamps, cal)


if __name__ == "__main__":
    main()
