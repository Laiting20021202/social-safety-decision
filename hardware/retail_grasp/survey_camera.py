"""Measure fixed D415 landmarks in a synchronized RGB-D frame while the arms are stationary."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from camera_registration import CAMERAS, fit_registration


def decode_frames(messages, name):
    import cv2

    rgb, dep, info = messages
    stamps = [m.header.stamp.sec * 10**9 + m.header.stamp.nanosec for m in messages]
    if (
        any(m.header.frame_id != name + "_color_optical_frame" for m in messages)
        or max(stamps) - min(stamps) > 25_000_000
        or not -0.03 <= time.time() - min(stamps) * 1e-9 <= 0.5
    ):
        raise ValueError("等待同一光學座標、時間相符的新 RGB-D 影格")
    raw = bytes(dep.data)
    png = raw[:20].find(b"\x89PNG\r\n\x1a\n")
    if png not in (0, 12) or "16UC1" not in dep.format:
        raise ValueError("相機須提供已對齊的 16UC1 深度")
    mm = cv2.imdecode(np.frombuffer(raw[png:], "u1"), cv2.IMREAD_UNCHANGED)
    bgr = cv2.imdecode(np.frombuffer(rgb.data, "u1"), cv2.IMREAD_COLOR)
    k = np.asarray(info.k).reshape(3, 3)
    if (
        bgr is None
        or mm is None
        or mm.shape != (info.height, info.width)
        or mm.dtype != np.uint16
        or bgr.shape[:2] != mm.shape
        or not np.isfinite(k).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or not np.allclose(info.d, 0.0, atol=1e-8)
    ):
        raise ValueError("相機 RGB-D 對齊尺寸或內參不符")
    return min(stamps), bgr, mm, k


def rgbd_subscription(node, name, callback):
    import message_filters
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, CompressedImage

    topics = (
        (CompressedImage, "color/image_raw/compressed"),
        (CompressedImage, "aligned_depth_to_color/image_raw/compressedDepth"),
        (CameraInfo, "color/camera_info"),
    )
    subs = [
        message_filters.Subscriber(node, cls, f"/camera/{name}/{suffix}", qos_profile=qos_profile_sensor_data)
        for cls, suffix in topics
    ]
    sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=6, slop=0.025)
    sync.registerCallback(callback)
    return sync


def box_center(bgr, mm, k):
    """Intersect the existing white-box AprilTag centre ray with its measured depth plane."""
    import cv2

    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_25h9))
    corners, ids, _ = detector.detectMarkers(bgr)
    matches = [] if ids is None else [c.reshape(4, 2) for c, i in zip(corners, ids.ravel()) if i == 0]
    if len(matches) != 1:
        raise ValueError("需要看到一個完整的白盒 25h9 / ID 0 標記")
    uv = matches[0]
    # Projective centre is the intersection of the diagonals, not their pixel average.
    homog = np.column_stack((uv, np.ones(4)))
    c = np.cross(np.cross(homog[0], homog[2]), np.cross(homog[1], homog[3]))
    ray = np.linalg.solve(k, c / c[2])
    mask = np.zeros(mm.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(uv).astype("i4"), 1)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    y, x = np.nonzero((mask > 0) & (mm > 150) & (mm < 1600))
    if len(x) < 32 or len(x) < 0.35 * np.count_nonzero(mask):
        raise ValueError("白盒標記面可用深度不足")
    xyz = (np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(k).T) * (mm[y, x, None] * 0.001)
    pts = xyz
    for _ in range(3):
        if len(pts) < max(26, 0.70 * len(xyz)):
            raise ValueError("白盒深度不在同一平面")
        centre = np.median(pts, axis=0)
        normal = np.linalg.svd(pts - centre, full_matrices=False)[2][-1]
        residual = (xyz - centre) @ normal
        pts = xyz[np.abs(residual) < 0.0035]
    if (
        abs(ray @ normal) < 0.35
        or np.linalg.svd(pts - pts.mean(0), compute_uv=False)[1] / len(pts) ** 0.5 < 0.004
    ):
        raise ValueError("白盒角度或深度分布不足")
    return ray * (pts.mean(0) @ normal / (ray @ normal))


def capture(cameras):
    import rclpy

    rclpy.init()
    node = rclpy.create_node("retail_survey_capture")
    frames = {camera: [] for camera in cameras}
    reasons = {}

    def receiver(camera):
        def frame(*msgs):
            try:
                stamp, bgr, mm, k = decode_frames(msgs, CAMERAS[camera][0])
                xyz = box_center(bgr, mm, k)
                frames[camera].append((stamp, xyz))
                frames[camera][:] = frames[camera][-3:]
            except ValueError as e:
                frames[camera].clear()
                reasons[camera] = str(e)

        return frame

    subscriptions = [rgbd_subscription(node, CAMERAS[c][0], receiver(c)) for c in cameras]
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            if all(
                len(f) == 3
                and time.time_ns() - f[0][0] < 700_000_000
                and len({s for s, _ in f}) == 3
                and np.linalg.norm(np.ptp([x for _, x in f], axis=0)) < 0.003
                for f in frames.values()
            ):
                print(
                    json.dumps({c: np.median([x for _, x in f], axis=0).tolist() for c, f in frames.items()}),
                    flush=True,
                )
                return
        raise ValueError("未收到三筆靜止的白盒中心量測。" + str(reasons))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("camera", choices=(*CAMERAS, "both"))
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    cameras = list(CAMERAS) if args.camera == "both" else [args.camera]
    if args.capture:
        capture(cameras)
        return
    cfg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "openarm/retail"
    cfg.mkdir(exist_ok=True, parents=True)
    if any((cfg / (c + ".json")).exists() for c in cameras):
        if input("已有外參。輸入 REPLACE 重新量測並更新：").strip() != "REPLACE":
            return
    here = Path(__file__).resolve().parent
    command = [
        "docker",
        "run",
        "--rm",
        "--init",
        "--network",
        "host",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "-e",
        "ROS_DOMAIN_ID=4",
        "-e",
        "ROS_LOCALHOST_ONLY=0",
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{here}:/trial:ro",
        "--entrypoint",
        "bash",
        os.environ.get("OPENARM_OBSERVER_IMAGE", "laiting-openarm-safety:humble"),
        "-ec",
        'source /opt/ros/humble/setup.bash; unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; exec python3 /trial/survey_camera.py "$@"',
        "capture",
        args.camera,
        "--capture",
    ]
    surveys = {
        c: dict(
            serial=CAMERAS[c][1],
            parent="openarm_body_link0",
            frame=CAMERAS[c][0] + "_color_optical_frame",
            fit=[],
            holdout=[],
        )
        for c in cameras
    }
    print(
        "保持手臂靜止。將同一個白盒 25h9 / ID 0 依序放到七個不同已量測位置。"
        "每次輸入標記中心相對手臂基座的實測 X Y Z（毫米），前四點擬合、後三點獨立驗證，每組都須分布在兩個方向。"
    )
    for i in range(7):
        while True:
            reply = input(f"第 {i + 1}/7 點，白盒已放穩且手已移開，輸入 X Y Z：")
            try:
                base = np.asarray(reply.replace(",", " ").split(), dtype=float)
                if base.shape != (3,) or not np.isfinite(base).all():
                    raise ValueError("需要三個毫米數值")
                outcome = subprocess.run(command, stdout=subprocess.PIPE, text=True)
                if outcome.returncode:
                    raise ValueError("本點未記錄，請調整白盒或 RGB-D 串流")
                xyz = json.loads(outcome.stdout.strip().splitlines()[-1])
                for c in cameras:
                    surveys[c]["fit" if i < 4 else "holdout"].append(
                        dict(camera_m=xyz[c], base_m=(base * 0.001).tolist())
                    )
                break
            except (ValueError, IndexError) as exc:
                print(exc, file=sys.stderr)
    results = {c: fit_registration(s) for c, s in surveys.items()}
    with tempfile.TemporaryDirectory(dir=cfg) as temp:
        for c, result in results.items():
            result["survey"] = surveys[c]
            result["survey_sha256"] = hashlib.sha256(
                json.dumps(surveys[c], sort_keys=True).encode()
            ).hexdigest()
            path = Path(temp) / (c + ".json")
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            os.replace(path, cfg / path.name)
            print(f"{cfg / path.name}　七點最大誤差 {result['max_error_m'] * 1000:.1f} mm")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, EOFError, KeyboardInterrupt) as exc:
        sys.exit(str(exc) or "已取消標定")
