"""Local RViz snapshot with separate optional RGB monitoring. No controller topics."""

import argparse
import base64
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import struct
import subprocess
import threading
import time
import zlib

import cv2
import numpy as np

import station
from capture import CAMERAS
from geometry import decode, points, project, rigid

BASE = "openarm_body_link0"
TOPIC = "/single_pouch"
GRID = (48, 64, 32)
HERE = Path(__file__).resolve().parent


def read_map(folder):
    lines = (folder / "gpu.log").read_text().splitlines()
    info = json.loads(
        next(x.removeprefix("TEMPORAL_RESULT ") for x in lines if x.startswith("TEMPORAL_RESULT "))
    )
    if info.get("capture_sha256") != station.digest(folder / "data.npz"):
        raise ValueError("map and capture do not match")
    encoded = next(x.removeprefix("TEMPORAL_LABELS ") for x in lines if x.startswith("TEMPORAL_LABELS "))
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(encoded, validate=True), int(np.prod(GRID)) + 1)
    if (
        not decoder.eof
        or decoder.unused_data
        or len(raw) != np.prod(GRID)
        or info["shape"] != list(GRID)
    ):
        raise ValueError("invalid label volume")
    labels = np.frombuffer(raw, np.uint8).reshape(GRID)
    origin = np.array(info["origin_m"])
    if origin.shape != (3,) or not np.isfinite(origin).all() or not np.isclose(info["voxel_m"], 0.0125):
        raise ValueError("invalid voxel geometry")
    clouds = {}
    for i, name in enumerate(("fixtures", "pouches"), 1):
        cells = np.argwhere(labels == i)
        if len(cells) != info[("fixture" if i == 1 else "pouch") + "_voxels"]:
            raise ValueError("map count mismatch")
        clouds[name] = (origin + (cells + 0.5) * info["voxel_m"], None)
    survey = json.loads((station.ROOT / "hardware/hand_guided/chest-survey.json").read_text())
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        stamp = int(data["camera1_stamps"][0])
        view = decode(data, "camera1", paired="fixed_left_stamps" in data)
        bgr, z, _ = view
        v, u = np.where((z > 0.16) & (z < 1.2))
        u, v = u[::3], v[::3]
        xyz = project(rigid(survey["base_from_camera"]), points(view, np.c_[u, v]))
        keep = np.all((xyz > [0.04, -0.42, -0.02]) & (xyz < [0.75, 0.42, 0.58]), axis=1)
        clouds["surface"] = (xyz[keep], bgr[v[keep], u[keep], ::-1])
        frames = [cv2.imdecode(data[n + "_jpeg"], 1) if n + "_jpeg" in data else None for n in CAMERAS]
    return stamp, clouds, frames


def cloud(xyz, rgb):
    from sensor_msgs.msg import PointCloud2, PointField

    msg = PointCloud2()
    msg.header.frame_id = BASE
    msg.height = 1
    msg.width = len(xyz)
    names = ["x", "y", "z"] + (["rgb"] if rgb is not None else [])
    msg.fields = [
        PointField(name=name, offset=i * 4, datatype=PointField.FLOAT32, count=1)
        for i, name in enumerate(names)
    ]
    msg.point_step = len(names) * 4
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    arr = np.empty((msg.width, len(names)), dtype="<f4")
    arr[:, :3] = xyz
    if rgb is not None:
        arr.view("<u4")[:, 3] = rgb.astype("u4") @ [65536, 256, 1]
    msg.data = arr.tobytes()
    return msg


def receive(stream, frames):
    header = struct.Struct("!BQI")
    while True:
        buf = stream.read(header.size)
        if not buf:
            return
        i, stamp, length = header.unpack(buf)
        if i >= len(frames) or not 0 < length < 4_000_000:
            raise ValueError("invalid RGB header")
        packet = stream.read(length)
        if len(packet) != length:
            return
        bgr = cv2.imdecode(np.frombuffer(packet, np.uint8), 1)
        if bgr is not None and (frames[i] is None or stamp > frames[i][1]):
            frames[i] = (time.monotonic(), stamp, bgr)


def watch(frames):
    program = (HERE / "rgb_stream.py").read_text()
    setup = "source /root/openarm/environment.sh 4 >/dev/null; export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; "
    cmd = shlex.join(
        [
            "docker",
            "exec",
            "-i",
            "openarm-dev",
            "bash",
            "-ec",
            setup + "exec python3 -u -c " + shlex.quote(program),
        ]
    )
    proc = subprocess.Popen([*station.SSH, cmd], stdout=subprocess.PIPE, stdin=subprocess.PIPE)
    threading.Thread(target=receive, args=(proc.stdout, frames), daemon=True).start()
    return proc


def image_msg(bgr, label):
    from sensor_msgs.msg import Image

    bgr = bgr.copy()
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 32), (31, 39, 45), -1)
    cv2.putText(bgr, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (202, 239, 249), 1, cv2.LINE_AA)
    h, w = bgr.shape[:2]
    return Image(height=h, width=w, encoding="bgr8", step=w * 3, data=bgr.tobytes())


def labels(title, path):
    from visualization_msgs.msg import Marker, MarkerArray
    from geometry_msgs.msg import Point

    text = Marker(type=Marker.TEXT_VIEW_FACING, id=0, text=title)
    text.header.frame_id = BASE
    text.pose.position = Point(x=0.30, y=0.0, z=0.505)
    text.pose.orientation.w = 1.0
    text.scale.z = 0.019
    text.color.r, text.color.g, text.color.b, text.color.a = 0.9, 0.94, 1.0, 1.0
    line = Marker(type=Marker.LINE_STRIP, id=1)
    line.header.frame_id = BASE
    line.pose.orientation.w = 1.0
    line.scale.x = 0.006
    line.color.r, line.color.g, line.color.b, line.color.a = 0.16, 1.0, 0.62, 1.0
    line.points = [Point(x=x, y=y, z=z) for x, y, z in path]
    if not path:
        line.action = Marker.DELETE
    return MarkerArray(markers=[text, line])


def trace_for(plan, capture):
    try:
        data = json.loads(plan.read_text())
        view = data["left_view"]
        if (
            data.get("capture_sha256") != capture
            or data.get("motion_authority") is not False
            or "hold" in view
        ):
            return []
        pts = np.array(view["hand_trace_m"], dtype=float)
        if (
            pts.ndim == 2
            and pts.shape[1] == 3
            and 1 < len(pts) < 10000
            and np.isfinite(pts).all()
            and np.max(abs(pts)) < 2.0
        ):
            return pts.tolist()
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return []


def active_trace(events, capture):
    """Read only the latest planned segment from this run. Never publish a command."""
    try:
        with events.open("rb") as stream:
            stream.seek(max(0, events.stat().st_size - 65536))
            lines = stream.readlines()
    except OSError:
        return "waiting", []
    for line in reversed(lines):
        try:
            item = json.loads(line)
            if not isinstance(item, dict):
                continue
            event = item.get("event")
            if event in ("active_obstruction_hold", "interrupted", "view_unavailable",
                         "cycle_complete", "finished", "stage", "active_clear_stationary"):
                return item.get("name", event), []
            if event == "active_path" and item["capture_sha256"] == capture:
                points = np.asarray(item["trace"], dtype=float)
                if (points.ndim == 2 and points.shape[1] == 3 and 2 <= len(points) <= 60
                        and np.isfinite(points).all() and np.max(abs(points)) < 2.0):
                    return "planned " + item["phase"], points.tolist()
        except (KeyError, ValueError, TypeError):
            continue
    return "waiting", []


def run(folder, live, plan, active=False):
    import rclpy
    from sensor_msgs.msg import Image, PointCloud2
    from visualization_msgs.msg import MarkerArray
    from geometry_msgs.msg import TransformStamped
    from tf2_ros import StaticTransformBroadcaster

    stamp, sets, stills = read_map(folder)
    t0 = datetime.fromtimestamp(stamp / 1e9).strftime("%H:%M:%S")
    print("Temporal MASt3R", t0, {k: len(v[0]) for k, v in sets.items()}, flush=True)
    rclpy.init()
    node = rclpy.create_node("single_pouch_viewer", enable_rosout=False)
    static = StaticTransformBroadcaster(node)
    origin = TransformStamped()
    origin.header.frame_id = BASE
    origin.child_frame_id = "single_pouch_display_origin"
    origin.transform.rotation.w = 1.0
    static.sendTransform(origin)
    capture = station.digest(folder / "data.npz")
    pcs = [
        (node.create_publisher(PointCloud2, TOPIC + "/t0/" + k, 1), cloud(*v)) for k, v in sets.items()
    ]
    markers = node.create_publisher(MarkerArray, TOPIC + "/preview", 1)
    pubs = [node.create_publisher(Image, TOPIC + "/rgb/" + camera, 1) for camera in CAMERAS]
    frames = [None, None]
    reader = watch(frames) if live else None
    window = None
    try:
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        os.environ.pop("QT_QPA_FONTDIR", None)
        window = subprocess.Popen(["rviz2", "-d", str(HERE / "temporal.rviz")])
        tick = 0
        while rclpy.ok() and window.poll() is None:
            if reader and tick % 10 == 0 and reader.poll() is None:
                try:
                    reader.stdin.write(b".")
                    reader.stdin.flush()
                except BrokenPipeError:
                    pass
            now = node.get_clock().now().to_msg()
            if tick % 5 == 0:
                for pub, msg in pcs:
                    msg.header.stamp = now
                    pub.publish(msg)
                path = []
                label = ""
                if active:
                    label, path = active_trace(folder.parent / "events.log", capture)
                elif plan and plan.is_file():
                    path = trace_for(plan, capture)
                    label = "planned lift" if path else ""
                title = f"Temporal MASt3R    /    t0  {t0}    /    {label}"
                markers.publish(labels(title, path))
            for i, pub in enumerate(pubs):
                frame = frames[i]
                eye = ("CHEST", "LEFT WRIST")[i]
                if live and (frame is None or time.monotonic() - frame[0] > 1.0):
                    bgr = np.zeros_like(stills[0])
                    status = "NO FRESH RGB"
                elif live:
                    _, ns, bgr = frame
                    status = "RGB  " + datetime.fromtimestamp(ns / 1e9).strftime("%H:%M:%S.%f")[:-3]
                elif stills[i] is None:
                    bgr = np.zeros_like(stills[0])
                    status = "NOT RECORDED"
                else:
                    bgr = stills[i]
                    status = "AT CAPTURE  " + t0
                msg = image_msg(bgr, eye + "    " + status)
                msg.header.stamp = now
                pub.publish(msg)
            if tick % 150 == 25:
                print(
                    "RGB stamps",
                    [f[1] if f else None for f in frames],
                    "RViz readers",
                    [p.get_subscription_count() for p in [*pubs, markers, *(p for p, _ in pcs)]],
                    flush=True,
                )
            tick += 1
            rclpy.spin_once(node, timeout_sec=0.1)
    finally:
        if reader and reader.stdin:
            reader.stdin.close()
        for p in (reader, window):
            if p and p.poll() is None:
                p.terminate()
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--live-rgb", action="store_true")

    parser.add_argument("--active-run", action="store_true", help="show this trial's checked segments")
    args = parser.parse_args()
    os.environ.update(ROS_DOMAIN_ID="188" if args.active_run else "187", ROS_LOCALHOST_ONLY="1", RMW_IMPLEMENTATION="rmw_fastrtps_cpp")
    os.environ.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
    if (
        not (args.folder / "gpu.log").is_file()
        or "capture_sha256" not in (args.folder / "gpu.log").read_text()
    ):
        station.gpu(args.folder)
    run(args.folder, args.live_rgb, args.folder / "plan.json", args.active_run)


if __name__ == "__main__":
    main()
