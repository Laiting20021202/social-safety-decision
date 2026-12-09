"""RViz snapshot or active live reconstruction. No controller topics."""

import argparse
import base64
import json
import os
import shlex
import struct
import subprocess
import threading
import time
import zlib
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import station
from capture import CAMERAS
from geometry import decode, points, project, rigid

BASE = "openarm_body_link0"
TOPIC = "/single_pouch"
GRID = (48, 64, 32)
HERE = Path(__file__).resolve().parent


def capture_surface(folder, extrinsic):
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        view = decode(data, "camera1", paired="fixed_left_stamps" in data)
        return reference_surface(view, extrinsic)


def reference_surface(view, extrinsic):
    """Common aligned RGB-D projection after device-specific validation."""
    bgr, z, _ = view
    v, u = np.where((z > 0.16) & (z < 1.2))
    u, v = u[::4], v[::4]
    xyz = project(rigid(extrinsic), points(view, np.c_[u, v]))
    keep = np.all((xyz > [-0.04, -0.5, -0.03]) & (xyz < [0.76, 0.45, 0.79]), axis=1)
    return xyz[keep], bgr[v[keep], u[keep], ::-1]


def without_pickup(reference):
    from taught import load_route
    from relative_boxes import HELD_SIZE
    pickup = load_route()["packets"][0]
    xyz, colors = reference
    local = (xyz - pickup["feed_center_m"]) @ np.asarray(pickup["feed_rotation"])
    keep = (np.abs(local) > HELD_SIZE / 2 + .01).any(axis=1)
    return xyz[keep], colors[keep]


def read_map(folder):
    lines = (folder / "gpu.log").read_text().splitlines()
    info = json.loads(
        next(
            x.removeprefix("TEMPORAL_RESULT ")
            for x in lines
            if x.startswith("TEMPORAL_RESULT ")
        )
    )
    if info.get("capture_sha256") != station.digest(folder / "data.npz"):
        raise ValueError("map and capture do not match")
    encoded = next(
        x.removeprefix("TEMPORAL_LABELS ")
        for x in lines
        if x.startswith("TEMPORAL_LABELS ")
    )
    decoder = zlib.decompressobj()
    raw = decoder.decompress(
        base64.b64decode(encoded, validate=True), int(np.prod(GRID)) + 1
    )
    if (
        not decoder.eof
        or decoder.unused_data
        or len(raw) != np.prod(GRID)
        or info["shape"] != list(GRID)
    ):
        raise ValueError("invalid label volume")
    labels = np.frombuffer(raw, np.uint8).reshape(GRID)
    origin = np.array(info["origin_m"])
    if (
        origin.shape != (3,)
        or not np.isfinite(origin).all()
        or not np.isclose(info["voxel_m"], 0.0125)
    ):
        raise ValueError("invalid voxel geometry")
    clouds = {}
    for i, name in enumerate(("fixtures", "pouches"), 1):
        cells = np.argwhere(labels == i)
        if len(cells) != info[("fixture" if i == 1 else "pouch") + "_voxels"]:
            raise ValueError("map count mismatch")
        clouds[name] = (origin + (cells + 0.5) * info["voxel_m"], None)
    survey = json.loads(
        (station.ROOT / "hardware/hand_guided/chest-survey.json").read_text()
    )
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        stamp = int(data["camera1_stamps"][0])
        view = decode(data, "camera1", paired="fixed_left_stamps" in data)
        bgr, z, _ = view
        v, u = np.where((z > 0.16) & (z < 1.2))
        u, v = u[::3], v[::3]
        xyz = project(rigid(survey["base_from_camera"]), points(view, np.c_[u, v]))
        keep = np.all((xyz > [0.04, -0.42, -0.02]) & (xyz < [0.75, 0.42, 0.58]), axis=1)
        clouds["surface"] = (xyz[keep], bgr[v[keep], u[keep], ::-1])
        frames = [
            cv2.imdecode(data[n + "_jpeg"], 1) if n + "_jpeg" in data else None
            for n in CAMERAS
        ]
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


def receive(stream, frames, joints=None):
    header = struct.Struct("!BQI")
    while True:
        buf = stream.read(header.size)
        if len(buf) != header.size:
            return
        i, stamp, length = header.unpack(buf)
        if i >= len(frames) or not 0 < length < 4_000_000:
            raise ValueError("invalid RGB header")
        packet = stream.read(length)
        if len(packet) != length:
            return
        if frames[i] is not None and stamp <= frames[i][1]:
            continue
        if i == 2:
            from live_view import positions

            frames[i] = (time.monotonic(), stamp, positions(json.loads(packet)))
            if joints is not None:
                joints.append(frames[i])
        else:
            bgr = cv2.imdecode(np.frombuffer(packet, np.uint8), 1)
            if bgr is not None:
                frames[i] = (time.monotonic(), stamp, bgr, packet)


def watch(frames, joints=None):
    # This remote -c source has no local import path for its domain helper.
    helper = (HERE.parent / "ros_domains.py").read_text()
    program = ("import sys, types\n"
               "domains = types.ModuleType('ros_domains')\n"
               f"exec({helper!r}, domains.__dict__)\n"
               "sys.modules['ros_domains'] = domains\n"
               + (HERE / "rgb_stream.py").read_text())
    setup = "source /root/openarm/environment.sh 4 >/dev/null; export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; "
    cmd = shlex.join(
        [
            "docker",
            "exec",
            "-i",
            "openarm-dev",
            "bash",
            "-ec",
            setup
            + "exec python3 -u -c "
            + shlex.quote(program)
            + (" --joints" if len(frames) == 3 else ""),
        ]
    )
    proc = subprocess.Popen(
        [*station.SSH, cmd], stdout=subprocess.PIPE, stdin=subprocess.PIPE
    )
    threading.Thread(
        target=receive, args=(proc.stdout, frames, joints), daemon=True
    ).start()
    return proc


def image_msg(bgr, label):
    from sensor_msgs.msg import Image

    bgr = bgr.copy()
    cv2.rectangle(bgr, (0, 0), (bgr.shape[1], 32), (31, 39, 45), -1)
    cv2.putText(
        bgr,
        label,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (202, 239, 249),
        1,
        cv2.LINE_AA,
    )
    h, w = bgr.shape[:2]
    return Image(height=h, width=w, encoding="bgr8", step=w * 3, data=bgr.tobytes())


def labels(title, path):
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray

    text = Marker(type=Marker.TEXT_VIEW_FACING, id=0, text=title)
    text.header.frame_id = BASE
    text.pose.position = Point(x=0.30, y=0.0, z=0.68)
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
    from route_view import Scene

    return Scene(capture).read(events)


def run(folder, live, plan, active=False):
    import rclpy
    from geometry_msgs.msg import TransformStamped
    from sensor_msgs.msg import Image, PointCloud2
    from tf2_ros import StaticTransformBroadcaster
    from visualization_msgs.msg import MarkerArray

    capture = station.digest(folder / "data.npz")
    if active:
        from live_view import CLOUDS, OnlineMap, Robot
        from route_view import Scene

        req = json.loads((folder / "request.json").read_text())
        if not live or req["capture_sha256"] != capture:
            raise ValueError("active display requires a matching live run")
        with np.load(folder / "data.npz", allow_pickle=False) as data:
            relative = "camera1_depth" not in data
            stamp = int(data["camera1_stamps"][0])
            stills = [cv2.imdecode(data["camera1_jpeg"], 1), None]
        sets = {}
    else:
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
    pcs = [
        (node.create_publisher(PointCloud2, TOPIC + "/t0/" + k, 1), cloud(*v))
        for k, v in sets.items()
    ]
    markers = node.create_publisher(MarkerArray, TOPIC + "/preview", 1)
    pubs = [
        node.create_publisher(Image, TOPIC + "/rgb/" + camera, 1) for camera in CAMERAS
    ]
    frames = [None] * (3 if active else 2)
    online = reader = None
    grasp_test = active and req.get("grasp_test") is True
    ready = folder / "rviz-ready"
    semantic = None
    annotation = None
    if active:
        scene = Scene(capture)
        if (folder / "hand-display").exists():
            from semantic_display import Display

            semantic = Display(folder)
            from relative_boxes import draw, held_track, preview_objects
        scene.attach(folder.parent / "events.log")
        robot = Robot(node, folder, req)
        sweep_pub = node.create_publisher(MarkerArray, TOPIC + "/swept", 1)
        background = reference_pub = None
        if not relative:
            try:
                reference = capture_surface(folder, req["chest"]["base_from_chest"])
                background = cloud(*reference)
                reference_filtered = False
                reference_pub = node.create_publisher(
                    PointCloud2, TOPIC + "/t0/surface", 1
                )
            except (ValueError, KeyError, OSError) as error:
                background = reference_pub = None
                print("RViz t0 reference unavailable", error, flush=True)
        streams = {
            k: node.create_publisher(PointCloud2, TOPIC + "/live/" + k, 1)
            for k in CLOUDS
        }
        last_map = 0
        count = 0
    window = None
    try:
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
        os.environ.pop("QT_QPA_FONTDIR", None)
        config = "active.rviz" if active else "temporal.rviz"
        window = subprocess.Popen(["rviz2", "-d", str(HERE / config)])
        joint_history = deque(maxlen=32)
        reader = watch(frames, joint_history) if live else None
        if active:
            control = None
            if req.get("perception") == "temporal3d":
                from live_view import ControlFeed

                control = ControlFeed(folder, capture)
            if not grasp_test:
                online = OnlineMap(folder, frames, joint_history, control)
        tick = 0
        previous_markers = set()
        while rclpy.ok() and window.poll() is None:
            if reader and tick % 10 == 0 and reader.poll() is None:
                try:
                    reader.stdin.write(b".")
                    reader.stdin.flush()
                except BrokenPipeError:
                    pass
            now = node.get_clock().now().to_msg()
            if active:
                if grasp_test and not ready.exists() and any(
                    sub.node_name == "rviz"
                    for sub in node.get_subscriptions_info_by_topic(TOPIC + "/preview")
                ):
                    ready.touch()
                source = robot.update(frames[2], now)
                label, path = scene.read(folder.parent / "events.log")
                state = online.fresh() if online else None
                if state is not None:
                    arrival, ns, arrays, cost = state
                    age = round(1000 * (time.monotonic() - arrival))
                    status = f"RGB estimate   {age} ms since relay"
                    status += (
                        "   self-filtered"
                        if arrays.get("matched_joints")
                        else "   unfiltered"
                    )
                    if arrays.get("relative"):
                        status = (
                            f"RGB only / RELATIVE cloud / display scale only   {age} ms"
                        )
                    if ns != last_map:
                        last_map = ns
                        count += 1
                        for name, pub in streams.items():
                            msg = cloud(*arrays[name])
                            msg.header.stamp = now
                            pub.publish(msg)
                        if count == 1 or count % 40 == 0:
                            print(
                                "TEMPORAL_FRAME",
                                json.dumps(
                                    {
                                        "count": count,
                                        "stamp_ns": ns,
                                        "relay_ms": age,
                                        "inference_ms": cost,
                                        "points": [len(arrays[k][0]) for k in CLOUDS],
                                        "tracks": [
                                            obj[:2] for obj in arrays.get("objects", [])
                                        ],
                                        "robot": source,
                                        "filtered": arrays.get("matched_joints", False),
                                        "metric_boxes": len(
                                            (arrays.get("metric") or {}).get(
                                                "boxes_mm", []
                                            )
                                        ),
                                        "readers": [
                                            p.get_subscription_count()
                                            for p in streams.values()
                                        ],
                                    }
                                ),
                                flush=True,
                            )
                elif online is None:
                    status = "RGB only / 2D tracks"
                else:
                    status = (
                        online.status
                        if not online.latest or online.status == "GPU error"
                        else "STALE map"
                    )
                if state is not None and semantic is None:
                    metric = state[2].get("metric")
                    if metric is not None:
                        status += f"  |  {len(metric['boxes_mm'])} collision boxes"
                    elif control is not None:
                        status += "  |  scale unavailable"
                if not frames[2] or time.monotonic() - frames[2][0] > 0.35:
                    path = []
                    if scene.trace:
                        label = "path hidden / no joint feedback"
                if semantic is not None:
                    annotation, delay = semantic.latest()
                    status += (
                        f" | detection {delay:.1f}s ago"
                        if annotation is not None
                        else " | waiting for labels"
                    )
                title = f"Temporal MASt3R   |   {status}\nOpenArm   |   {source}   |   {label}"
                if grasp_test:
                    hand = {True: "HAND STOP", False: "HAND CLEAR", None: "WAITING FOR TEST"}
                    title = f"{hand[scene.hand_stop]}   |   {source}\n{label}"
                marker = labels(title, path)
                if grasp_test and scene.hand_stop is True:
                    marker.markers[0].color.g = .22
                    marker.markers[0].color.b = .22
                if semantic is not None:
                    held = scene.pouch_pose(robot.tip, robot.stamp)
                    stale = source != "live joints" or scene.interrupted
                    track = held_track(held, req["chest"], annotation) if held is not None else None
                    visual = online.latest if online else None
                    if control is not None:
                        visual = semantic.render(visual, online.preview_world if online else None)
                    draw(marker, preview_objects(visual, annotation, time.monotonic()),
                         held=held, track_id=track, stale=stale)
                sweep = MarkerArray()
                scene.draw(marker, req["chest"], state, visible=bool(path), sweep=sweep)
                for entry in marker.markers + sweep.markers:
                    entry.lifetime.nanosec = 500_000_000
                current = {
                    (m.ns, m.id)
                    for m in marker.markers
                    if m.ns.startswith(("rgb_", "relative_"))
                }
                if previous_markers - current:
                    from visualization_msgs.msg import Marker

                    for ns, key in previous_markers - current:
                        m = Marker(ns=ns, id=key, action=Marker.DELETE)
                        m.header.frame_id = BASE
                        marker.markers.append(m)
                previous_markers = current
                markers.publish(marker)
                sweep_pub.publish(sweep)
                if reference_pub is not None and tick % 10 == 0:
                    if scene.picked_up and not reference_filtered:
                        background = cloud(*without_pickup(reference))
                        reference_filtered = True
                    background.header.stamp = now
                    reference_pub.publish(background)
            elif tick % 5 == 0:
                for pub, msg in pcs:
                    msg.header.stamp = now
                    pub.publish(msg)
                path = []
                label = ""
                if plan and plan.is_file():
                    path = trace_for(plan, capture)
                    label = "planned lift" if path else ""
                title = f"Temporal MASt3R    /    t0  {t0}    /    {label}"
                markers.publish(labels(title, path))
            for i, pub in enumerate(pubs):
                if active and tick % 2:
                    continue
                frame = frames[i]
                eye = ("CHEST", "LEFT WRIST")[i]
                if live and (frame is None or time.monotonic() - frame[0] > 1.0):
                    bgr = np.zeros_like(stills[0])
                    status = "NO FRESH RGB"
                elif live:
                    _, ns, bgr = frame[:3]
                    status = (
                        "RGB  "
                        + datetime.fromtimestamp(ns / 1e9).strftime("%H:%M:%S.%f")[:-3]
                    )
                elif stills[i] is None:
                    bgr = np.zeros_like(stills[0])
                    status = "NOT RECORDED"
                else:
                    bgr = stills[i]
                    status = "AT CAPTURE  " + t0
                if semantic is not None:
                    if annotation is not None:
                        bgr = annotation["frames"][i]
                        mode = "PREVIEW  " if annotation.get("preview", False) else ""
                        status = f"{mode}{label}  |  {delay:.2f}s"
                    else:
                        bgr = cv2.resize(bgr, (640, 360))
                        status += "  |  NO FRESH LABELS"
                    bgr = cv2.copyMakeBorder(bgr, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
                msg = image_msg(bgr, eye + "    " + status)
                msg.header.frame_id = BASE
                msg.header.stamp = now
                pub.publish(msg)
            if tick % 150 == 25:
                print(
                    "RGB stamps",
                    [f[1] if f else None for f in frames],
                    "RViz readers",
                    [
                        p.get_subscription_count()
                        for p in [*pubs, markers, *(p for p, _ in pcs)]
                    ],
                    flush=True,
                )
            tick += 1
            rclpy.spin_once(node, timeout_sec=0.05 if active else 0.1)
    finally:
        if grasp_test:
            ready.unlink(missing_ok=True)
        if semantic:
            semantic.close()
        if online:
            online.close()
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

    parser.add_argument(
        "--active-run", action="store_true", help="show this trial's checked segments"
    )
    args = parser.parse_args()
    os.environ.update(
        ROS_DOMAIN_ID="188" if args.active_run else "187",
        ROS_LOCALHOST_ONLY="1",
        RMW_IMPLEMENTATION="rmw_fastrtps_cpp",
    )
    os.environ.pop("FASTRTPS_DEFAULT_PROFILES_FILE", None)
    if not args.active_run and (
        not (args.folder / "gpu.log").is_file()
        or "capture_sha256" not in (args.folder / "gpu.log").read_text()
    ):
        station.gpu(args.folder)
    run(args.folder, args.live_rgb, args.folder / "plan.json", args.active_run)


if __name__ == "__main__":
    main()
