"""Finite stationary observation inside openarm-dev. Only --encoders issues refresh queries."""

from collections import deque
from itertools import product
import argparse
import json
from pathlib import Path
import os
import sys
import time

import cv2
import numpy as np

CAMERAS = {"camera1": "319522065801", "fixed_left": "241222061342"}
RGB = "/color/image_raw/compressed"
DEPTH = "/aligned_depth_to_color/image_raw/compressedDepth"
INFO = "/color/camera_info"
PAIR_NS = 45_000_000


def ns(m):
    return m.header.stamp.sec * 10**9 + m.header.stamp.nanosec


def joint_sample(*, supported_start=False, wire=None, check_driver=None):
    from startup_feedback import probe_encoders
    from wire import BUS, checked
    from xml.etree import ElementTree

    if check_driver is not None:
        check_driver()
    if wire is None:
        rows = probe_encoders()
    else:
        deadline = time.monotonic() + 2
        while True:
            try:
                rows = wire.current(enabled=True)
                break
            except RuntimeError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.01)
    if supported_start:
        from route import JOINTS, active_rest_target, joint_limits
        from startup_feedback import require_supported_feedback

        # stdout carries the NPZ. Preserve even the first rejected reading in
        # the operator's private capture log, before any limit projection.
        print("ENCODER_SAMPLE " + json.dumps(rows), file=sys.stderr, flush=True)
        try:
            require_supported_feedback(rows, enabled=wire is not None)
            limits = joint_limits(Path("native.urdf").read_text())
            active_rest_target(tuple(rows[n][1] for n in JOINTS[:-1]), limits[:-1])
        except (ValueError, RuntimeError) as exc:
            raise SystemExit(f"STARTUP_HOLD {exc}") from None
    else:
        checked(rows, time.time(), enabled=False)
    names = [name for group in BUS.values() for name in group]
    if set(rows) != set(names):
        raise ValueError("missing encoder replies")
    if not supported_start:
        # A manual survey can be away from supported rest. Keep its original bounds.
        robot = ElementTree.parse("native.urdf")
        for name in names:
            limit = robot.find(f"./joint[@name='{name}']/limit")
            margin = 0.002 if "finger" in name else 0.0025
            if not float(limit.get("lower")) - margin <= rows[name][1] <= float(limit.get("upper")) + margin:
                raise ValueError(f"encoder outside V10 bounds: {name}")
    return names, np.array([[round(rows[n][0] * 1e9), rows[n][1]] for n in names])


def check_owner(node, name, suffix, *, discovering=False):
    topic = "/camera/" + name + suffix
    keys = node.get_publishers_info_by_topic(topic)
    if discovering and not keys:
        return None
    if len(keys) != 1:
        raise RuntimeError(f"{topic} 需要唯一相機發布者，實際找到 {len(keys)} 個")
    owner = keys[0].node_namespace, keys[0].node_name
    if discovering and owner == ("_NODE_NAMESPACE_UNKNOWN_", "_NODE_NAME_UNKNOWN_"):
        return None
    if owner != ("/camera", name):
        raise RuntimeError(f"{topic} 相機發布者不符，實際為 {owner}")
    gid = bytes(keys[0].endpoint_gid)
    if not any(gid):
        raise RuntimeError(f"{topic} 相機發布者缺少有效 GID")
    return gid


def wait_for_owners(node, sources, spin):
    """DDS may deliver frames before ROS resolves the publisher names."""
    ids = {}
    while True:
        pending = []
        for key in sources:
            gid = check_owner(node, *key, discovering=key not in ids)
            if gid is None:
                pending.append("/camera/" + "".join(key))
            elif ids.setdefault(key, gid) != gid:
                raise RuntimeError(f"D415 publisher changed during discovery: {key}")
        if not pending:
            return ids
        try:
            spin()
        except TimeoutError as exc:
            raise TimeoutError("等待相機發布者逾時，尚未確認 " + ", ".join(pending)) from exc


def collect(node, encoders, seconds, *, chest_only=False, supported_start=False, rgb_only=False, shelf_depth=False, wire=None, check_driver=None):
    import message_filters
    import rclpy
    from rclpy.qos import qos_profile_sensor_data as qos
    from sensor_msgs.msg import CompressedImage, CameraInfo
    from chest_depth import camera_owner

    cv2.setNumThreads(1)
    cameras = {"camera1": CAMERAS["camera1"]} if chest_only and (shelf_depth or not supported_start) else CAMERAS
    owners = {c: camera_owner(c, s) for c, s in cameras.items()}
    if not all(owners.values()):
        raise RuntimeError("missing serial-verified D415 launch")
    # Only the explicit shelf-stop trial takes one aligned chest depth sample.
    rgb_only = rgb_only or (supported_start and not shelf_depth)
    channels = [(RGB, CompressedImage), (INFO, CameraInfo)]
    if not rgb_only:
        channels.append((DEPTH, CompressedImage))
    sources = {}
    for c in cameras:
        for suffix, kind in channels:
            sources[c, suffix] = message_filters.Subscriber(
                node, kind, "/camera/" + c + suffix, qos_profile=qos
            )

    def spin():
        if time.monotonic() >= deadline:
            raise TimeoutError("no fresh synchronized camera frames")
        rclpy.spin_once(node, timeout_sec=0.02)

    # Share the existing deadline. Discard discovery traffic before attaching
    # synchronizers and pin the publisher IDs before the first encoder query.
    deadline = time.monotonic() + 10
    ids = wait_for_owners(node, sources, spin)
    pairs, syncs = {c: deque(maxlen=8) for c in cameras}, []
    for c in cameras:
        sync = message_filters.ApproximateTimeSynchronizer(
            [sources[c, s] for s, _ in channels], 12, 0.025
        )
        sync.registerCallback(lambda *msgs, key=c: pairs[key].append(msgs))
        syncs.append(sync)

    while not all(len(q) >= 3 for q in pairs.values()):
        spin()
    if any(check_owner(node, *k) != gid for k, gid in ids.items()):
        raise ValueError("D415 publisher changed during warmup")
    if any(len(set(ns(m[0]) for m in hist)) < 3 for hist in pairs.values()):
        raise ValueError("non-advancing frames")
    for c in cameras:
        prev = pairs[c][-1][0]
        if prev.header.frame_id != c + "_color_optical_frame":
            raise ValueError("wrong optical frame")
    previous = pairs["camera1"][-1][0]
    out = {"previous": np.frombuffer(previous.data, "u1"), "previous_ns": ns(previous)}
    if encoders:
        names, before = joint_sample(supported_start=supported_start, wire=wire, check_driver=check_driver)
    start = time.time_ns()
    for hist in pairs.values():
        hist.clear()
    while True:
        spin()
        candidates = [
            group
            for group in product(*pairs.values())
            if max(ns(frame[0]) for frame in group) - min(ns(frame[0]) for frame in group) <= PAIR_NS
            and all(
                ns(m) > start and -25_000_000 <= time.time_ns() - ns(m) <= 180_000_000
                for triplet in group
                for m in triplet
            )
        ]
        if candidates:
            break
    if any(check_owner(node, *k) != gid for k, gid in ids.items()):
        raise ValueError("D415 publisher changed during capture")
    if encoders:
        _, after = joint_sample(supported_start=supported_start, wire=wire, check_driver=check_driver)
        out.update(names=names, before=before, after=after)
        if check_driver is not None:
            out["existing_driver"] = json.dumps(check_driver.identity)
    for c, messages in zip(cameras, candidates[-1]):
        color, info = messages[:2]
        if any(m.header.frame_id != c + "_color_optical_frame" for m in messages):
            raise ValueError("inconsistent optical frame")
        if rgb_only:
            if "jpeg" not in color.format.lower():
                raise ValueError("Expected compressed RGB")
        else:
            depth = messages[2]
            if "16UC1" not in depth.format or "compressedDepth" not in depth.format:
                raise ValueError("depth must be aligned uint16 millimetres")
            raw = bytes(depth.data)
            pos = raw.find(b"\x89PNG\r\n\x1a\n", 0, 32)
            if pos < 0:
                raise ValueError("missing compressed depth PNG")
            out[c + "_depth"] = np.frombuffer(raw[pos:], "u1")
        out.update(
            {
                c + "_jpeg": np.frombuffer(color.data, "u1"),
                c + "_stamps": [ns(m) for m in messages],
                c + "_K": np.reshape(info.k, (3, 3)),
                c + "_D": list(info.d),
                c + "_model": info.distortion_model,
                c + "_size": [info.height, info.width],
                c + "_serial": CAMERAS[c],
            }
        )
    # End depth acquisition for this observation. The following interval is RGB only.
    for c in cameras:
        for suffix, _ in channels[1:]:
            node.destroy_subscription(sources[c, suffix].sub)
    from rgb_check import change

    tail = {c: [] for c in cameras}
    ref = {c: cv2.imdecode(out[c + "_jpeg"], 1) for c in cameras}
    held = set()

    def hold(c, reason):
        if c not in held:
            held.add(c)
            print("STATIONARY HOLD", c, reason, file=sys.stderr, flush=True)

    def receive(m, c):
        t = ns(m)
        if (
            m.header.frame_id != c + "_color_optical_frame"
            or not -25_000_000 <= time.time_ns() - t <= 200_000_000
        ):
            return
        last = tail[c][-1][0] if tail[c] else out[c + "_stamps"][0]
        if t > last:
            encoded = np.frombuffer(m.data, "u1")
            if t - last > 200_000_000 or change(ref[c], cv2.imdecode(encoded, 1)) >= 60:
                hold(c, "gap or changed pixels")
            tail[c].append((t, encoded))

    for c in cameras:
        sources[c, RGB].registerCallback(receive, c)
    deadline = time.monotonic() + seconds + 0.5
    while time.monotonic() < deadline - 0.5:
        spin()
        for c in cameras:
            last = tail[c][-1][0] if tail[c] else out[c + "_stamps"][0]
            if time.time_ns() - last > 200_000_000:
                hold(c, "camera stale")
    for c in cameras:
        if (
            len(tail[c]) < 3
            or camera_owner(c, CAMERAS[c]) != owners[c]
            or check_owner(node, c, RGB) != ids[c, RGB]
        ):
            raise RuntimeError(f"{c} changed owner or stopped")
        out[c + "_live_hold"] = c in held
        out[c + "_rgb_ns"] = [row[0] for row in tail[c]]
        for i, (_, data) in enumerate(tail[c]):
            out[f"{c}_rgb_{i}"] = data
    return out


def stationary_baseline():
    names, before = joint_sample()
    time.sleep(0.08)
    _, after = joint_sample()
    return dict(
        names=names, before=before, after=after, baseline_ns=(before[:, 0].max() + after[:, 0].min()) / 2
    )


def main():
    import rclpy

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoders", action="store_true")
    p.add_argument("--existing-driver", action="store_true")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--chest-only", action="store_true")
    p.add_argument("--supported-start", action="store_true")
    p.add_argument("--shelf-depth", action="store_true")
    p.add_argument("--rgb-only", action="store_true")
    p.add_argument("--seconds", type=float, default=2.0)
    args = p.parse_args()
    if args.existing_driver and not args.supported_start:
        p.error("--existing-driver requires --supported-start")
    if args.shelf_depth and (not args.supported_start or args.rgb_only):
        p.error("--shelf-depth requires a supported RGB-D start")
    if args.supported_start and (not args.encoders or not args.chest_only or args.baseline):
        p.error("--supported-start requires a chest-only encoder scan")
    if not 0.5 <= args.seconds <= 10:
        p.error("RGB interval must be 0.5 to 10 seconds")
    binary = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    if args.baseline:
        if not args.encoders:
            p.error("baseline requires explicit encoder queries")
        np.savez(binary, **stationary_baseline())
        binary.close()
        return
    rclpy.init(domain_id=4)
    node = rclpy.create_node("single_pouch_snapshot")
    try:
        from contextlib import ExitStack
        with ExitStack() as resources:
            wire = check_driver = None
            if args.existing_driver:
                from running_driver import running_driver
                from wire import Wire
                check_driver = resources.enter_context(running_driver('4'))
                wire = Wire()
                resources.callback(wire.close)
            values = collect(node, args.encoders, args.seconds, chest_only=args.chest_only,
                             supported_start=args.supported_start, rgb_only=args.rgb_only,
                             shelf_depth=args.shelf_depth, wire=wire, check_driver=check_driver)
            if check_driver is not None:
                check_driver()
        np.savez(binary, **values)
        binary.close()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
