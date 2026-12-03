"""Measured fixed-left/chest fusion, printable pouch fits, and witnessed shelf registration."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import os
import json
import re
import time

import cv2
import numpy as np

from camera_registration import CAMERAS
from fused_model import FusedModel, VIEWS, matched_films, sku_surface
from optical_docking import ShelfReference, separation, transform
from pouch_camera import PrintedFaces
from retail_observer import HandRegion, load_hand_detectors, base_points
from survey_camera import decode_frames, rgbd_subscription
from tool_alignment import ToolAnchor, sampled_links

FRAME = "retail_observed_shelf"
PREFIX = "/cod_grasp/fused/"
HERE = Path(__file__).resolve().parent


def pair_tick(pair):
    stamps = [pair[c][0] for c in VIEWS]
    if max(stamps) - min(stamps) > 45_000_000:
        raise ValueError("兩機曝光差超過 45 ms")
    return min(stamps)


class Scene:
    def __init__(self, args):
        from packed_cad import PackedCAD

        self.model = FusedModel(args.runtime, args.backbone, args.head, args.scratch)
        self.ref = ShelfReference(dict(np.load(HERE / "shelf-features.npz", allow_pickle=False)))
        self.controlling = bool(args.session)
        self.faces = PrintedFaces()
        self.photo = cv2.cvtColor(
            cv2.imread(str(HERE.parents[1] / "research/three_bag_imitation/cod_snack_reference.jpg")),
            cv2.COLOR_BGR2RGB,
        )
        self.cad = PackedCAD(args.runtime / "config/openarm-samples.npz")
        self.samples = dict(self.cad.samples)
        self.tool = ToolAnchor()
        self.seen_poses = None
        self.error = None
        self.dock_changed = False
        self.survey_error = 0.0
        self.anchor_worker = ThreadPoolExecutor(max_workers=1)
        self.pending = None

    def geometry(self, pair):
        poses = {}
        errors = []
        for c in VIEWS:
            poses[c], error, _, _ = self.ref.locate(c, *pair[c][1:])
            step, turn = separation(poses[c], self.ref.data[c + "_seed"])
            if step > 0.11 or turn > 14:
                raise ValueError("貨架已超出此教學場景可核對的範圍")
            errors.append(error)
        if self.controlling:
            from retail_observer import observe_board

            _, _, depth, k = pair["chest"]
            observe_board(depth, k, poses["chest"], self.faces.fixture)
            seed = self.ref.data["chest_seed"]
            coarse = seed @ np.linalg.inv(poses["chest"])
            check = np.array([[0.368, -0.28, 0.127], [0.368, 0.02, 0.127], [0.368, -0.14, 0.35]])
            if (
                np.max(np.linalg.norm(transform(coarse, check) - check, axis=1)) > 0.043
                or separation(np.eye(4), coarse)[1] > 5.0
            ):
                raise ValueError("貨架超出本輪示教路線的近端修正範圍")
        return poses, max(errors)

    def landmark_update(self, pair, poses, error, frames):
        if self.seen_poses and any(moved(self.seen_poses[c], poses[c]) for c in VIEWS):
            self.dock_changed = True
            raise ValueError("已測到相機或貨架位移，需要重新停靠並啟動一輪")
        if self.dock_changed:
            raise ValueError("本輪停靠幾何已改變")
        if self.pending is not None and self.pending.done():
            try:
                self.pending.result()
            except (ValueError, np.linalg.LinAlgError) as exc:
                self.error = str(exc)
            self.pending = None
        if self.tool.base_from_scene is not None and self.pending is None:
            self.survey_error = max(self.survey_error, error, self.tool.error)
            return
        if frames is None or self.pending is not None:
            return
        if self.seen_poses is None:
            self.seen_poses = {c: poses[c].copy() for c in VIEWS}
        parts = sampled_links(self.samples, frames)
        self.pending = self.anchor_worker.submit(
            self.tool.add,
            parts,
            pair["left"][3],
            pair["left"][2],
            self.seen_poses["left"],
            frames["openarm_right_hand"][:3, 3],
            (pair["chest"][3], pair["chest"][2], poses["chest"]),
            pair_tick(pair),
        )

    def render(self, pair, poses, robot):
        raw, layers, counts = self.model.infer(pair, poses, robot)
        views = {c: self.faces.measure(*pair[c][1:], poses[c]) for c in VIEWS}
        fits = matched_films(views)
        sku = [sku_surface(f, self.photo) for f in fits]
        return raw, layers, counts, views, sku


def moved(old, new):
    translation, rotation = separation(old, new)
    return translation > 0.010 or rotation > 1.6


def msg_cloud(tick, xyz, rgb):
    from builtin_interfaces.msg import Time
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header

    xyz = np.asarray(xyz, dtype="<f4").reshape(-1, 3)
    points = np.empty((len(xyz), 4), dtype="<f4")
    points[:, :3] = xyz
    color = np.broadcast_to(np.asarray(rgb, dtype="u4"), xyz.shape)
    points[:, 3].view("<u4")[:] = (color[:, 0] << 16) | (color[:, 1] << 8) | color[:, 2]
    sec, ns = divmod(int(tick), 10**9)
    return PointCloud2(
        header=Header(stamp=Time(sec=sec, nanosec=ns), frame_id=FRAME),
        height=1,
        width=len(xyz),
        fields=[
            PointField(name=n, offset=i * 4, datatype=PointField.FLOAT32, count=1)
            for i, n in enumerate(("x", "y", "z", "rgb"))
        ],
        point_step=16,
        row_step=16 * len(xyz),
        data=points.tobytes(),
        is_dense=True,
    )


def joined(parts):
    return (
        (np.vstack([p for p, c in parts]), np.vstack([c for p, c in parts]))
        if parts
        else (np.empty((0, 3)), np.empty((0, 3)))
    )


def main(args):
    import rclpy
    from rclpy.impl.implementation_singleton import rclpy_implementation
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data as qos
    from sensor_msgs.msg import JointState, PointCloud2
    from std_msgs.msg import String
    from visualization_msgs.msg import Marker
    from route import JOINTS, LEFT_FINGER
    from shelf_feedback import PROTOCOL
    from kinematics import Model

    cv2.setNumThreads(1)
    scene = Scene(args)
    controlling = bool(args.session)
    if controlling and not re.fullmatch("[0-9a-f]{64}", args.session):
        raise ValueError("invalid auto session")
    detectors = load_hand_detectors()
    # For control use the same installation's native URDF as the task, never the simulation camera rig.
    native = Model(args.urdf.read_text()) if args.urdf else None
    if controlling and native is None:
        raise ValueError("缺少本輪 NUC 原生 URDF")
    regions = [HandRegion(), HandRegion()]
    rclpy.init()
    node = Node("openarm_fused_" + (args.session[:12] if controlling else "display"))
    # Let RViz discover the shelf frame even when no robot TF publisher is running.
    # Both frames belong exclusively to the viewer, independent of the physical base.
    from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
    from geometry_msgs.msg import TransformStamped

    tf = StaticTransformBroadcaster(node)
    ref = TransformStamped()
    ref.header.frame_id = FRAME
    ref.child_frame_id = "retail_shelf_grid"
    ref.header.stamp = node.get_clock().now().to_msg()
    ref.transform.rotation.w = 1.0
    tf.sendTransform(ref)
    prefix = PREFIX if not controlling else PREFIX + "run_" + args.session[:12] + "/"
    pub = {
        k: node.create_publisher(PointCloud2, prefix + k, qos)
        for k in ("surface", "fixtures", "pouches", "sku", "robot", "visitors")
    }
    status = node.create_publisher(Marker, prefix + "status", 1)
    session_topic = "/cod_grasp/auto_" + (args.session or "display") + "/"
    guard_pub = node.create_publisher(String, session_topic + "guard", 1) if controlling else None
    films_pub = node.create_publisher(String, session_topic + "pouches", 1) if controlling else None
    history = deque(maxlen=48)
    last_hand = unknown = intrusion = 0
    if args.replay and (
        controlling or os.getenv("ROS_LOCALHOST_ONLY") != "1" or os.getenv("ROS_DOMAIN_ID") != "187"
    ):
        raise ValueError("recorded joint data requires the isolated replay domain")
    joints = "/cod_grasp/replay_encoders" if args.replay else "/cod_grasp/encoders"
    joint_source = "recorded_rgbd_source" if args.replay else "cod_snack_native_trial"

    def remember(msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        q = dict(zip(msg.name, msg.position))
        if (
            len(msg.name) != len(q)
            or len(msg.position) != len(q)
            or not all(np.isfinite(q.get(n, np.nan)) for n in (*JOINTS, LEFT_FINGER))
            or not -0.04 <= time.time() - stamp * 1e-9 <= 0.35
        ):
            return
        history.append((stamp, q))

    node.create_subscription(JointState, joints, remember, qos)
    latest = [None]
    fields = {}
    render_pool = ThreadPoolExecutor(max_workers=1)
    recognize_pool = ThreadPoolExecutor(max_workers=1)
    optical = None
    rendering = None
    state = "Waiting for fresh chest + fixed-left RGB-D"
    last_good = 0
    last_cloud = 0
    last_invalid = 0
    cleared = True
    last_message = ""
    episode_box = None
    anchor_error = None
    clear_start = 0

    # Bind camera identities to the native D415 writers. ROS sometimes discovers a
    # known writer's GID before it rediscovers its node name on a Wi-Fi reconnect.
    verified_writers = {}
    camera_sources = {c: False for c in VIEWS}

    def camera_inventory():
        for c in VIEWS:
            name = CAMERAS[c][0]
            ready = True
            for suffix in (
                "color/image_raw/compressed",
                "aligned_depth_to_color/image_raw/compressedDepth",
                "color/camera_info",
            ):
                topic = f"/camera/{name}/{suffix}"
                endpoints = node.get_publishers_info_by_topic(topic)
                if len(endpoints) != 1:
                    ready = False
                    continue
                writer = endpoints[0]
                gid = bytes(writer.endpoint_gid)
                who = (writer.node_namespace, writer.node_name)
                expected = ("/", "recorded_rgbd_source") if args.replay else ("/camera", name)
                if who == expected and any(gid):
                    verified_writers[topic] = gid
                elif who != ("_NODE_NAMESPACE_UNKNOWN_", "_NODE_NAME_UNKNOWN_"):
                    ready = False
                ready &= any(gid) and verified_writers.get(topic) == gid
            camera_sources[c] = bool(ready)

    node.create_timer(0.25, camera_inventory)

    def receiver(c):
        def on_images(*messages):
            if not camera_sources[c]:
                fields.pop(c, None)
                return
            try:
                shot = decode_frames(messages, CAMERAS[c][0])
                fields[c] = shot
                if set(fields) == set(VIEWS):
                    if abs(fields["chest"][0] - fields["left"][0]) > 45_000_000:
                        del fields[min(fields, key=lambda v: fields[v][0])]
                    else:
                        latest[0] = fields.copy()
                        fields.clear()
            except (ValueError, cv2.error) as exc:
                node.get_logger().warning(str(exc), throttle_duration_sec=5.0)

        return on_images

    _synchronizers = [rgbd_subscription(node, CAMERAS[c][0], receiver(c)) for c in VIEWS]

    def recognize(pair, sample):
        poses, error = scene.geometry(pair)
        blocks = []
        hits = []
        obstacle = []
        for i, detector in enumerate(detectors):
            c = VIEWS[i]
            _, image, depth, k = pair[c]
            masks = [h.mask for h in detector.infer_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))]
            blocks.append(regions[i].update(masks, depth))
            if masks:
                hits.append(c)
                pts = base_points(np.logical_or.reduce(masks), depth, k, poses[c])
                if len(pts):
                    obstacle.append(pts[::4])
        frames = None
        if sample is not None and native is not None:
            frames = native.frames(sample)
            B = np.linalg.inv(frames["openarm_body_link0"])
            frames = {n: B @ t for n, t in frames.items()}
        if any(blocks):
            if scene.seen_poses and any(moved(scene.seen_poses[c], poses[c]) for c in VIEWS):
                scene.dock_changed = True
        else:
            scene.landmark_update(pair, poses, error, frames)
        if scene.dock_changed:
            raise ValueError("相機或貨架在此輪移動")
        T = scene.tool.base_from_scene
        robot = np.empty((0, 3), dtype="f4")
        if controlling and T is not None and frames is None:
            raise ValueError("等待與雙鏡曝光同步的原生關節回授")
        if T is not None and frames is not None:
            robot = np.vstack(
                [
                    transform(np.linalg.solve(T, frames[n]), p[::8])
                    for n, p in scene.samples.items()
                    if n in frames
                ]
            )
        return (
            pair,
            poses,
            error,
            robot,
            hits,
            any(blocks),
            np.vstack(obstacle) if obstacle else np.empty((0, 3)),
        )

    def tick():
        nonlocal \
            optical, \
            rendering, \
            state, \
            last_good, \
            last_cloud, \
            intrusion, \
            unknown, \
            last_hand, \
            episode_box, \
            anchor_error, \
            last_message, \
            clear_start, \
            last_invalid, \
            cleared
        now = time.time_ns()
        if rendering is not None and rendering.done():
            try:
                stamp, T, error_at_capture, robot, obs, raw, layers, counts, views, sku = rendering.result()
                if 0 <= now - stamp <= 1_000_000_000 and stamp > last_invalid and not scene.dock_changed:
                    surf, color = joined(raw)
                    pub["surface"].publish(msg_cloud(stamp, surf, color))
                    for key, (xyz, color) in layers.items():
                        pub[key].publish(msg_cloud(stamp, xyz, color))
                    pts, col = joined(sku)
                    pub["sku"].publish(msg_cloud(stamp, pts, col))
                    pub["robot"].publish(msg_cloud(stamp, robot, [133, 186, 170]))
                    pub["visitors"].publish(msg_cloud(stamp, obs, [223, 104, 97]))
                    last_cloud = stamp
                    cleared = False
                    state = (
                        f"thin-pair|RGB-D={len(raw[0][0])}+{len(raw[1][0])}\nfixture={counts['fixtures']}|"
                        f"pouch={counts['pouches']}|SKU-fits={len(sku)}\n"
                        + (
                            "FK=registered"
                            if len(robot)
                            else f"FK=pending|wrist-poses={len(scene.tool.samples)}"
                        )
                    )
                    if films_pub and T is not None and len(robot) and now - stamp <= 500_000_000:
                        data = dict(
                            protocol=PROTOCOL,
                            frame_id=FRAME,
                            stamp_ns=stamp,
                            chest_sha256=args.session,
                            calibration_sha256=args.session,
                            base_from_shelf=T.tolist(),
                            registration_error_m=error_at_capture,
                            views=views,
                        )
                        films_pub.publish(String(data=json.dumps(data, allow_nan=False)))
            except (ValueError, RuntimeError, cv2.error) as exc:
                state = str(exc)
            rendering = None
        if optical is not None and optical.done():
            stamp = optical_stamp[0]
            signal = dict(
                stamp_ns=stamp,
                valid=False,
                hand=True,
                frame_id="openarm_body_link0",
                calibration_sha256=args.session,
                hand_bounds=None,
                cap_points=[],
            )
            try:
                pair, poses, error, robot, hits, blocked, obs = optical.result()
                if not -0.03 <= (now - stamp) * 1e-9 <= 0.45:
                    raise ValueError("雙鏡量測逾時")
                last_good = stamp
                T = scene.tool.base_from_scene
                if T is not None:
                    anchor_error = max(scene.tool.error, error)
                if T is not None and (error > 0.012 or scene.tool.error > 0.012):
                    raise ValueError("停靠誤差過大")
                if hits:
                    if stamp - last_hand > 650_000_000:
                        episode_box = None
                    last_hand = stamp
                    if T is None or not len(obs):
                        unknown = stamp
                    else:
                        points = transform(T, obs)
                        b = np.stack([points.min(0), points.max(0)])
                        episode_box = (
                            b
                            if episode_box is None
                            else np.stack(
                                [np.minimum(b[0], episode_box[0]), np.maximum(b[1], episode_box[1])]
                            )
                        )
                if blocked:
                    intrusion = stamp
                if (
                    not blocked
                    and now - stamp <= 450_000_000
                    and last_cloud > 0
                    and now - last_cloud < 850_000_000
                ):
                    if not clear_start:
                        clear_start = stamp
                    if (
                        args.ready_file
                        and stamp - clear_start >= 600_000_000
                        and not args.ready_file.exists()
                    ):
                        args.ready_file.write_text(str(stamp))
                        node.get_logger().info("雙鏡貨架與架面深度已核對，取物後繼續核對光學夾爪。")
                else:
                    clear_start = 0
                signal.update(
                    valid=True,
                    hand=blocked,
                    hand_bounds=None if episode_box is None else episode_box.tolist(),
                )
                if rendering is None:

                    def render(
                        pair=pair,
                        poses=poses,
                        T=T,
                        robot=robot,
                        obs=obs,
                        stamp=stamp,
                        error_at_capture=anchor_error,
                    ):
                        return (stamp, T, error_at_capture, robot, obs, *scene.render(pair, poses, robot))

                    rendering = render_pool.submit(render)
            except (ValueError, RuntimeError, cv2.error, np.linalg.LinAlgError) as exc:
                state = str(exc)
                last_hand = unknown = intrusion = stamp
                episode_box = None
                clear_start = 0
                last_invalid = stamp
            signal.update(last_hand_ns=last_hand, last_unlocated_ns=unknown, last_intrusion_ns=intrusion)
            if guard_pub:
                guard_pub.publish(String(data=json.dumps(signal, allow_nan=False)))
            optical = None
        if optical is None:
            pair, latest[0] = latest[0], None
            if pair:
                stamp = pair_tick(pair)
                optical_stamp[0] = stamp
                sample = None
                if native is not None and history:
                    writers = node.get_publishers_info_by_topic(joints)
                    if len(writers) == 1 and (writers[0].node_namespace, writers[0].node_name) == (
                        "/",
                        joint_source,
                    ):
                        t, q = min(history, key=lambda v: abs(v[0] - stamp))
                        if abs(t - stamp) <= 45_000_000:
                            sample = q
                optical = recognize_pool.submit(recognize, pair, sample)
        if not cleared and (
            now - last_cloud > 1_000_000_000 or last_invalid > last_cloud or scene.dock_changed
        ):
            empty = msg_cloud(now, [], [0, 0, 0])
            for channel in pub.values():
                channel.publish(empty)
            cleared = True
        if (
            now - last_good > 1_500_000_000
            and now - last_cloud > 1_500_000_000
            and state.startswith("thin-pair")
        ):
            state = "Waiting for fresh registered RGB-D"
        if state != last_message and not state.startswith("thin-pair"):
            node.get_logger().info(state, throttle_duration_sec=2.0)
            last_message = state

    def mark():
        m = Marker(ns="fused_state", id=0, type=Marker.TEXT_VIEW_FACING)
        m.header.frame_id = FRAME
        m.pose.orientation.w = 1.0
        m.pose.position.x = 0.28
        m.pose.position.y = -0.14
        m.pose.position.z = 0.58
        m.scale.z = 0.019
        m.color.a = 1.0
        m.color.r = 0.95
        m.color.g = 0.80
        m.color.b = 0.42
        m.text = ("RECORDED|" if args.replay else "") + state.replace(" ", "-")
        status.publish(m)

    optical_stamp = [0]
    node.create_timer(0.015, tick)
    node.create_timer(0.35, mark)
    from rclpy.executors import ExternalShutdownException

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except rclpy_implementation.RCLError:
        if rclpy.ok():
            raise
    finally:
        recognize_pool.shutdown(wait=True, cancel_futures=True)
        render_pool.shutdown(wait=True, cancel_futures=True)
        scene.anchor_worker.shutdown(wait=True, cancel_futures=True)
        for h in detectors:
            h.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("runtime", "backbone", "head", "scratch"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--replay", action="store_true")
    cli.add_argument("--ready-file", type=Path)
    cli.add_argument("--session")
    cli.add_argument("--urdf", type=Path)
    main(cli.parse_args())
