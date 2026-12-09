"""Domain-188 observer. No publishers on the robot graph and no control API."""

import base64
import json
import os
import struct
import subprocess
import threading
import time
import zlib
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import station
from scipy.spatial.transform import Rotation

from kinematics import Model
from route import JOINTS, LEFT_FINGER, SHELF

BASE = "openarm_body_link0"
GRID = (48, 64, 32)
CLOUDS = ("surface", "fixtures", "pouches")
FRESH_MAP_S = 1.0


def unpack(value, limit):
    decoder = zlib.decompressobj()
    data = decoder.decompress(base64.b64decode(value, validate=True), limit + 1)
    if not decoder.eof or decoder.unused_data or len(data) > limit:
        raise ValueError("invalid live map")
    return data


def decode_map(item, stamp):
    if item["stamp_ns"] != stamp:
        raise ValueError("wrong inference frame")
    xyz = np.frombuffer(unpack(item["xyz_mm"], 19200 * 6), "<i2").reshape(-1, 3) * 0.001
    rgb = np.frombuffer(unpack(item["rgb"], 19200 * 3), "u1").reshape(-1, 3)
    labels = np.frombuffer(unpack(item["labels"], int(np.prod(GRID))), "u1").reshape(
        GRID
    )
    if (
        not len(xyz)
        or xyz.shape != rgb.shape
        or labels.max() > 2
        or np.abs(xyz).max() > 1.5
    ):
        raise ValueError("invalid pointmap")
    result = {"surface": (xyz, rgb)}
    for i, key in enumerate(CLOUDS[1:], 1):
        result[key] = (
            np.array([0.10, -0.44, 0.08]) + (np.argwhere(labels == i) + 0.5) * 0.0125,
            None,
        )
    return result


def in_front_of_reference(xyz, world):
    """Reject background ghosts in the display only, never clear occupancy."""
    rays = world.rays
    basis = np.stack((rays[0, 1] - rays[0, 0], rays[1, 0] - rays[0, 0], rays[0, 0]))
    uvz = (xyz - world.origin) @ np.linalg.inv(basis)
    z = uvz[:, 2]
    u, v = np.rint(uvz[:, :2] / np.maximum(z[:, None], 1e-6)).astype(int).T
    valid = (z > .16) & (u >= 0) & (u < rays.shape[1]) & (v >= 0) & (v < rays.shape[0])
    depth = world.z0[v[valid], u[valid]]
    valid[valid] = (depth > .16) & (depth < 1.2) & (z[valid] <= depth + .04)
    return valid


def display_map(item, stamp, annotation, feedback, robot, world,
                relative=False, controlled=False, context=None, export_geometry=False):
    """Decode, associate and self-filter one exposure for both RViz adapters."""
    result = decode_map(item, stamp)
    result["relative"] = relative
    source_xyz = result["surface"][0]
    if feedback is not None:
        if world is not None:
            try:
                if not controlled or context is not None:
                    result["metric"] = world.update(
                        item,
                        feedback,
                        held=context[1] if context else None,
                        placed=context[2] if context else None,
                    )
            except ValueError:
                # A failed registration has no obstacle overlay.
                result["metric"] = None
        for key in CLOUDS:
            xyz, colors = result[key]
            eye = world.origin if world is not None else None
            if key == "surface" and result.get("metric"):
                xyz = (
                    eye
                    + (xyz - eye) * result["metric"]["scale"]
                )
            if eye is not None:
                groups = robot.ownership(
                    xyz,
                    feedback,
                    eye,
                    context[1] if context else None,
                    context[2] if context else None,
                )
                keep = ~(groups[0] | groups[3])
            else:
                keep = ~robot.mask(xyz, feedback)
            result[key] = (
                xyz[keep],
                colors[keep] if colors is not None else None,
            )
    # Use the same registration for object vertices and the coloured surface.
    # An unregistered monocular hand may span half a metre during occlusion.
    if world is not None and feedback is not None:
        if result.get("metric"):
            source_xyz = world.origin + (source_xyz - world.origin) * result["metric"]["scale"]
            if not controlled:
                xyz, rgb = result["surface"]
                keep = in_front_of_reference(xyz, world)
                result["surface"] = xyz[keep], rgb[keep]
        elif not controlled:
            annotation = None
            result["surface"] = tuple(a[:0] for a in result["surface"])
    if annotation is not None:
        from relative_boxes import boxes

        uv = np.frombuffer(
            unpack(item["source_uv"], 19200 * 4), "<i2"
        ).reshape(-1, 2)
        result["centers"] = annotation["ids"]
        result["objects"] = boxes(
            source_xyz,
            uv,
            annotation["masks"],
            annotation["ids"],
        )
    if export_geometry and world is not None and feedback is not None:
        result['display_geometry'] = (source_xyz, item.get('source_uv'))
        result['display_registered'] = bool(result.get('metric'))
    result["matched_joints"] = feedback is not None
    return result


class OnlineMap:
    """At most one pending inference. Old images never form a FIFO."""

    def __init__(self, folder, frames, joints=(), control=None):
        self.latest = self.process = None
        self.preview_world = None
        self.status = "GPU starting"
        self.closed = threading.Event()
        self.thread = threading.Thread(
            target=self.run, args=(folder, frames, joints, control), daemon=True
        )
        self.thread.start()

    def run(self, folder, frames, joints, control):
        try:
            from active.metric import SelfFilter, World

            assets = os.environ.get(
                "OPENARM_DESCRIPTION_ROOT",
                station.ROOT / ".openarm-vendor/nuc-v10-description",
            )
            if not Path(assets).is_dir() and not os.environ.get('OPENARM_DESCRIPTION_ROOT'):
                assets = Path.home() / '.cache/openarm-multimodal/nuc-v10-description'
            robot = SelfFilter.load(
                (folder / "native.urdf").read_text(),
                assets if Path(assets).is_dir() else None,
            )
            world = None
            with np.load(folder / "data.npz", allow_pickle=False) as capture:
                relative = "camera1_depth" not in capture
            semantic_preview = (folder / 'hand-display').exists() and control is not None
            labelled = (folder / "hand-display").exists() and control is None
            if relative and control is not None:
                raise ValueError("Relative pointmaps cannot certify metric clearance")
            mode = "--rgb-stream" if relative else "--stream"
            capture_digest = station.digest(folder / 'data.npz')
            from inference import worker, read
            if self.closed.is_set():
                return
            with worker(folder, mode) as stream:
                p = stream.process
                self.process = p
                if stream.reference is not None:
                    world = World(stream.reference, robot)
                    if semantic_preview:
                        self.preview_world = World(stream.reference, robot)
                self.status = "Waiting for chest RGB"
                stamp = 0
                last_inference = 0.0
                display = None
                if labelled:
                    from semantic_display import Display

                    display = Display(folder)
                while not self.closed.is_set():
                    frame = frames[0]
                    annotation = None
                    if display is not None:
                        data, _ = display.latest()
                        if data is not None and "jpeg" in data and "ids" in data:
                            annotation = data
                            frame = (
                                float(data["arrival"]),
                                int(data["stamps"][0]),
                                None,
                                data["jpeg"].tobytes(),
                            )
                    if (
                        frame is None
                        or ((relative or labelled) and time.monotonic() - last_inference < 0.36)
                        or frame[1] <= stamp
                        or time.monotonic() - frame[0] > 0.35
                    ):
                        self.closed.wait(0.02)
                        continue
                    arrival, stamp, _, packet = frame
                    last_inference = time.monotonic()
                    p.stdin.write(struct.pack("!QI", stamp, len(packet)) + packet)
                    p.stdin.flush()
                    while True:
                        line = read(stream)
                        if line.startswith(b"TEMPORAL_LIVE "):
                            item = json.loads(line[14:])
                            feedback = (
                                None if relative else nearest_joints(joints, stamp)
                            )
                            context = (
                                control.state(stamp) if control is not None else None
                            )
                            result = display_map(item, stamp, annotation, feedback,
                                                 robot, world, relative, control is not None, context,
                                                 export_geometry=semantic_preview)
                            if semantic_preview:
                                result['display_jpeg'] = packet
                                result['display_preview'] = context is None
                                if context is None:
                                    result['display_item'], result['display_feedback'] = item, feedback
                            receipt = dict(backend=stream.backend, stamp_ns=stamp,
                                           model_ms=item['ms'], capture_sha256=capture_digest,
                                           age_ms=round((time.time_ns() - stamp) / 1e6, 1))
                            tmp = folder / 'inference-ready.tmp'
                            tmp.write_text(json.dumps(receipt))
                            tmp.replace(folder / 'inference-ready.json')
                            self.latest = (arrival, stamp, result, item["ms"])
                            if context is not None and result.get("metric"):
                                control.publish(context[0], result["metric"])
                            break
        except (
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            TypeError,
            zlib.error,
        ) as exc:
            if not self.closed.is_set():
                self.status = "GPU error"
                print("Live reconstruction unavailable:", repr(exc), flush=True)

    def fresh(self):
        state = self.latest
        if state is not None and 0 <= time.monotonic() - state[0] < (
            2.4 if state[2].get("relative") else FRESH_MAP_S
        ):
            return state
        return None

    def close(self):
        self.closed.set()
        self.thread.join(timeout=1)
        if (
            self.thread.is_alive()
            and self.process is not None
            and self.process.poll() is None
        ):
            self.process.terminate()


class ControlFeed:
    """Read the native payload context and publish only the corresponding map."""

    def __init__(self, folder, capture):
        self.log = folder.parent / "events.log"
        self.folder = folder
        self.capture = capture
        self.offset = 0
        self.latest = None

    def state(self, stamp):
        try:
            with self.log.open("rb") as log:
                log.seek(self.offset)
                for line in log:
                    if not line.endswith(b"\n"):
                        break
                    self.offset += len(line)
                    if b'"event": "temporal_context"' not in line:
                        continue
                    item = json.loads(line)
                    if item.get("capture_sha256") != self.capture:
                        continue
                    bag = (
                        None if item["bag"] is None else np.asarray(item["bag"], float)
                    )
                    if bag is not None and (
                        bag.shape != (4, 4) or not np.isfinite(bag).all()
                    ):
                        raise ValueError("Invalid native payload transform")
                    self.latest = (
                        item["context"],
                        bag,
                        item.get("placed"),
                        int(item["time"] * 1e9),
                    )
        except FileNotFoundError:
            return None
        if self.latest is not None and stamp >= self.latest[3]:
            return self.latest[:3]
        return None

    def publish(self, context, scene):
        tmp = self.folder / "control-scene.tmp"
        final = self.folder / "control-scene.json"
        tmp.write_text(
            json.dumps(
                dict(scene, context=context, capture_sha256=self.capture),
                allow_nan=False,
                separators=(",", ":"),
            )
        )
        tmp.replace(final)


def positions(values):
    if (
        not isinstance(values, dict)
        or set(values) != {*JOINTS, LEFT_FINGER}
        or not all(type(x) in (int, float) and np.isfinite(x) for x in values.values())
    ):
        raise ValueError("incomplete or invalid joint feedback")
    return values


def nearest_joints(history, stamp):
    """Use the exposure clock, never the time when inference finished."""
    sample = min(tuple(history), key=lambda x: abs(x[1] - stamp), default=None)
    if sample is None or abs(sample[1] - stamp) > 40_000_000:
        return None
    q = positions(sample[2])
    return [q[n] for n in (*JOINTS, LEFT_FINGER)]


def description(folder):
    root = ET.fromstring((folder / "native.urdf").read_text())
    assets = Path(
        os.environ.get(
            "OPENARM_DESCRIPTION_ROOT",
            station.ROOT / ".openarm-vendor/nuc-v10-description",
        )
    ).resolve()
    if not assets.is_dir() and not os.environ.get('OPENARM_DESCRIPTION_ROOT'):
        assets = (Path.home() / '.cache/openarm-multimodal/nuc-v10-description').resolve()
    if not assets.is_dir():
        from ament_index_python.packages import get_package_share_directory

        assets = Path(get_package_share_directory("openarm_description")).resolve()
    for node in list(root):
        if node.tag not in ("link", "joint", "material"):
            root.remove(node)
        elif node.tag == "link":
            # This copy is visual only. The native finger inertias are not
            # valid equivalent boxes for RViz's optional inertia display.
            for inertia in node.findall("inertial"):
                node.remove(inertia)
    prefix = "package://openarm_description/"
    for mesh in root.iter("mesh"):
        name = mesh.attrib["filename"]
        path = (assets / name.removeprefix(prefix)).resolve()
        if (
            not name.startswith(prefix)
            or not path.is_relative_to(assets)
            or not path.is_file()
        ):
            raise ValueError(f"missing or invalid mesh {name}")
        mesh.set("filename", path.as_uri())
    return ET.tostring(root, encoding="unicode")


class Robot:
    def __init__(self, node, folder, req, *, description_topic="/robot_description"):
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_msgs.msg import String
        from tf2_ros import TransformBroadcaster

        xml = description(folder)
        self.model = Model(xml)
        self.angles = positions(req.get("measured_joints", req["joints"]))
        self.source = "t0 pose"
        self.stamp = 0
        self.tf = TransformBroadcaster(node)
        self.pub = node.create_publisher(
            String,
            description_topic,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.pub.publish(String(data=xml))
        print("OpenArm model", len(self.model.visuals), "visual meshes", flush=True)

    def update(self, frame, now):
        from geometry_msgs.msg import TransformStamped

        if frame and time.monotonic() - frame[0] < 0.35:
            self.source = "live joints"
            self.angles, self.stamp = frame[2], frame[1]
        elif self.stamp:
            self.source = "STALE joints / last pose"
        # A stale pose remains visible only as a labelled reference. All TF
        # lives on the viewer's loopback graph; never emit joint commands.
        links = self.model.frames(self.angles)
        base = np.linalg.inv(links[BASE])
        self.tip = base @ links[SHELF["tip_link"]]
        transforms = []
        for link, pose in links.items():
            if link == BASE:
                continue
            rel = base @ pose
            msg = TransformStamped()
            msg.header.stamp = now
            msg.header.frame_id = BASE
            msg.child_frame_id = link
            t = msg.transform.translation
            t.x, t.y, t.z = map(float, rel[:3, 3])
            r = msg.transform.rotation
            r.x, r.y, r.z, r.w = map(float, Rotation.from_matrix(rel[:3, :3]).as_quat())
            transforms.append(msg)
        self.tf.sendTransform(transforms)
        return self.source
