"""Show the Thor thin-chest temporal head using one physical D415 and its preceding RGB frame."""
import json
import os
import threading
import time
from pathlib import Path

import cv2
import message_filters
import numpy as np
import rclpy
import torch
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2
from std_msgs.msg import Header, String
from temporal_packet import encode
from temporal_input import load_frame

# These modules ship as part of the pinned Thor thin-chest image.
from live import CameraReconstructor
from rectify import K
from ros_node import cloud, image_pair
from service import surface_cloud
from volume import ORIGIN, VOXEL

PREFIX = '/openarm_demo/temporal'
SOURCE = '/camera/d415'
FRAME = 'camera1_color_optical_frame'


def stamp(msg):
    t = msg.header.stamp
    return t.sec * 10**9 + t.nanosec


def camera_pose(path):
    pose = np.asarray(json.loads(Path(path).read_text())['base_from_camera'], dtype=float)
    if (pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(pose[:3, :3]), 1.)):
        raise ValueError('Invalid chest survey transform')
    return pose


class TemporalView(Node):
    def __init__(self, model, pose):
        super().__init__('teach_temporal_chest')
        self.model, self.pose = model, pose
        self.previous = None
        self.last_stamp = 0
        self.last_input = 0
        self.num = 0
        self.next_report = 0.
        self.pending = None
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.stop = threading.Event()
        self.pubs = {name: self.create_publisher(PointCloud2, PREFIX + '/' + name, qos_profile_sensor_data)
                     for name in ('surface', 'fixtures', 'pouches')}
        self.status = self.create_publisher(String, PREFIX + '/status', qos_profile_sensor_data)
        self.last_preview = 0.
        self.input_file = os.environ.get('OPENARM_TEMPORAL_INPUT_FILE')
        self.source_ready = bool(self.input_file)
        if self.input_file:
            self.input_mark = 0
            self.create_timer(.035, self.read_file)
        else:
            self.inputs = [message_filters.Subscriber(self, cls, SOURCE + topic, qos_profile=qos_profile_sensor_data)
                           for cls, topic in ((CompressedImage, '/color/image_raw/compressed'),
                                              (CompressedImage, '/aligned_depth_to_color/image_raw/compressedDepth'),
                                              (CameraInfo, '/color/camera_info'))]
            self.create_timer(.5, self.check_source)
            self.sync = message_filters.ApproximateTimeSynchronizer(self.inputs, queue_size=12, slop=.025)
            self.sync.registerCallback(self.enqueue)
        self.worker = threading.Thread(target=self.process, name='temporal-inference', daemon=True)
        self.worker.start()

    def read_file(self):
        try:
            self.input_mark, messages = load_frame(Path(self.input_file), self.input_mark)
            if messages is not None:
                self.enqueue(*messages)
        except FileNotFoundError:
            return
        except (EOFError, ValueError, RuntimeError) as exc:
            self.get_logger().error(str(exc), throttle_duration_sec=5.)

    def check_source(self):
        for sub in self.inputs:
            endpoints = self.get_publishers_info_by_topic(sub.sub.topic_name)
            # Jazzy sometimes receives a Humble writer's GID without its graph name.
            # The Humble relay checks the identity of the physical camera before forwarding.
            if len(endpoints) != 1:
                self.source_ready = False
                return
            source = (endpoints[0].node_namespace, endpoints[0].node_name)
            if source not in (('/', 'teach_rgbd_d415'), ('_NODE_NAMESPACE_UNKNOWN_', '_NODE_NAME_UNKNOWN_')):
                self.source_ready = False
                return
        self.source_ready = True

    def enqueue(self, rgb, depth, info):
        if not self.source_ready:
            return
        tick = stamp(rgb)
        age = (time.time_ns() - tick) * 1e-9
        if (not -.05 <= age <= .65 or tick <= self.last_input
                or any(m.header.frame_id != FRAME for m in (rgb, depth, info))):
            return
        self.last_input = tick
        with self.lock:
            self.pending = (rgb, depth, info)
            self.wake.set()

    @torch.inference_mode()
    def infer(self, rgb, depth, info):
        tick = stamp(rgb)
        image, z = image_pair(rgb, depth, info)
        if self.previous is None or tick - self.last_stamp > 1_000_000_000:
            self.model.reset()
            self.previous, self.last_stamp = image, tick
            return
        # Match the fixed-camera recipe from thin-chest's chest_diagnostic.py.
        logits, _, _ = self.model._decode_views(np.stack([image, self.previous]),
                np.stack([z, np.zeros_like(z)]), np.stack([K, K]), np.stack([self.pose, self.pose]),
                np.empty((0, 3), dtype=np.float32))
        if not torch.isfinite(logits).all().item():
            raise ValueError('Nonfinite temporal logits')
        labels = logits.argmax(0).cpu().numpy()
        self.previous, self.last_stamp = image, tick
        age = (time.time_ns() - tick) * 1e-9
        if not -.05 <= age <= 1.2:
            return
        xyz, colors = surface_cloud(z, image, K, self.pose)
        if len(xyz) < 200:
            raise ValueError('Too few valid depth points')
        # This estimate is only published on the three teaching display topics.
        header = Header(stamp=rgb.header.stamp, frame_id='openarm_body_link0')
        self.pubs['surface'].publish(cloud(header, xyz, colors))
        counts, classified = {}, {}
        for label, name, color in ((1, 'fixtures', [123, 157, 173]), (2, 'pouches', [219, 119, 60])):
            cell = np.argwhere(labels == label)
            base = ORIGIN + (cell + .5) * VOXEL
            self.pubs[name].publish(cloud(header, base, np.tile(color, (len(cell), 1))))
            counts[name] = len(cell)
            classified[name] = base
        now = time.monotonic()
        if now-self.last_preview >= .35:
            packed = encode(tick, xyz, colors, classified['fixtures'], classified['pouches'])
            path = Path('/dev/shm/openarm-temporal-preview.tmp')
            path.write_bytes(packed)
            os.replace(path, '/dev/shm/openarm-temporal-preview')
            self.last_preview = now
        self.num += 1
        result = dict(engine='temporal_mast3r_thin_chest', sequence=self.num, stamp_ns=tick,
                      input_frame=rgb.header.frame_id, frame=header.frame_id, age_s=round(age, 3), surface=len(xyz), **counts)
        self.status.publish(String(data=json.dumps(result)))
        if time.monotonic() >= self.next_report:
            self.get_logger().info(json.dumps(result))
            self.next_report = time.monotonic() + 20.

    def process(self):
        while not self.stop.is_set():
            if not self.wake.wait(.5):
                continue
            with self.lock:
                args, self.pending = self.pending, None
                self.wake.clear()
            if args is None:
                continue
            try:
                self.infer(*args)
            except (ValueError, RuntimeError, cv2.error) as exc:
                self.get_logger().error(str(exc), throttle_duration_sec=5.)
                self.previous = None

    def close(self):
        self.stop.set()
        self.wake.set()
        self.worker.join()


def main():
    torch.set_num_threads(3)
    pose = camera_pose(os.environ['CHEST_SURVEY'])
    model = CameraReconstructor('rgbd', Path(os.environ['MAST3R_WEIGHTS']))
    rclpy.init()
    node = TemporalView(model, pose)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
