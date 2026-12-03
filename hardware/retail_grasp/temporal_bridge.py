"""Forward verified Thor display frames from the teaching domain to the native RViz."""
import json
import zlib

import numpy as np
import os
from pathlib import Path
import sys
import time
from xml.etree import ElementTree

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import CompressedImage, PointCloud2, PointField
from std_msgs.msg import Header, String

from temporal_packet import LAYERS, decode
from visualization_msgs.msg import Marker

OUTPUT = '/cod_grasp/temporal/'
BASE = 'openarm_body_link0'
ENGINE = 'temporal_mast3r_thin_chest'
FRESH_NS = 1_500_000_000


def display_frame(xml):
    # RViz can still show the static scene after the motor's TF publisher exits.
    for joint in ElementTree.parse(xml).getroot().findall('joint'):
        if (joint.get('type') == 'fixed' and joint.find('parent').get('link') == 'world'
                and joint.find('child').get('link') == BASE):
            origin = joint.find('origin')
            if origin is None or all(float(x) == 0. for k in ('rpy', 'xyz') for x in origin.get(k, '0 0 0').split()):
                return 'world'
    return BASE


class TemporalBridge:
    def __init__(self, display, frame, directory, teaching=False):
        self.node, self.frame = display, frame
        self.path = Path(directory)/'latest'
        self.file_stamp = 0
        prefix = '/openarm_demo/view/temporal/' if teaching else OUTPUT
        self.summary = display.create_publisher(String, prefix+'status', qos_profile_sensor_data) if teaching else None
        self.publishers = {key: display.create_publisher(PointCloud2, prefix+key, qos_profile_sensor_data)
                           for key in LAYERS}
        self.marker = display.create_publisher(Marker, prefix+('label' if teaching else 'status'), 1)
        self.last_ns = self.last_report = 0
        self.counts = {}
        display.create_timer(.10, self.read)
        display.create_timer(.45, self.status)

    def read(self):
        try:
            with self.path.open('rb') as stream:
                mark = os.fstat(stream.fileno()).st_mtime_ns
                if mark == self.file_stamp:
                    return
                self.file_stamp = mark
                self.receive(stream.read())
        except FileNotFoundError:
            return

    def status(self):
        current = bool(self.counts) and -.06e9 <= time.time_ns() - self.last_ns <= FRESH_NS
        item = Marker(ns='thor_temporal', id=0, type=Marker.TEXT_VIEW_FACING)
        item.header.frame_id = self.frame
        item.pose.orientation.w = 1.
        item.pose.position.x, item.pose.position.y, item.pose.position.z = .05, -.35, .77
        item.scale.x, item.scale.z = .012, .025
        item.color.r, item.color.g, item.color.b, item.color.a = ((.4,.95,.75,1.) if current else (1.,.78,.35,1.))
        item.text = ('MASt3R  {surface} surface  {fixtures} fixture  {pouches} pouch'.format(**self.counts)
                     if current else 'MASt3R awaiting Thor RGB-D')
        self.marker.publish(item)

    def receive(self, data):
        try:
            tick, layers, surface_rgb = decode(data)
        except (ValueError, zlib.error) as exc:
            self.node.get_logger().warning(str(exc), throttle_duration_sec=5.)
            return
        if tick <= self.last_ns or not -60_000_000 <= time.time_ns()-tick <= FRESH_NS:
            return
        header = Header(stamp=Time(nanoseconds=tick).to_msg(), frame_id=self.frame)
        fields = [PointField(name=name, offset=i*4, datatype=PointField.FLOAT32, count=1)
                  for i,name in enumerate(('x','y','z','rgb'))]
        for key, xyz in zip(LAYERS, layers):
            points = np.empty((len(xyz),4), dtype='<f4')
            points[:,:3] = xyz
            if key == 'surface':
                r,g,b = surface_rgb.astype('<u4').T
                points[:,3].view('<u4')[:] = (r << 16) | (g << 8) | b
            else:
                points[:,3].view('<u4')[:] = 0x7B9DAD if key == 'fixtures' else 0xDB773C
            self.publishers[key].publish(PointCloud2(header=header, height=1, width=len(xyz), fields=fields,
                                         point_step=16, row_step=len(xyz)*16, data=points.tobytes(), is_dense=True))
        self.counts = dict(zip(LAYERS, map(len,layers)))
        self.last_ns = tick
        if self.summary is not None:
            self.summary.publish(String(data=json.dumps(dict(engine=ENGINE, stamp_ns=tick, **self.counts))))
        if time.monotonic() - self.last_report >= 15.:
            self.node.get_logger().info(json.dumps(dict(engine=ENGINE, stamp_ns=tick,
                                                         wire_bytes=len(data), **self.counts)))
            self.last_report = time.monotonic()


class RGBDisplay:
    def __init__(self, node, directory):
        self.node = node
        self.directory = Path(directory)
        self.seen = {}
        self.last_stamp = {}
        self.publishers = {name: node.create_publisher(CompressedImage,
                           '/cod_grasp/preview/'+name+'/image_raw/compressed', qos_profile_sensor_data)
                           for name in ('chest','left')}
        node.create_timer(.08, self.read)

    def read(self):
        for name, publisher in self.publishers.items():
            try:
                with (self.directory/(name+'-rgb')).open('rb') as file:
                    modified = os.fstat(file.fileno()).st_mtime_ns
                    if modified == self.seen.get(name):
                        continue
                    self.seen[name] = modified
                    msg = deserialize_message(file.read(), CompressedImage)
                tick = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
                if tick > self.last_stamp.get(name,0) and -60_000_000 <= time.time_ns()-tick <= FRESH_NS:
                    publisher.publish(msg)
                    self.last_stamp[name] = tick
            except FileNotFoundError:
                continue
            except (RuntimeError, ValueError) as exc:
                self.node.get_logger().warning(str(exc), throttle_duration_sec=5.)


def verify_teaching():
    rclpy.init(args=[])
    node = rclpy.create_node('teach_cloud_check')
    layers = LAYERS
    samples = {}
    deadline = time.monotonic() + 55
    def receive(topic, msg):
        if topic == 'status':
            meta = json.loads(msg.data)
            if meta.get('engine') != 'temporal_mast3r_thin_chest':
                return
            stamp, value = meta['stamp_ns'], meta
        else:
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if msg.header.frame_id != 'openarm_body_link0':
                return
            value = msg.width * msg.height
        if -.05 <= (time.time_ns() - stamp) / 1e9 <= 1.2:
            samples.setdefault(stamp, {})[topic] = value
        while len(samples) > 12:
            del samples[min(samples)]

    try:
        for topic in (*layers, 'status'):
            node.create_subscription(String if topic == 'status' else PointCloud2,
                     '/openarm_demo/view/temporal/' + topic, lambda m, key=topic: receive(key, m), qos_profile_sensor_data)
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.2)
            for stamp, frame in samples.items():
                if (len(frame) == 4 and frame['surface'] > 0 and time.time_ns() - stamp <= 1_200_000_000
                        and all(frame[k] == frame['status'][k] for k in layers)):
                    print(f"已接收本幀點雲，表面 {frame['surface']} 點、貨架候選 {frame['fixtures']} 格、"
                          f"包裝候選 {frame['pouches']} 格。", flush=True)
                    return
        raise RuntimeError('工作站未收到完整的新點雲。請核對 domain 4 的胸口 D415 彩色及對齊深度，'
                           '以及 Thor 的 docker logs --tail 15 openarm-teach-temporal。')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    rclpy.init()
    teaching = sys.argv[1:] == ['--teach']
    node = Node('teach_temporal_display' if teaching else 'retail_temporal_view')
    frame = BASE if teaching else display_frame(os.environ['OPENARM_RVIZ_MODEL'])
    bridge = TemporalBridge(node, frame, '/run/retail-cloud', teaching=teaching)
    if not teaching:
        RGBDisplay(node, '/run/retail-cloud')
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify-teach']:
        verify_teaching()
    else:
        main()
