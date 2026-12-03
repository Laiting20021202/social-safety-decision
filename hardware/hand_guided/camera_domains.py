"""Relay the two physical D415 image triplets from the lab camera domain to the recorder."""
import fcntl
import os
import re
import struct
import sys
import time
from contextlib import ExitStack

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.serialization import serialize_message
from sensor_msgs.msg import CameraInfo, CompressedImage

CAMERAS = (('camera1', 'd415'), ('fixed_left', 'fixed_left'))
TOPICS = ((CompressedImage, '/color/image_raw/compressed'),
          (CompressedImage, '/aligned_depth_to_color/image_raw/compressedDepth'),
          (CameraInfo, '/color/camera_info'))


class CameraRelay:
    def __init__(self, subscriber, publisher, source, target):
        self.good = False
        self.writers = None
        self.verified_gids = {}
        self.source, self.target = source, target
        self.subscriber, self.publisher = subscriber, publisher
        for cls, suffix in TOPICS:
            pub = publisher.create_publisher(cls, '/camera/'+target+suffix, qos_profile_sensor_data)
            subscriber.create_subscription(cls, '/camera/'+source+suffix,
                        lambda msg, out=pub: self.forward(msg, out), qos_profile_sensor_data)
        subscriber.create_timer(.5, self.check)

    def check(self):
        writers = []
        ready = []
        for _, suffix in TOPICS:
            for node, topic, expected in (
                    (self.subscriber, '/camera/'+self.source+suffix, (self.source, '/camera')),
                    (self.publisher, '/camera/'+self.target+suffix, (self.publisher.get_name(), '/'))):
                endpoints = node.get_publishers_info_by_topic(topic)
                key = (node.get_name(),topic)
                if len(endpoints) != 1:
                    ready.append(False)
                    writers.append(len(endpoints))
                    continue
                item = endpoints[0]
                name, gid = (item.node_name,item.node_namespace), bytes(item.endpoint_gid)
                if name == expected and any(gid):
                    self.verified_gids[key] = gid
                unknown = name == ('_NODE_NAME_UNKNOWN_', '_NODE_NAMESPACE_UNKNOWN_')
                ready.append((name == expected or unknown) and self.verified_gids.get(key) == gid)
                writers.append((name, gid.hex()))
        self.good = all(ready)
        if writers != self.writers:
            self.subscriber.get_logger().info(f'{self.source} forwarding={self.good} writers={writers}')
            self.writers = writers

    def forward(self, msg, output):
        tick = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        if (self.good and msg.header.frame_id == self.source+'_color_optical_frame'
                and -.05 <= (time.time_ns()-tick)*1e-9 <= .7):
            output.publish(msg)


def main():
    with ExitStack() as stack:
        read, write = Context(), Context()
        for context, domain in ((read, 4), (write, 88)):
            rclpy.init(context=context, domain_id=domain)
            stack.callback(rclpy.try_shutdown, context=context)
        executor = SingleThreadedExecutor(context=read)
        for src, dest in CAMERAS:
            sub = Node('teach_read_'+src, context=read)
            pub = Node('teach_rgbd_'+dest, context=write)
            stack.callback(sub.destroy_node)
            stack.callback(pub.destroy_node)
            CameraRelay(sub, pub, src, dest)
            executor.add_node(sub)
        try:
            executor.spin()
        except KeyboardInterrupt:
            pass
        finally:
            executor.shutdown()


class RGBDSamples:
    """Check for two advancing RGB, aligned depth and calibration stamps."""
    def __init__(self, node, topic_name, optical_name):
        self.frame = optical_name + '_color_optical_frame'
        self.stamps = {}
        self.advanced = set()
        for cls, suffix in TOPICS:
            node.create_subscription(cls, '/camera/'+topic_name+suffix,
                                     lambda m,k=suffix: self.receive(k,m), qos_profile_sensor_data)

    def receive(self, suffix, msg):
        if msg.header.frame_id != self.frame:
            return
        stamp = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        previous = self.stamps.get(suffix)
        if previous is None or stamp > previous:
            self.stamps[suffix] = stamp
            if previous is not None and stamp - previous <= 700_000_000:
                self.advanced.add(suffix)
            else:
                self.advanced.discard(suffix)

    def ready(self):
        now = time.time_ns()
        return (len(self.advanced) == len(TOPICS) and
                all(-50_000_000 <= now-t <= 700_000_000 for t in self.stamps.values()) and
                max(self.stamps.values())-min(self.stamps.values()) < 150_000_000)


def wait_for_samples(node, feeds, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if all(feed.ready() for feed in feeds):
            return True
        rclpy.spin_once(node, timeout_sec=.08)
    return all(feed.ready() for feed in feeds)


def chest_flowing():
    rclpy.init(domain_id=88)
    node = Node('teach_chest_relay_check')
    try:
        return wait_for_samples(node, [RGBDSamples(node, 'd415', 'camera1')], 5.)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def send_rgb(left):
    if not re.fullmatch(r'(/[a-zA-Z_][a-zA-Z0-9_]*)+', left):
        raise ValueError('Invalid left RGB topic')
    output = os.fdopen(os.dup(1), 'wb')
    os.dup2(2, 1)
    rclpy.init(domain_id=4)
    node = Node('retail_rgb_preview_source')
    last = [0, 0]
    def frame(channel, msg):
        tick = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
        if tick-last[channel] < 200_000_000 or not -50_000_000 <= time.time_ns()-tick <= 700_000_000:
            return
        data = serialize_message(msg)
        if not 0 < len(data) <= 2_000_000:
            return
        output.write(struct.pack('!IB', len(data)+1, channel))
        output.write(data)
        output.flush()
        last[channel] = tick
    for channel, topic in enumerate(('/camera/camera1/color/image_raw', left)):
        node.create_subscription(CompressedImage, topic+'/compressed', lambda m,c=channel: frame(c,m),
                                 qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    if sys.argv[1:] == ['--check-chest']:
        sys.exit(0 if chest_flowing() else 1)
    elif sys.argv[1:2] == ['--leased-rgb'] and len(sys.argv) == 3:
        from temporal_input import while_connected
        with open('/dev/shm/openarm-retail-rgb-preview.lock', 'a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit(0)
            while_connected([sys.executable, '-u', __file__, '--send-rgb', sys.argv[2]], sys.stdin.buffer)
    elif sys.argv[1:2] == ['--send-rgb'] and len(sys.argv) == 3:
        send_rgb(sys.argv[2])
    elif not sys.argv[1:]:
        main()
    else:
        sys.exit(2)
