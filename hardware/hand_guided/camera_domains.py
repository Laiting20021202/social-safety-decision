"""Relay the two physical D415 image triplets from the lab camera domain to the recorder."""
import sys
import time
from contextlib import ExitStack

import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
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


def chest_flowing():
    """Require recent samples on every forwarded chest channel before reusing its process."""
    rclpy.init(domain_id=88)
    node = Node('teach_chest_relay_check')
    samples = {}
    def received(msg, suffix):
        if msg.header.frame_id == 'camera1_color_optical_frame':
            samples[suffix] = msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec
    for cls, suffix in TOPICS:
        node.create_subscription(cls, '/camera/d415'+suffix,
                                 lambda m,k=suffix: received(m,k), qos_profile_sensor_data)
    try:
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.12)
            if len(samples) == 3 and all(-50_000_000 <= time.time_ns()-s <= 700_000_000 for s in samples.values()):
                return True
        return False
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    if sys.argv[1:] == ['--check-chest']:
        sys.exit(0 if chest_flowing() else 1)
    main()
