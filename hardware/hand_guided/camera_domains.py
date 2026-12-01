"""Relay the two physical D415 image triplets from the lab camera domain to the recorder."""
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
        self.source, self.target = source, target
        self.subscriber, self.publisher = subscriber, publisher
        for cls, suffix in TOPICS:
            pub = publisher.create_publisher(cls, '/camera/'+target+suffix, qos_profile_sensor_data)
            subscriber.create_subscription(cls, '/camera/'+source+suffix,
                        lambda msg, out=pub: self.forward(msg, out), qos_profile_sensor_data)
        subscriber.create_timer(.5, self.check)

    def check(self):
        def names(node, topic):
            return [(p.node_name, p.node_namespace) for p in node.get_publishers_info_by_topic(topic)]
        self.good = all(names(self.subscriber, '/camera/'+self.source+s) == [(self.source, '/camera')]
                        and names(self.publisher, '/camera/'+self.target+s) == [(self.publisher.get_name(), '/')]
                        for _, s in TOPICS)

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


if __name__ == '__main__':
    main()
