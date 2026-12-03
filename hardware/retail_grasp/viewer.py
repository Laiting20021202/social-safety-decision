"""Publish short-lived RViz meshes from one live physical encoder sample."""
import math
import os
from pathlib import Path

import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray

from kinematics import Model as Kinematics
from route import JOINTS, LEFT_FINGER
from taught_scene import markers as taught_markers


class Model(Kinematics):
    def markers(self, positions):
        frames = self.frames(positions)
        result = []
        for idx, (link, offset, filename, scale) in enumerate(self.visuals):
            m = marker('encoders', idx, Marker.MESH_RESOURCE)
            m.mesh_resource = filename
            m.mesh_use_embedded_materials = True
            m.scale.x, m.scale.y, m.scale.z = map(float, scale)
            t = frames[link] @ offset
            m.pose.position.x, m.pose.position.y, m.pose.position.z = map(float, t[:3, 3])
            q = Rotation.from_matrix(t[:3, :3]).as_quat()
            m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = map(float, q)
            result.append(m)
        return result


def marker(ns, idx, kind):
    m = Marker(ns=ns, id=idx, type=kind, lifetime=Duration(nanosec=650000000))
    m.header.frame_id = 'world'
    m.pose.orientation.w = 1.
    return m


class LiveView(Node):
    def __init__(self):
        super().__init__('cod_grasp_encoder_view')
        self.model = Model(Path(os.environ["OPENARM_RVIZ_MODEL"]).read_text())
        self.sample = None
        self.pub = self.create_publisher(MarkerArray, '/cod_grasp/live_robot', 1)
        if os.getenv('OPENARM_ROUTE', 'taught') in ('taught', 'adaptive', 'visual'):
            fixtures = self.create_publisher(MarkerArray, '/cod_grasp/view/scene', 1)
            scene = MarkerArray(markers=taught_markers())
            self.create_timer(.3, lambda: fixtures.publish(scene))
        self.create_subscription(JointState, '/cod_grasp/encoders', self.joints, qos_profile_sensor_data)
        self.create_timer(.1, self.draw)

    def joints(self, msg):
        stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
        self.sample = stamp, dict(zip(msg.name, msg.position))

    def draw(self):
        meshes = []
        if self.model and self.sample:
            stamp, positions = self.sample
            age = (self.get_clock().now().nanoseconds - stamp) * 1e-9
            publishers = self.get_publishers_info_by_topic('/cod_grasp/encoders')
            if (-.06 <= age <= .35 and len(publishers) == 1 and (publishers[0].node_name, publishers[0].node_namespace) == ('cod_snack_native_trial', '/')
                    and all(math.isfinite(positions.get(n, math.nan)) for n in (*JOINTS, LEFT_FINGER))):
                meshes = self.model.markers(positions)
        status = marker('status', 0, Marker.TEXT_VIEW_FACING)
        status.pose.position.z = 1.05
        status.scale.z = .045
        status.color.a = 1.
        if meshes:
            status.text = 'Live CAN encoders'
            status.color.g = .9
        else:
            status.text = 'Waiting for fresh CAN encoders'
            status.color.r = 1.
            status.color.g = .65
        self.pub.publish(MarkerArray(markers=[*meshes, status]))


if __name__ == '__main__':
    rclpy.init()
    n = LiveView()
    try:
        rclpy.spin(n)
    finally:
        n.destroy_node()
        rclpy.try_shutdown()
