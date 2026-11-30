"""Publish short-lived RViz meshes from one live physical encoder sample."""
import math
import os
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray

from route import JOINTS, LEFT_FINGER


def transform(element):
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
        matrix[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return matrix


class Model:
    def __init__(self, xml):
        root = ElementTree.fromstring(xml)
        children = {}
        for j in root.findall('joint'):
            children.setdefault(j.find('parent').get('link'), []).append(j)
        self.chain = []
        def visit(parent):
            for j in children.get(parent, []):
                child = j.find('child').get('link')
                axis = j.find('axis')
                self.chain.append((parent, child, j.get('name'), j.get('type'), transform(j.find('origin')),
                                   np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else None, j.find('mimic')))
                visit(child)
        visit('world')
        self.visuals = []
        for link in root.findall('link'):
            for visual in link.findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is not None:
                    self.visuals.append((link.get('name'), transform(visual.find('origin')),
                                         mesh.get('filename'), np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')))

    def markers(self, positions):
        frames = {'world': np.eye(4)}
        for parent, child, name, kind, origin, axis, mimic in self.chain:
            frame = frames[parent] @ origin
            if kind != 'fixed':
                q = (positions[mimic.get('joint')] * float(mimic.get('multiplier', '1')) + float(mimic.get('offset', '0'))
                     if mimic is not None else positions[name])
                if kind == 'prismatic':
                    frame[:3, 3] += frame[:3, :3] @ (axis * q)
                else:
                    frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * q).as_matrix()
            frames[child] = frame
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
