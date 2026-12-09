"""Real ROS contexts verify camera and feedback domains without any CAN device."""

import time
import unittest
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, JointState

from ros_domains import controller_domain, joint_subscription
from active.vision import Cameras, RGBReader


class Domains(unittest.TestCase):
    def test_feedback_domain_requires_one_controller_or_uses_camera_default(self):
        with patch('ros_domains.manager_processes', return_value=[]):
            self.assertEqual(controller_domain(), 4)
        with patch('ros_domains.manager_processes', return_value=[object(), object()]):
            with self.assertRaisesRegex(RuntimeError, '多個'):
                controller_domain()

    def test_feedback_uses_controller_domain_and_keeps_camera_context_alive(self):
        for domain in (0, 4):
            with self.subTest(controller_domain=domain), ExitStack() as resources:
                camera_context = Context()
                rclpy.init(context=camera_context, domain_id=4)
                resources.callback(rclpy.try_shutdown, context=camera_context)
                camera = Node('domain_camera_test', context=camera_context)
                resources.callback(camera.destroy_node)
                executor = SingleThreadedExecutor(context=camera_context)
                resources.callback(executor.shutdown)
                control_context = camera_context
                if domain != 4:
                    control_context = Context()
                    rclpy.init(context=control_context, domain_id=domain)
                    resources.callback(rclpy.try_shutdown, context=control_context)
                publisher_node = Node('joint_state_broadcaster', context=control_context)
                resources.callback(publisher_node.destroy_node)
                publisher = publisher_node.create_publisher(JointState, '/joint_states', qos_profile_sensor_data)
                received = []
                with patch('ros_domains.controller_domain', return_value=domain), \
                        joint_subscription(camera, received.append) as reader:
                    deadline = time.monotonic() + 4
                    while time.monotonic() < deadline:
                        publisher.publish(JointState(name=['elbow'], position=[.12]))
                        rclpy.spin_once(camera, executor=executor, timeout_sec=.02)
                        owners = reader.get_publishers_info_by_topic('/joint_states')
                        if received and [(o.node_name, o.node_namespace) for o in owners] == [('joint_state_broadcaster', '/')]:
                            break
                    self.assertEqual(reader.context.get_domain_id(), domain)
                    self.assertEqual(camera.context.get_domain_id(), 4)
                    self.assertTrue(received)
                    self.assertEqual(received[-1].position[0], .12)
                    self.assertEqual([(o.node_name, o.node_namespace) for o in owners],
                                     [('joint_state_broadcaster', '/')])
                self.assertTrue(camera_context.ok())

    def test_active_camera_reader_works_while_control_context_is_domain_zero(self):
        with ExitStack() as resources:
            contexts = [Context(), Context()]
            for context, domain in zip(contexts, (0, 4)):
                rclpy.init(context=context, domain_id=domain)
                resources.callback(rclpy.try_shutdown, context=context)
            control = Node('domain_control_test', context=contexts[0])
            resources.callback(control.destroy_node)
            publishers = {}
            for name in ('camera1', 'fixed_left'):
                node = Node(name, namespace='/camera', context=contexts[1])
                resources.callback(node.destroy_node)
                publishers[name] = node.create_publisher(
                    CompressedImage, f'/camera/{name}/color/image_raw/compressed', qos_profile_sensor_data)
            cameras = Cameras.__new__(Cameras)
            cameras.node, cameras.reader, cameras.evidence = control, RGBReader((180, 320)), None
            jpeg = cv2.imencode('.jpg', np.zeros((180, 320, 3), dtype='u1'))[1].tobytes()
            with patch.dict(sys.modules, chest_depth=SimpleNamespace(camera_owner=lambda *_: ('serial-verified',))), cameras:
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline:
                    for name, publisher in publishers.items():
                        msg = CompressedImage(format='jpeg', data=jpeg)
                        msg.header.frame_id = name + '_color_optical_frame'
                        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(time.time_ns(), 10**9)
                        publisher.publish(msg)
                    time.sleep(.03)
                    frames, *_ = cameras.reader.snapshot()
                    if len(frames) == 2:
                        break
                self.assertEqual(set(frames), set(publishers))
                self.assertEqual(cameras.reader.node.context.get_domain_id(), 4)
                self.assertEqual(control.context.get_domain_id(), 0)
            self.assertFalse(cameras.reader.thread.is_alive())
            self.assertTrue(contexts[0].ok())


if __name__ == '__main__':
    unittest.main()
