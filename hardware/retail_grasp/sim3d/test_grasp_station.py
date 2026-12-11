"""The simulator selects only device I/O and keeps the production ROS client."""

from contextlib import ExitStack
import os
import unittest
from unittest.mock import MagicMock, patch

from grasp_test import CHEST, WRIST, camera_reader, isaac_io
from single.capture import RGB


class DeviceBoundary(unittest.TestCase):
    def test_simulation_refuses_a_hardware_domain_or_remote_discovery(self):
        for domain, local in (("4", "1"), ("198", "0")):
            with patch.dict(os.environ, OPENARM_GRASP_IO="isaac", ROS_DOMAIN_ID=domain, ROS_LOCALHOST_ONLY=local):
                with self.assertRaisesRegex(RuntimeError, "domain 198"):
                    isaac_io()

    def test_only_simulated_camera_transport_changes(self):
        for simulation in (False, True):
            env = dict(OPENARM_GRASP_IO="isaac" if simulation else "", ROS_DOMAIN_ID="198",
                       ROS_LOCALHOST_ONLY="1")
            with self.subTest(simulation=simulation), patch.dict(os.environ, env), ExitStack() as stack:
                stack.enter_context(patch("grasp_test.rclpy.try_shutdown"))
                init = stack.enter_context(patch("grasp_test.rclpy.init"))
                factory = stack.enter_context(patch("grasp_test.RGBReader"))
                ssh = stack.enter_context(patch("grasp_test.camera_echo"))
                sample_request = stack.enter_context(patch("grasp_test.REFERENCE"))
                (sample_request / "request.json").read_text.return_value = '{"chest":{"size":[360,640]}}'
                reader = camera_reader(stack, relay=True)
                self.assertEqual(init.call_args.kwargs["domain_id"], 198 if simulation else 4)
                self.assertIs(reader, factory.return_value)
                jobs = reader.node.create_subscription.call_args_list if simulation else ssh.call_args_list
                self.assertEqual(len(jobs), 2)
                for name, call in zip((CHEST, WRIST), jobs):
                    self.assertEqual(call.args[1], f"/camera/{name}{RGB}" if simulation else name)
                    img = MagicMock()
                    call.args[2](img)
                    reader.receive.assert_called_with(name, img)
                    reader.node.create_publisher.return_value.publish.assert_called_with(img)
                if simulation:
                    ssh.assert_not_called()
