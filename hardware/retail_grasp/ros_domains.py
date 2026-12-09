"""Observe the existing controller domain and subscribe without relaying commands."""

import os
import threading
from contextlib import ExitStack, contextmanager
from pathlib import Path

MANAGER = '/opt/ros/humble/lib/controller_manager/ros2_control_node'
CAMERA_DOMAIN = 4


def manager_processes(proc=Path('/proc')):
    found = []
    for process in proc.glob('[0-9]*'):
        try:
            if os.readlink(process / 'exe') == MANAGER:
                found.append(process)
        except FileNotFoundError:
            continue
    return found


def process_domain(process):
    env = dict(item.split(b'=', 1) for item in (process / 'environ').read_bytes().split(b'\0') if b'=' in item)
    return int(env.get(b'ROS_DOMAIN_ID', b'0'))


def controller_domain(default=CAMERA_DOMAIN):
    processes = manager_processes()
    if not processes:
        return default
    if len(processes) != 1:
        raise RuntimeError('無法選擇多個原生控制器的關節回授。')
    return process_domain(processes[0])


@contextmanager
def joint_subscription(camera_node, callback):
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    domain = controller_domain()
    if domain == camera_node.context.get_domain_id():
        subscription = camera_node.create_subscription(JointState, '/joint_states', callback, qos_profile_sensor_data)
        try:
            yield camera_node
        finally:
            camera_node.destroy_subscription(subscription)
        return
    with ExitStack() as resources:
        context = Context()
        rclpy.init(context=context, domain_id=domain)
        resources.callback(rclpy.try_shutdown, context=context)
        reader = Node(camera_node.get_name() + '_joint_reader', context=context,
                      enable_rosout=False, start_parameter_services=False)
        resources.callback(reader.destroy_node)
        reader.create_subscription(JointState, '/joint_states', callback, qos_profile_sensor_data)
        executor = SingleThreadedExecutor(context=context)
        resources.callback(executor.shutdown)
        executor.add_node(reader)
        stopped = threading.Event()

        def receive():
            while not stopped.is_set() and context.ok():
                executor.spin_once(timeout_sec=.1)

        thread = threading.Thread(target=receive, daemon=True)
        thread.start()

        def stop():
            stopped.set()
            executor.wake()
            thread.join()

        resources.callback(stop)
        yield reader
