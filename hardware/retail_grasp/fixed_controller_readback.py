"""Read the selected New NUC controller graph from inside its ROS container."""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def inspect(namespace):
    import rclpy
    from controller_manager_msgs.srv import ListControllers
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import String

    rclpy.init()
    node = rclpy.create_node("cod_fixed_controller_readback", enable_rosout=False)
    prefix = namespace.rstrip("/")
    description = []
    joint_topic = prefix + "/joint_states"
    node.create_subscription(String, prefix + "/robot_description", lambda msg: description.append(msg.data),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    try:
        client = node.create_client(ListControllers, prefix + "/controller_manager/list_controllers")
        if not client.wait_for_service(timeout_sec=4):
            raise RuntimeError("Selected controller manager is unavailable")
        reply = client.call_async(ListControllers.Request())
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
            publishers = node.get_publishers_info_by_topic(joint_topic)
            if len(publishers) > 1:
                raise RuntimeError(f"More than one publisher on {joint_topic}")
            if reply.done() and reply.result() is not None and description and publishers:
                owner = publishers[0]
                if (owner.node_name, owner.node_namespace) == ("joint_state_broadcaster", namespace):
                    return dict(robot_description=description[-1], peer=bytes(owner.endpoint_gid)[:12].hex(),
                                controllers=[dict(name=row.name, state=row.state, type=row.type,
                                                  claimed_interfaces=list(row.claimed_interfaces))
                                             for row in reply.result().controller])
        raise RuntimeError("Incomplete New NUC controller or robot description readback")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def readback(host, container, domain, namespace):
    source = ("source /opt/ros/humble/setup.bash && "
              "source /root/openarm/ros2_ws/install/local_setup.bash && "
              "exec /usr/bin/python3 - " + shlex.quote(namespace))
    remote = shlex.join(["docker", "exec", "-i", "-e", f"ROS_DOMAIN_ID={domain}", "-e",
                         "ROS_LOCALHOST_ONLY=0", "-e", "RMW_IMPLEMENTATION=rmw_fastrtps_cpp",
                         container, "bash", "-c", source])
    result = subprocess.run(
        ["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host, remote],
        input=Path(__file__).read_bytes(), capture_output=True, timeout=18)
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError("New NUC readback failed. " + (detail[-1] if detail else f"Exit {result.returncode}"))
    return json.loads(result.stdout)


if __name__ == "__main__":
    try:
        print(json.dumps(inspect(sys.argv[1])))
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
