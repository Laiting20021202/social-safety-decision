"""Read-only ROS camera relay from the confirmed New NUC, with source checks."""

import base64
import json
from pathlib import Path
import shlex
import subprocess
import sys
import threading


def relay(cameras):
    import rclpy
    from rcl_interfaces.srv import GetParameters
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage

    rclpy.init()
    node = rclpy.create_node("cod_fixed_camera_reader", enable_rosout=False)
    peers = {}

    def identity(name, camera):
        srv = node.create_client(GetParameters, camera["node"] + "/get_parameters")
        if not srv.wait_for_service(timeout_sec=5):
            raise RuntimeError(f"No RealSense parameter service for {name}")
        pending = srv.call_async(GetParameters.Request(names=["serial_no"]))
        rclpy.spin_until_future_complete(node, pending, timeout_sec=3)
        result = pending.result() if pending.done() else None
        node.destroy_client(srv)
        if not result or len(result.values) != 1 or result.values[0].string_value.lstrip("_") != camera["serial"]:
            raise RuntimeError(f"RealSense serial does not match {name}")

    def send(message, name, kind, topic, camera):
        if message.header.frame_id != camera["frame"]:
            return
        # Humble subscriptions supply only the message. Pin the unique DDS source
        # from the ROS graph once discovery identifies the device's node.
        publishers = node.get_publishers_info_by_topic(topic)
        if not publishers:
            return
        if len(publishers) != 1:
            raise RuntimeError(f"More than one camera publisher on {topic}")
        endpoint = publishers[0]
        owner = endpoint.node_namespace.rstrip("/") + "/" + endpoint.node_name
        gid = bytes(endpoint.endpoint_gid)
        unknown_owner = (endpoint.node_namespace, endpoint.node_name) == (
            "_NODE_NAMESPACE_UNKNOWN_", "_NODE_NAME_UNKNOWN_")
        if unknown_owner and topic not in peers:
            return
        if owner != camera["node"] and not (unknown_owner and peers.get(topic) == gid):
            raise RuntimeError(f"Unexpected ROS camera publisher on {topic}")
        if not any(gid) or peers.setdefault(topic, gid) != gid:
            raise RuntimeError(f"Camera {name} restarted. Restart the perception process to verify its serial")
        encoded = base64.b64encode(serialize_message(message)).decode()
        print(json.dumps([name, kind, encoded], separators=(",", ":")), flush=True)

    try:
        for name, camera in cameras.items():
            identity(name, camera)
        for name, camera in cameras.items():
            for kind, msgtype, suffix in (("rgb", CompressedImage, "/color/image_raw/compressed"),
                                          ("info", CameraInfo, "/color/camera_info")):
                topic = camera["prefix"] + suffix

                def callback(message, name=name, kind=kind, topic=topic, camera=camera):
                    send(message, name, kind, topic, camera)

                node.create_subscription(msgtype, topic, callback, qos_profile_sensor_data)
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def attach(stack, reader, profile, serials, *, republish=True):
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage
    from fixed_profile import NUC

    cameras = {name: {**entry, "serial": serials[name]} for name, entry in profile.cameras.items()}
    script = ("source /opt/ros/humble/setup.bash; exec python3 - " + shlex.quote(json.dumps(cameras)))
    remote = shlex.join(["docker", "exec", "-i", "-e", f"ROS_DOMAIN_ID={profile.camera_domain}",
                         "-e", "PYTHONUNBUFFERED=1", profile.camera_container, "bash", "-c", script])
    source = Path(__file__).read_bytes()
    process = subprocess.Popen(
        ["ssh", "-T", "-x", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
         "-o", "ServerAliveInterval=1", "-o", "ServerAliveCountMax=3", NUC, remote],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    publishers = {
        (name, kind): reader.node.create_publisher(message_type, topic, qos_profile_sensor_data)
        for name in cameras for kind, message_type, topic in (
            ("rgb", CompressedImage, f"/cod_grasp/input/{name}"),
            ("info", CameraInfo, f"/cod_grasp/input/{name}/camera_info"))
    } if republish else {}

    def receive():
        try:
            frames()
        except (RuntimeError, ValueError, OSError) as exc:
            reader.failure = f"New NUC camera relay: {exc}"
        else:
            reader.failure = "New NUC camera relay closed"

    def frames():
        for line in process.stdout:
            name, kind, encoded = json.loads(line)
            message = deserialize_message(base64.b64decode(encoded, validate=True),
                                          CompressedImage if kind == "rgb" else CameraInfo)
            if message.header.frame_id != cameras[name]["frame"]:
                continue
            if kind == "info" and not profile.matches_info(name, message):
                raise ValueError(f"{name} CameraInfo differs from the surveyed calibration")
            # The diagnostic graph can translate both streams to its measured local clock.
            clock_offset = getattr(profile, "preview_clock_offset_ns", 0)
            if clock_offset is None:
                continue
            if clock_offset:
                stamp = message.header.stamp
                stamp.sec, stamp.nanosec = divmod(stamp.sec * 1_000_000_000 + stamp.nanosec - clock_offset,
                                                 1_000_000_000)
            # Normalize the internal optical-frame label without changing calibration.
            message.header.frame_id = name + "_color_optical_frame"
            if kind == "rgb":
                reader.receive(name, message)
            if republish:
                publishers[name, kind].publish(message)

    thread = threading.Thread(target=receive, name="new-nuc-cameras", daemon=True)

    def close():
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if thread.ident is not None:
            thread.join(timeout=3)
        process.stdout.close()
        process.stdin.close()

    stack.callback(close)
    process.stdin.write(source)
    process.stdin.close()
    thread.start()


if __name__ == "__main__":
    relay(json.loads(sys.argv[1]))
