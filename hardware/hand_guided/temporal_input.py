"""Transport synchronized, original chest D415 messages to the Thor display model over SSH."""
import fcntl
import os
from pathlib import Path
import shlex
import struct
import subprocess
import sys
import time

HEADER = struct.Struct('!4sQIII')
MAGIC = b'RGB1'
LIMITS = (2_000_000, 3_000_000, 65_536)
FRAME = 'camera1_color_optical_frame'
SUFFIXES = ('/color/image_raw/compressed', '/aligned_depth_to_color/image_raw/compressedDepth', '/color/camera_info')
INPUT = Path('/dev/shm/openarm-temporal-rgbd')


def stamp(msg):
    return msg.header.stamp.sec*10**9 + msg.header.stamp.nanosec


def read_frame(stream):
    header = stream.read(HEADER.size)
    if not header:
        return None
    if len(header) != HEADER.size:
        raise EOFError('Incomplete RGB-D header')
    magic, tick, *sizes = HEADER.unpack(header)
    if magic != MAGIC or any(not 0 < size <= cap for size,cap in zip(sizes, LIMITS)):
        raise ValueError('Invalid RGB-D header')
    messages = [stream.read(size) for size in sizes]
    if any(len(message) != size for message,size in zip(messages, sizes)):
        raise EOFError('Incomplete RGB-D messages')
    return tick, header, messages


def send():
    output = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # Middleware diagnostics must never be mixed into the binary stream.
    import message_filters
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage

    rclpy.init(domain_id=88)
    node = rclpy.create_node('teach_temporal_rgbd_sender')
    sources = [message_filters.Subscriber(node, kind, '/camera/d415'+suffix, qos_profile=qos_profile_sensor_data)
               for kind,suffix in zip((CompressedImage, CompressedImage, CameraInfo), SUFFIXES)]
    verified = {}
    ready = False
    last = 0
    def verify():
        nonlocal ready
        ready = False
        for sub in sources:
            name = sub.sub.topic_name
            endpoints = node.get_publishers_info_by_topic(name)
            if len(endpoints) != 1:
                return
            writer = endpoints[0]
            gid = bytes(writer.endpoint_gid)
            identity = (writer.node_namespace,writer.node_name)
            if identity == ('/', 'teach_rgbd_d415') and any(gid):
                verified[name] = gid
            elif identity != ('_NODE_NAMESPACE_UNKNOWN_', '_NODE_NAME_UNKNOWN_') or verified.get(name) != gid:
                return
        ready = True

    def receive(*triplet):
        nonlocal last
        tick = stamp(triplet[0])
        if (not ready or tick-last < 145_000_000 or not -50_000_000 <= time.time_ns()-tick <= 500_000_000
                or any(m.header.frame_id != FRAME for m in triplet)):
            return
        messages = [serialize_message(msg) for msg in triplet]
        sizes = [len(msg) for msg in messages]
        if all(0 < size <= cap for size,cap in zip(sizes,LIMITS)):
            output.write(HEADER.pack(MAGIC, tick, *sizes))
            for msg in messages:
                output.write(msg)
            output.flush()
            last = tick

    sync = message_filters.ApproximateTimeSynchronizer(sources, queue_size=10, slop=.025)
    sync.registerCallback(receive)
    node.create_timer(.5, verify)
    try:
        rclpy.spin(node)
    finally:
        output.close()
        node.destroy_node()
        rclpy.try_shutdown()


def accept(stream, path=INPUT):
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    last = 0
    try:
        while (frame := read_frame(stream)) is not None:
            tick, header, messages = frame
            if tick > last and -50_000_000 <= time.time_ns()-tick <= 650_000_000:
                with temporary.open('wb') as out:
                    out.write(header)
                    out.writelines(messages)
                os.replace(temporary, path)
                last = tick
    finally:
        temporary.unlink(missing_ok=True)


def load_frame(path, previous):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CameraInfo, CompressedImage

    with path.open('rb') as stream:
        mark = os.fstat(stream.fileno()).st_mtime_ns
        if mark == previous:
            return mark, None
        frame = read_frame(stream)
        if frame is None or stream.read(1):
            raise ValueError('Invalid local RGB-D packet')
        tick, _, data = frame
    messages = tuple(deserialize_message(buf, kind) for buf,kind in
                     zip(data,(CompressedImage,CompressedImage,CameraInfo)))
    ticks = tuple(stamp(msg) for msg in messages)
    if (ticks[0] != tick or max(ticks)-min(ticks) > 25_000_000
            or any(msg.header.frame_id != FRAME for msg in messages)):
        raise ValueError('RGB-D packet stamp or optical frame mismatch')
    return mark, messages


def connect(source, state, revision):
    # Only one sender and receiver per workstation. A new revision replaces the old worker.
    ssh = ['ssh','-T','-x','-o','BatchMode=yes','-o','ConnectTimeout=5',
           '-o','ServerAliveInterval=2','-o','ServerAliveCountMax=3']
    environment = ('source /opt/ros/humble/setup.bash >/dev/null; '
                   'unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; '
                   'export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; '
                   'exec python3 -u '+shlex.quote(source)+' send')
    sender = [*ssh,'tidybot_openarm',shlex.join(['docker','exec','openarm-dev','bash','-ec',environment])]
    receiver = [*ssh,'thor','docker exec -i openarm-teach-temporal python3 -u /teach/temporal_input.py receive']
    def current():
        return (state/'revision').read_text() == revision
    with (state/'link.lock').open('a+') as lock:
        while current():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                lock.seek(0)
                lock.truncate()
                lock.write(revision)
                lock.flush()
                break
            except BlockingIOError:
                lock.seek(0)
                if lock.read() == revision:
                    return
                time.sleep(.3)
        while current():
            processes = []
            try:
                source_process = subprocess.Popen(sender, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
                processes.append(source_process)
                try:
                    processes.append(subprocess.Popen(receiver, stdin=source_process.stdout))
                finally:
                    source_process.stdout.close()
                while all(p.poll() is None for p in processes) and current():
                    time.sleep(.5)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.terminate()
                for process in processes:
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
            time.sleep(1)


if __name__ == '__main__':
    if sys.argv[1:] == ['send']:
        send()
    elif sys.argv[1:] == ['receive']:
        accept(sys.stdin.buffer)
    elif len(sys.argv) == 5 and sys.argv[1] == 'connect':
        connect(sys.argv[2], Path(sys.argv[3]), sys.argv[4])
    else:
        sys.exit(2)
