"""Reconnect the two camera domains, Thor's temporal model and the workstation RViz."""
import json
import subprocess
import sys
import time

import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String

from site_capture import HERE, remote, stage

SITE_DIR = 'hardware/hand_guided/'
IMAGE = 'sha256:4f33bc82039e609860f0d1f72083d6c86ac9f18b761bb977036bc489ed8c48b3'

# Keep the native camera processes and reuse a matching image-only relay.
CAMERA = '''set -eu
exec 9>"$HOME/.local/state/openarm-teach/relay-start.lock"; flock 9
test "$(docker inspect -f '{{.State.Running}}' openarm-dev)" = true
file="$1/hardware/hand_guided/camera_domains.py"
version=$(sha256sum "$file" | cut -d' ' -f1)
dest="/tmp/openarm-teach-rgbd-$version"
docker exec openarm-dev mkdir -p "$dest"
docker cp "$file" "openarm-dev:$dest/camera_domains.py"
docker exec -i openarm-dev bash -se -- "$dest" <<'RELAY'
set -eu
for pid in $(pgrep -f '^python3 -u /tmp/[^ ]+/camera_domains[.]py$' || true); do
    readarray -d '' -t args < "/proc/$pid/cmdline"
    if cmp -s "${args[2]}" "$1/camera_domains.py"; then exit 0; fi
    echo "Existing camera relay uses a different revision at ${args[2]}" >&2
    exit 1
done
set +u
source /opt/ros/humble/setup.bash
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
nohup python3 -u "$1/camera_domains.py" </dev/null >"$1/relay.log" 2>&1 &
RELAY
'''

THOR = '''set -eu
exec 9>"$HOME/.local/state/openarm-teach/temporal-start.lock"; flock 9
image=$2
app="$PWD/$1/hardware/hand_guided"
name=openarm-teach-temporal
docker image inspect "$image" >/dev/null
chmod 755 "$app"
chmod 644 "$app/temporal_view.py" "$app/chest-survey.json"
if docker container inspect "$name" >/dev/null 2>&1; then
    test "$(docker inspect -f '{{index .Config.Labels "org.openarm.role"}}' "$name")" = teach-temporal
    if test "$(docker inspect -f '{{.Image}}' "$name")" = "$image" &&
        files=$(docker exec "$name" sh -ec 'test "$ROS_DOMAIN_ID" = 88; sha256sum /teach/temporal_view.py "$CHEST_SURVEY"' 2>/dev/null | cut -d' ' -f1) &&
        test "$files" = "$(sha256sum "$app/temporal_view.py" "$app/chest-survey.json" | cut -d' ' -f1)"; then
        exit 0
    fi
    docker rm -f "$name" >/dev/null
fi
docker run -d --name "$name" --label org.openarm.role=teach-temporal --network host \
    --runtime=nvidia --cap-drop ALL --security-opt no-new-privileges \
    -e ROS_DOMAIN_ID=88 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e CHEST_SURVEY=/teach/chest-survey.json \
    -v "$app:/teach:ro" --entrypoint bash "$image" -ec 'source /opt/ros/jazzy/setup.bash
    unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
    export PYTHONPATH=/opt/openarm-temporal/src:${PYTHONPATH:-}
    exec python3 -u /teach/temporal_view.py' >/dev/null
'''


def verify():
    rclpy.init(args=[])
    node = rclpy.create_node('teach_cloud_check')
    layers = ('surface', 'fixtures', 'pouches')
    samples = {}
    deadline = time.monotonic() + 55
    def receive(topic, msg):
        if topic == 'status':
            meta = json.loads(msg.data)
            if meta.get('engine') != 'temporal_mast3r_thin_chest':
                return
            stamp, value = meta['stamp_ns'], meta
        else:
            stamp = msg.header.stamp.sec * 10**9 + msg.header.stamp.nanosec
            if msg.header.frame_id != 'openarm_body_link0':
                return
            value = msg.width * msg.height
        if -.05 <= (time.time_ns() - stamp) / 1e9 <= 1.2:
            samples.setdefault(stamp, {})[topic] = value
        while len(samples) > 12:
            del samples[min(samples)]

    try:
        for topic in (*layers, 'status'):
            node.create_subscription(String if topic == 'status' else PointCloud2,
                     '/openarm_demo/temporal/' + topic, lambda m, key=topic: receive(key, m), qos_profile_sensor_data)
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.2)
            for stamp, frame in samples.items():
                if (len(frame) == 4 and frame['surface'] > 0 and time.time_ns() - stamp <= 1_200_000_000
                        and all(frame[k] == frame['status'][k] for k in layers)):
                    print(f"已接收本幀點雲，表面 {frame['surface']} 點、貨架候選 {frame['fixtures']} 格、"
                          f"包裝候選 {frame['pouches']} 格。", flush=True)
                    return
        raise RuntimeError('工作站未收到完整的新點雲。請核對 domain 4 的胸口 D415 彩色及對齊深度，'
                           '以及 Thor 的 docker logs --tail 15 openarm-teach-temporal。')
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    for host, program, names, extra in [
            ('tidybot_openarm', CAMERA, ['camera_domains.py'], []),
            ('thor', THOR, ['temporal_view.py', 'chest-survey.json'], [IMAGE])]:
        code = stage(host, [SITE_DIR + name for name in names])
        subprocess.run(remote(host, ['bash', '-ec', program, 'start', code, *extra]), check=True)
    subprocess.run([str(HERE / 'rviz.sh')], check=True)
    verify()


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
