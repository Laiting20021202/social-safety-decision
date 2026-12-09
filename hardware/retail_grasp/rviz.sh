#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
name=laiting-openarm-cod-rviz
domain=$(< "$here/ros-domain-id")
[[ $domain =~ ^[0-9]+$ ]] || { echo 'Invalid physical ROS domain' >&2; exit 1; }
# The camera and model services are independent of the actuator lifecycle.
if ! timeout -k 2 140 "$here/../hand_guided/teach" rviz --sources-only; then
    echo 'Thor RGB-D 來源尚未就緒。RViz 會持續等待即時點雲。' >&2
fi
# Transfer native link geometry separately from short-lived motor data.
models=${XDG_STATE_HOME:-$HOME/.local/state}/openarm-cod-grasp/rviz-models
mkdir -p "$models"
urdf=$(mktemp "$models/native-XXXXXXXX")
trap 'rm -f -- "$urdf"' EXIT
LC_ALL=C.UTF-8 ssh -T -x -o BatchMode=yes -o ConnectTimeout=5 tidybot_openarm "printf '%s\n' \"\$SSH_CONNECTION\"; exec docker exec -i openarm-dev bash -se -- $domain" > "$urdf" <<'MODEL'
source /root/openarm/environment.sh "$1" >/dev/null
file=$(ros2 pkg prefix --share openarm_description)/urdf/robot/v10.urdf.xacro
exec xacro "$file" arm_type:=v10 bimanual:=true ros2_control:=true use_fake_hardware:=false right_can_interface:=can0 left_can_interface:=can1 gravity_compensation_scale:=0.6
MODEL
# Bind viewer reuse to the LAN endpoints of this actual SSH connection.
read -r station_ip _ nuc_ip _ < "$urdf"
sed -i '1d' "$urdf"
python3 - "$urdf" <<'PYCHK'
import sys
from xml.etree import ElementTree
root = ElementTree.parse(sys.argv[1]).getroot()
assert root.find("./link[@name='world']") is not None
assert all(root.find(f"./joint[@name='openarm_{s}_joint{i}']") is not None
           for s in ('left','right') for i in range(1,8))
PYCHK
model="$models/$(sha256sum "$urdf" | cut -d' ' -f1).urdf"
if [[ ! -e $model ]]; then mv "$urdf" "$model"; fi
route=${OPENARM_ROUTE:-taught}
left_rgb=${OPENARM_LEFT_RGB_TOPIC:-/camera/fixed_left/color/image_raw}
left_rgb=${left_rgb%/compressed}
[[ $left_rgb =~ ^(/[a-zA-Z_][a-zA-Z0-9_]*)+$ ]] || { echo 'Invalid external camera image topic' >&2; exit 2; }
viewer_alive() {
    docker exec "$name" sh -c 'pgrep -x rviz2 >/dev/null && pgrep -f "^python3 /trial/viewer.py$" >/dev/null && pgrep -f "^python3 /trial/temporal_bridge.py$" >/dev/null' 2>/dev/null
}
camera_hash=$(sha256sum "$here/../hand_guided/camera_domains.py" | cut -d' ' -f1)
version=$(cd "$here" && { sha256sum ros-domain-id rviz.sh temporal_bridge.py temporal_packet.py preview_receiver.py viewer.py kinematics.py live-encoders.rviz route.py shelf-route.json taught.py taught_scene.py taught-route.json "$model"; printf '%s\n' "$here" "$station_ip" "$nuc_ip" "$left_rgb" "$route" "$camera_hash"; } | sha256sum | cut -d' ' -f1)
preview_dir="${XDG_RUNTIME_DIR:-/tmp}/openarm-retail-view-$(id -u)-$version"
mkdir -p -m 700 "$preview_dir"
start_receiver() {
    local unit="openarm-retail-$1-${version:0:20}"
    shift
    if systemctl --user show-environment >/dev/null 2>&1; then
        systemctl --user is-active --quiet "$unit.service" && return 0
        local env_args=()
        if [[ -n ${SSH_AUTH_SOCK:-} ]]; then env_args=(--setenv="SSH_AUTH_SOCK=$SSH_AUTH_SOCK"); fi
        systemd-run --user --quiet --collect --unit="$unit" "${env_args[@]}" \
            /usr/bin/python3 "$here/preview_receiver.py" "$preview_dir" "$version" "$@"
    else
        setsid -f python3 "$here/preview_receiver.py" "$preview_dir" "$version" "$@" \
            </dev/null >>"$preview_dir/receiver.log" 2>&1
    fi
}
connect_preview() {
    start_receiver preview
    start_receiver rgb --rgb "/tmp/openarm-teach-rgbd-$camera_hash/camera_domains.py" "$left_rgb"
}
if docker container inspect "$name" >/dev/null 2>&1; then
    role=$(docker inspect -f '{{index .Config.Labels "org.openarm.trial.role"}}' "$name")
    [[ $role == cod-grasp-viewer ]] || { echo "$name is owned by another application" >&2; exit 1; }
    if [[ $(docker inspect -f '{{index .Config.Labels "org.openarm.trial.version"}}' "$name") == "$version" ]] &&
       [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]] &&
       viewer_alive; then connect_preview; exit 0; fi
    docker rm -f "$name" >/dev/null
fi
auth=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
[[ -r "$auth" ]] || auth="$HOME/.Xauthority"
[[ -n ${DISPLAY:-} && -r "$auth" ]] || { echo 'RViz requires the workstation X11 display and its cookie' >&2; exit 1; }
viewer_image=${OPENARM_TEST_IMAGE:-laiting-openarm-test:humble}
viewer_prefix=()
viewer_env=native
if ! docker image inspect "$viewer_image" >/dev/null 2>&1; then
    viewer_image=${OPENARM_RVIZ_IMAGE:-laiting-openarm-safety:humble}
    viewer_prefix=(/opt/right-curl/app/env.sh bash)
    viewer_env=gateway
fi
docker run --rm -d --init --name "$name" --label org.openarm.trial.role=cod-grasp-viewer \
    --label "org.openarm.trial.version=$version" --network host --cap-drop ALL --security-opt no-new-privileges \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e ROS_HOME=/tmp/ros -e PYTHONDONTWRITEBYTECODE=1 \
    -e "OPENARM_LEFT_RGB_TOPIC=$left_rgb" -e OPENARM_ROUTE="$route" -e OPENARM_RVIZ_MODEL=/trial-native.urdf -v "$model:/trial-native.urdf:ro" -e ROS_DOMAIN_ID="$domain" -e ROS_LOCALHOST_ONLY=0 -e DISPLAY -e XAUTHORITY=/tmp/display.xauth \
    -e LIBGL_ALWAYS_SOFTWARE=1 -e QT_X11_NO_MITSHM=1 \
    -v "$auth:/tmp/display.xauth:ro" -v /tmp/.X11-unix:/tmp/.X11-unix:ro -v "$here:/trial:ro" \
    -v "$preview_dir:/run/retail-cloud:ro" -e VIEWER_ENV="$viewer_env" --entrypoint bash "$viewer_image" "${viewer_prefix[@]}" -ec '
        if [[ $VIEWER_ENV == native ]]; then source /root/openarm/environment.sh "$ROS_DOMAIN_ID" >/dev/null; fi
        unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
        python3 /trial/temporal_bridge.py & temporal=$!
        python3 /trial/viewer.py & viewer=$!
        rviz2 -d /trial/live-encoders.rviz --ros-args -r __node:=cod_grasp_rviz & window=$!
        wait -n "$viewer" "$window" "$temporal"
    ' >/dev/null
for ((i=0; i<40; i++)); do
    if viewer_alive; then connect_preview; exit 0; fi
    sleep .15
done
echo 'RViz failed to start on the workstation' >&2
exit 1
