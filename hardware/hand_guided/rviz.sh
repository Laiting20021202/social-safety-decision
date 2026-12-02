#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
name=openarm-teach-rviz
role=org.openarm.teach.viewer
image=${OPENARM_TEACH_VIEWER_IMAGE:-laiting-openarm-safety:humble}
auth=${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}
[[ -r "$auth" ]] || auth="$HOME/.Xauthority"
[[ -n ${DISPLAY:-} && -r "$auth" ]] || { echo 'RViz needs the workstation display and its X11 cookie.' >&2; exit 1; }
image_id=$(docker image inspect -f '{{.Id}}' "$image")
view="$here/../retail_grasp"
config=$({ sha256sum "$here/temporal.rviz" "$here/rviz.sh" "$view"/{temporal_bridge,temporal_packet,preview_receiver}.py; } | sha256sum | cut -d' ' -f1)
preview="${XDG_RUNTIME_DIR:-/tmp}/openarm-teach-view-$(id -u)-$config"
mkdir -p -m 700 "$preview"
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/openarm-teach-rviz-$(id -u).lock"
flock 9
if docker container inspect "$name" >/dev/null 2>&1; then
    read -r owner running id version < <(docker inspect -f '{{index .Config.Labels "org.openarm.teach.viewer"}} {{.State.Running}} {{.Image}} {{index .Config.Labels "org.openarm.teach.config"}}' "$name")
    [[ $owner == temporal ]] || { echo "Container name $name is already occupied." >&2; exit 1; }
    if [[ $running == true && $id == "$image_id" && $version == "$config" ]]; then
        echo '示教 RViz 已在工作站開啟 temporal.rviz'
        exit 0
    fi
    docker rm -f "$name" >/dev/null
fi
docker run --rm -d --init --name "$name" --label "$role=temporal" --label "org.openarm.teach.config=$config" \
  --network host --cap-drop ALL --security-opt no-new-privileges --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e ROS_HOME=/tmp/ros -e DISPLAY -e XAUTHORITY=/tmp/teach.xauth \
  -e ROS_DOMAIN_ID=88 -e ROS_LOCALHOST_ONLY=0 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
  -e LIBGL_ALWAYS_SOFTWARE=1 -e QT_X11_NO_MITSHM=1 \
  -v "$auth:/tmp/teach.xauth:ro" -v /tmp/.X11-unix:/tmp/.X11-unix:ro \
  -v "$view:/view:ro" -v "$preview:/run/retail-cloud:ro" -v "$here/temporal.rviz:/teach/temporal.rviz:ro" --entrypoint bash "$image_id" \
  /opt/right-curl/app/env.sh bash -ec 'unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
    python3 /view/temporal_bridge.py --teach & bridge=$!
    rviz2 -d /teach/temporal.rviz --ros-args -r __node:=teach_temporal_rviz & window=$!
    wait -n "$bridge" "$window"' >/dev/null
echo '已在工作站開啟示教 RViz temporal.rviz'
