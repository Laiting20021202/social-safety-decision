"""Reconnect the two camera domains, Thor's temporal model and the workstation RViz."""
import hashlib
import os
from pathlib import Path
import tempfile
import subprocess
import sys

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
docker cp "$1/hardware/hand_guided/temporal_input.py" "openarm-dev:/tmp/openarm-temporal-input-$2.py"
docker cp "$1/hardware/hand_guided/temporal_input.py" "openarm-dev:$dest/temporal_input.py"
docker exec -i openarm-dev bash -se -- "$dest" <<'RELAY'
set -eu
set +u
source /opt/ros/humble/setup.bash
unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp
mapfile -t pids < <(pgrep -f '^python3 -u /tmp/[^ ]+/camera_domains[.]py$' || true)
if (( ${#pids[@]} > 1 )); then echo 'Multiple camera relays; inspect their ownership.' >&2; exit 1; fi
if (( ${#pids[@]} == 1 )); then
    pid=${pids[0]}
    readarray -d '' -t args < "/proc/$pid/cmdline"
    old=$(sha256sum "${args[2]}" | cut -d' ' -f1)
    new=$(sha256sum "$1/camera_domains.py" | cut -d' ' -f1)
    if [[ $old != "$new" && ${args[2]} != "/tmp/openarm-teach-rgbd-$old/camera_domains.py" &&
          $old != 45ee628465fefb7324e266f1e978f601dbf88a4bc8bb24c794085c3fc46a6941 ]]; then
        echo "Camera relay revision is unknown: ${args[2]}" >&2; exit 1
    fi
    if [[ $old == "$new" ]] && python3 "$1/camera_domains.py" --check-chest; then exit 0; fi
    echo '正在更新或恢復胸口 RGB-D 影像轉送。'
    python3 - "$pid" "${args[2]}" <<'STOP_RELAY'
import os, signal, sys
from pathlib import Path
pid = int(sys.argv[1])
fd = os.pidfd_open(pid)
try:
    if (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\\0')[:3] != [b'python3', b'-u', os.fsencode(sys.argv[2])]:
        raise SystemExit('camera relay owner changed')
    signal.pidfd_send_signal(fd, signal.SIGTERM)
finally:
    os.close(fd)
STOP_RELAY
    for i in {1..30}; do [[ -e /proc/$pid/exe ]] || break; sleep .1; done
    [[ ! -e /proc/$pid/exe ]] || exit 1
fi
nohup python3 -u "$1/camera_domains.py" </dev/null >"$1/relay.log" 2>&1 &
RELAY
'''

THOR = '''set -eu
exec 9>"$HOME/.local/state/openarm-teach/temporal-start.lock"; flock 9
image=$2
app="$PWD/$1/hardware/hand_guided"
codec="$PWD/$1/hardware/retail_grasp/temporal_packet.py"
name=openarm-teach-temporal
docker image inspect "$image" >/dev/null
chmod 755 "$app"
chmod 644 "$app/temporal_input.py" "$app/temporal_view.py" "$app/chest-survey.json" "$codec"
if docker container inspect "$name" >/dev/null 2>&1; then
    test "$(docker inspect -f '{{index .Config.Labels "org.openarm.role"}}' "$name")" = teach-temporal
    if test "$(docker inspect -f '{{.Image}}' "$name")" = "$image" &&
        files=$(docker exec "$name" sh -ec 'test "$ROS_DOMAIN_ID" = 88 && test "$OPENARM_TEMPORAL_INPUT_FILE" = /dev/shm/openarm-temporal-rgbd && sha256sum /teach/temporal_input.py /teach/temporal_view.py "$CHEST_SURVEY" /view/temporal_packet.py' 2>/dev/null | cut -d' ' -f1) &&
        test "$files" = "$(sha256sum "$app/temporal_input.py" "$app/temporal_view.py" "$app/chest-survey.json" "$codec" | cut -d' ' -f1)"; then
        exit 0
    fi
    docker rm -f "$name" >/dev/null
fi
docker run -d --name "$name" --label org.openarm.role=teach-temporal --network host \
    --runtime=nvidia --cap-drop ALL --security-opt no-new-privileges \
    -e OPENARM_TEMPORAL_INPUT_FILE=/dev/shm/openarm-temporal-rgbd -e ROS_DOMAIN_ID=88 -e RMW_IMPLEMENTATION=rmw_fastrtps_cpp -e CHEST_SURVEY=/teach/chest-survey.json \
    -v "$app:/teach:ro" -v "$codec:/view/temporal_packet.py:ro" --entrypoint bash "$image" -ec 'source /opt/ros/jazzy/setup.bash
    unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE
    export PYTHONPATH=/view:/opt/openarm-temporal/src:${PYTHONPATH:-}
    exec python3 -u /teach/temporal_view.py' >/dev/null
'''


def start_input_link(revision):
    state = Path(os.environ.get('XDG_RUNTIME_DIR') or f'/tmp/openarm-view-{os.getuid()}')/'openarm-temporal-input'
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=state, delete=False) as output:
        output.write(revision)
    os.replace(output.name, state/'revision')
    script = HERE/'temporal_input.py'
    command = ['/usr/bin/python3', str(script), 'connect', f'/tmp/openarm-temporal-input-{revision}.py', str(state), revision]
    start_worker(f'openarm-temporal-input-{revision[:20]}', command, state)


def start_worker(unit, command, state):
    if subprocess.run(['systemctl','--user','show-environment'], stdout=subprocess.DEVNULL,
                      stderr=subprocess.DEVNULL).returncode == 0:
        if subprocess.run(['systemctl','--user','is-active','--quiet',unit+'.service']).returncode:
            args = ['systemd-run','--user','--quiet','--collect','--unit='+unit]
            if os.environ.get('SSH_AUTH_SOCK'):
                args.append('--setenv=SSH_AUTH_SOCK='+os.environ['SSH_AUTH_SOCK'])
            subprocess.run([*args, *command], check=True)
        return
    with (state/'link.log').open('ab') as log:
        subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)


def sources(cameras_only=False):
    revision = hashlib.sha256((HERE/'temporal_input.py').read_bytes()).hexdigest()
    camera_files = [SITE_DIR + name for name in ('camera_domains.py', 'temporal_input.py')]
    camera_code = stage('tidybot_openarm', camera_files)
    relay = hashlib.sha256((HERE/'camera_domains.py').read_bytes()).hexdigest()
    if cameras_only:
        # The physical fusion viewer consumes domain 4 directly. Copy just the shared
        # RGB-D reader, without starting or replacing the separate teaching-domain relay.
        install = """set -eu
dest=/tmp/openarm-teach-rgbd-$2
docker exec openarm-dev mkdir -p "$dest"
docker cp "$1/hardware/hand_guided/camera_domains.py" "openarm-dev:$dest/camera_domains.py"
docker cp "$1/hardware/hand_guided/temporal_input.py" "openarm-dev:$dest/temporal_input.py"
"""
        subprocess.run(remote('tidybot_openarm',['bash','-ec',install,'stage',camera_code,relay]),check=True)
    else:
        subprocess.run(remote('tidybot_openarm', ['bash', '-ec', CAMERA, 'start', camera_code, revision]), check=True)
    environment = ('source /root/openarm/environment.sh 4 >/dev/null; '
                   'unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; '
                   f'export PYTHONPATH="/tmp/openarm-teach-rgbd-{relay}:$PYTHONPATH"; '
                   'export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; exec python3 -u -')
    camera_error = None
    try:
        with (HERE/'chest_depth.py').open('rb') as program:
            subprocess.run(remote('tidybot_openarm', ['docker','exec','-i','openarm-dev','bash','-ec',environment]),
                           stdin=program, check=True, timeout=110)
    except (OSError, subprocess.SubprocessError) as exc:
        camera_error = exc
    if cameras_only:
        if camera_error: raise RuntimeError("雙 D415 尚未就緒") from camera_error
        return
    thor_files = [SITE_DIR + name for name in ('temporal_view.py', 'temporal_input.py', 'chest-survey.json')]
    thor_code = stage('thor', [*thor_files, 'hardware/retail_grasp/temporal_packet.py'])
    subprocess.run(remote('thor', ['bash','-ec',THOR,'start',thor_code,IMAGE]), check=True)
    start_input_link(revision)
    if camera_error:
        raise RuntimeError('Thor 已準備接收，胸口 D415 尚未確認就緒。') from camera_error


def main():
    if sys.argv[1:] == ["--cameras-only"]:
        sources(cameras_only=True)
        return
    sources()
    if sys.argv[1:] == ['--sources-only']:
        return
    subprocess.run([str(HERE / 'rviz.sh')], check=True)
    config = subprocess.check_output(['docker','inspect','-f','{{index .Config.Labels "org.openarm.teach.config"}}',
                                      'openarm-teach-rviz'], text=True).strip()
    folder = Path(os.environ.get('XDG_RUNTIME_DIR') or '/tmp')/f'openarm-teach-view-{os.getuid()}-{config}'
    start_worker('openarm-teach-preview-'+config[:20],
                 ['/usr/bin/python3', str(HERE.parent/'retail_grasp/preview_receiver.py'), str(folder), config, '--teach'], folder)
    subprocess.run(['docker','exec','openarm-teach-rviz','bash','/opt/right-curl/app/env.sh','bash','-ec',
                    'unset FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE; '
                    'exec python3 /view/temporal_bridge.py --verify-teach'], check=True, timeout=65)


if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
