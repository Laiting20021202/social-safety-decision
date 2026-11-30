"""Serialize physical ownership on the NUC and supervise one native ROS process."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import select
import subprocess
import sys
import time

from can_preflight import collect
from wire import BUS, checked, decode

HERE = Path(__file__).resolve().parent
BACKENDS = {'project': 'laiting-openarm-test', 'lab': 'openarm-dev'}
CONTAINER = BACKENDS.get(os.getenv('OPENARM_BACKEND', 'project'))
OLD = 'laiting-openarm-gateway'
ENV = 'source /root/openarm/environment.sh 0 >/dev/null; export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; '


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def info(name):
    return json.loads(output('docker', 'inspect', name))[0]


def preflight(tag, idle=False, quiet=False, inventory=True):
    data = collect(['can0', 'can1'], .6, expect_idle=idle)
    if inventory:
        selected = info(CONTAINER)
        data['native_container'] = {k: selected[k] for k in ('Id','Image','Name')}
    (HERE / (tag + '.json')).write_text(json.dumps(data))
    findings = data['summary']['findings']
    print(tag, [(f.get('interface'), f['code']) for f in findings], flush=True)
    if any(f['level'] != 'info' and f['code'] != 'NO_RX_EVIDENCE' for f in findings):
        raise RuntimeError('CAN preflight failed: ' + tag)
    for key in ('processes', 'containers'):
        if data[key]['returncode']:
            raise RuntimeError('could not inspect ' + key)
    if (idle or quiet) and any(f['code'] == 'TRAFFIC_OBSERVED' for f in findings):
        raise RuntimeError('CAN traffic continues with no known owner')


def owners():
    processes = [line.split() for line in output('ps', '-eo', 'pid=,comm=').splitlines()]
    pids = {p for p, name in processes if name.startswith('ros2_control_no')}
    found = []
    if pids:
        for name in output('docker', 'ps', '--format', '{{.Names}}').splitlines():
            inside = set(output('docker', 'top', name, '-eo', 'pid').split()) & pids
            if inside:
                pids -= inside
                # A completely isolated rehearsal can run alongside the CAN host.
                if info(name)['HostConfig']['NetworkMode'] != 'none':
                    found.extend([name] * len(inside))
    return sorted([*found, *pids])


def receive_rest():
    dump = subprocess.run(['timeout','2','candump','-L','-n','160','can0,010:7F0','can1,010:7F0'],
                          stdout=subprocess.PIPE, check=False)
    rows = dict(r for line in dump.stdout.splitlines() if (r := decode(line)))
    checked(rows, time.time(), enabled=False)
    for names in BUS.values():
        for slot, limit in [(0, .20), (1, .20), (3, .28)]:
            if abs(rows[names[slot]][1]) > limit:
                raise RuntimeError(names[slot] + ' is away from supported rest')


def stage_files():
    path = output('docker','exec',CONTAINER,'mktemp','-d','/tmp/cod-native-XXXXXXXX')
    subprocess.run(['docker','cp',str(HERE) + '/.',CONTAINER + ':' + path], check=True)
    binary = shutil.which('candump')
    if not binary:
        raise RuntimeError('NUC can-utils candump is missing')
    subprocess.run(['docker','cp',binary,CONTAINER + ':' + path + '/candump'],check=True)
    return path


def inside(path, command, **kwargs):
    return subprocess.run(['docker','exec', *kwargs.pop('options', []), CONTAINER,'bash','-ec',
                           ENV + 'cd "$1"; ' + command, 'bash',path], **kwargs)


def stop_old():
    old = info(OLD)
    label = old['Config']['Labels'] or {}
    if label.get('org.laiting.gateway_mode') != 'detour' or old['HostConfig']['RestartPolicy']['Name'] != 'no':
        raise RuntimeError('previous CAN owner is outside this trial')
    with (HERE/'gateway_idle.py').open() as code:
        state = subprocess.check_output(
            ['docker', 'exec', '-i', OLD, 'bash', '/opt/right-curl/app/env.sh', 'python3', '-'],
            stdin=code, text=True).strip()
    if state == 'UNCONFIGURED':
        preflight('unconfigured_old_gateway', quiet=True)
    elif state == 'ENCODERS':
        receive_rest()
    else:
        raise RuntimeError('unrecognized old gateway state')
    subprocess.run(['docker','stop','--timeout','15', old['Id']],check=True)


def claim_run(directory):
    # An SSH or shell replay of this specific staged run must never re-enable motors.
    with (directory / 'run-started').open('x') as marker:
        marker.write(str(time.time()))


def require_heartbeat():
    # Discard buffered data; require a new response from the connected launcher.
    while select.select([0], [], [], 0)[0]:
        if not os.read(0, 4096):
            raise RuntimeError('operator connection closed before native startup')
    if not select.select([0], [], [], 1.8)[0] or not os.read(0, 4096):
        raise RuntimeError('operator heartbeat missing before native startup')


def ensure_container():
    if CONTAINER == BACKENDS['project']:
        image = os.environ['OPENARM_PROJECT_ID']
        image_info = info(image)
        if (image_info['Config'].get('Labels') or {}).get('org.laiting.openarm.role') != 'native-test':
            raise RuntimeError('selected image does not carry the project native-test label')
        exists = subprocess.run(['docker','container','inspect',CONTAINER], stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL).returncode == 0
        if not exists:
            subprocess.run(['docker','run','-d','--init','--name',CONTAINER,'--network','host',
                            '--cap-drop','ALL','--cap-add','NET_RAW','--cap-add','SYS_NICE',
                            '--ulimit','rtprio=50:50','--ulimit','memlock=-1:-1','--security-opt','no-new-privileges',
                            '--label','org.laiting.openarm.trial=native-idle','--entrypoint','sleep',
                            image,'infinity'], check=True)
        current = info(CONTAINER)
        if (current['Image'] != image or current['HostConfig']['NetworkMode'] != 'host'
                or (current['Config'].get('Labels') or {}).get('org.laiting.openarm.trial') != 'native-idle'
                or current['Path'] != 'sleep' or current['Args'] != ['infinity']):
            raise RuntimeError('existing project container differs from the selected idle installation')
        if not current['State']['Running']:
            subprocess.run(['docker','start',CONTAINER],check=True)
    installation = info(CONTAINER)
    if not installation['State']['Running'] or installation['HostConfig']['NetworkMode'] != 'host':
        raise RuntimeError('expected running host-network container ' + CONTAINER)
    print('Selected', CONTAINER, installation['Id'][:12], 'image', installation['Image'], flush=True)


def run(mode):
    if CONTAINER is None or mode not in ('check','run'):
        raise ValueError('unknown backend or mode')
    preflight('initial', inventory=False)
    current = owners()
    print('CAN host', os.uname().nodename, 'control owners', current, flush=True)
    if mode == 'check':
        if not current:
            print('No active controller. Motor status requires current replies.', flush=True)
        else:
            dump = subprocess.run(['timeout','2','candump','-L','-n','160','can0,010:7F0','can1,010:7F0'],
                                  stdout=subprocess.PIPE, check=False)
            rows = checked(dict(r for line in dump.stdout.splitlines() if (r := decode(line))), time.time())
            print(json.dumps({'motor_status': {n:v[2] for n,v in rows.items()},
                              'positions': {n:v[1] for n,v in rows.items()}}), flush=True)
        return 0
    claim_run(HERE)
    require_heartbeat()
    ensure_container()
    path = stage_files()
    print('Native driver log', CONTAINER + ':' + path+'/launch.log', flush=True)
    inside(path, """python3 image/verify_runtime.py --check-fifo
        reader=$(command -v candump || echo ./candump)
        banner=$("$reader" -h 2>&1 || true)
        [[ "$banner" == *'CAN interface'* && "$banner" == *candump* ]]
        bash build-native.sh""", check=True)
    if current == [OLD]:
        stop_old()
    if owners():
        raise RuntimeError('another physical controller owns CAN: ' + str(owners()))
    preflight('before_native', idle=True)
    inside(path, """source overlay/install/local_setup.bash
        test "$(ros2 pkg prefix openarm_hardware)" = "$PWD/overlay/install"
        python3 -c 'import time,rclpy; rclpy.init(); n=rclpy.create_node("cod_check_domain"); time.sleep(1.2); assert ("controller_manager","/") not in n.get_node_names_and_namespaces(), "another ROS controller manager already exists on domain 0"'""", check=True)
    require_heartbeat()
    # Separate the process lifetime from SSH. Only shut down a process we started,
    # after the cycle records and verifies release at the measured support.
    inside(path, """source overlay/install/local_setup.bash
        echo $$ > launch.pid
        exec ros2 launch "$PWD/native.launch.py" arm_type:=v10 use_fake_hardware:=false \
          robot_controller:=joint_trajectory_controller right_can_interface:=can0 left_can_interface:=can1 \
          gravity_compensation_scale:=0.6 >launch.log 2>&1""", options=['-d'],check=True)
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and owners() != [CONTAINER]:
        time.sleep(.12)
    try:
        if owners() != [CONTAINER]:
            raise RuntimeError('native controller process failed to start')
        preflight('native_started')
        rc = inside(path, 'export OPENARM_SITE_READY=1; exec python3 -u cycle.py run --payload "$OPENARM_PAYLOAD"',
                 options=['-i','-e','OPENARM_PAYLOAD=' + os.environ['OPENARM_PAYLOAD'],
                          '-e','OPENARM_VERIFY_LED=' + os.environ.get('OPENARM_VERIFY_LED','0')]).returncode
    finally:
        inside(path, 'tail -12 launch.log')
        for name in ('launch.log','tracking.jsonl'):
            subprocess.run(['docker','cp',CONTAINER + ':' + path + '/' + name, str(HERE/name)],check=False)
        if inside(path,'test -f released-at-rest').returncode == 0:
            inside(path,'p=$(cat launch.pid); test -r "/proc/$p/cmdline"; grep -zFqx "$PWD/native.launch.py" "/proc/$p/cmdline"; kill -INT "$p"',check=True)
            deadline = time.monotonic()+12
            while owners() == [CONTAINER] and time.monotonic() < deadline:
                time.sleep(.15)
            if owners():
                raise RuntimeError('original run still owns the bus after confirmed release')
            preflight('after_native', idle=True)
        else:
            print('Inspect the native launch log and live drive support before changing ownership.', flush=True)
    return rc


if __name__ == '__main__':
    try:
        with open(f'/tmp/laiting-openarm-trial.{os.getuid()}.lock', 'a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sys.exit(run(sys.argv[1]))
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
