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
LAB = 'openarm-dev'
OLD = 'laiting-openarm-gateway'
ENV = 'source /root/openarm/environment.sh 0 >/dev/null; export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; '


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def info(name):
    return json.loads(output('docker', 'inspect', name))[0]


def preflight(tag, idle=False, quiet=False):
    data = collect(['can0', 'can1'], .6, LAB, expect_idle=idle)
    (HERE / (tag + '.json')).write_text(json.dumps(data))
    findings = data['summary']['findings']
    print(tag, [(f.get('interface'), f['code']) for f in findings], flush=True)
    if any(f['level'] != 'info' and f['code'] != 'NO_RX_EVIDENCE' for f in findings):
        raise RuntimeError('CAN preflight failed: ' + tag)
    for key in ('processes', 'containers'):
        if data[key]['returncode']:
            raise RuntimeError('could not inspect ' + key)
    if data['gateway']['inspect']['returncode']:
        raise RuntimeError('could not identify openarm-dev')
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


def stage_lab():
    path = output('docker','exec',LAB,'mktemp','-d','/tmp/cod-native-XXXXXXXX')
    subprocess.run(['docker','cp',str(HERE) + '/.',LAB + ':' + path], check=True)
    binary = shutil.which('candump')
    if not binary:
        raise RuntimeError('NUC can-utils candump is missing')
    subprocess.run(['docker','cp',binary,LAB + ':' + path + '/candump'],check=True)
    return path


def lab(path, command, **kwargs):
    return subprocess.run(['docker','exec', *kwargs.pop('options', []), LAB,'bash','-ec',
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


def run(mode):
    installation = info(LAB)
    if not installation['State']['Running'] or installation['HostConfig']['NetworkMode'] != 'host':
        raise RuntimeError('expected the running host-network openarm-dev installation')
    preflight('initial')
    current = owners()
    print('CAN host', os.uname().nodename, 'lab', installation['Id'][:12], 'control owners', current, flush=True)
    if mode == 'check':
        if not current:
            print('CAN links available. No active controller. Motor status requires fresh replies.', flush=True)
            return 0
        path = stage_lab()
        return lab(path, 'exec python3 cycle.py check').returncode
    claim_run(HERE)
    require_heartbeat()
    path = stage_lab()
    print('Native driver log', LAB + ':' + path+'/launch.log', flush=True)
    lab(path,'bash build-native.sh',check=True)
    if current == [OLD]:
        stop_old()
    if owners():
        raise RuntimeError('another physical controller owns CAN: ' + str(owners()))
    preflight('before_native', idle=True)
    lab(path, """source overlay/install/local_setup.bash
        test "$(ros2 pkg prefix openarm_hardware)" = "$PWD/overlay/install"
        python3 -c 'import time,rclpy; rclpy.init(); n=rclpy.create_node("cod_check_domain"); time.sleep(1.2); assert ("controller_manager","/") not in n.get_node_names_and_namespaces(), "another ROS controller manager already exists on domain 0"'""", check=True)
    require_heartbeat()
    # Separate the process lifetime from SSH. Only shut down a process we started,
    # after the cycle records and verifies release at the measured support.
    lab(path, """source overlay/install/local_setup.bash
        echo $$ > launch.pid
        exec ros2 launch "$PWD/native.launch.py" arm_type:=v10 use_fake_hardware:=false \
          robot_controller:=joint_trajectory_controller right_can_interface:=can0 left_can_interface:=can1 \
          gravity_compensation_scale:=0.6 >launch.log 2>&1""", options=['-d'],check=True)
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and owners() != [LAB]:
        time.sleep(.12)
    try:
        if owners() != [LAB]:
            raise RuntimeError('native controller process failed to start')
        preflight('native_started')
        rc = lab(path, 'export OPENARM_SITE_READY=1; exec python3 -u cycle.py run',
                 options=['-i','-e','OPENARM_VERIFY_LED=' + os.environ.get('OPENARM_VERIFY_LED','0')]).returncode
    finally:
        lab(path, 'tail -12 launch.log')
        subprocess.run(['docker', 'cp', LAB + ':' + path + '/launch.log', str(HERE/'launch.log')], check=False)
        if lab(path,'test -f released-at-rest').returncode == 0:
            lab(path,'p=$(cat launch.pid); test -r "/proc/$p/cmdline"; grep -zFqx "$PWD/native.launch.py" "/proc/$p/cmdline"; kill -INT "$p"',check=True)
            deadline = time.monotonic()+12
            while owners() == [LAB] and time.monotonic() < deadline:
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
