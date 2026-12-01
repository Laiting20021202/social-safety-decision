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
from startup_feedback import probe_encoders, require_supported_feedback
from wire import BUS, checked, decode

HERE = Path(__file__).resolve().parent
BACKENDS = {'project': 'laiting-openarm-test', 'lab': 'openarm-dev'}
CONTAINER = BACKENDS.get(os.getenv('OPENARM_BACKEND', 'project'))
OLD = 'laiting-openarm-gateway'
ENV = ('source /root/openarm/environment.sh 0 >/dev/null; '
       'if [[ -z ${FASTRTPS_DEFAULT_PROFILES_FILE:-} ]]; then unset FASTRTPS_DEFAULT_PROFILES_FILE; fi; '
       'export ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; ')


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def info(name):
    return json.loads(output('docker', 'inspect', name))[0]


def snapshot(tag, idle=False, inventory=True):
    data = collect(['can0', 'can1'], .6, expect_idle=idle)
    if inventory:
        selected = info(CONTAINER)
        data['native_container'] = {k: selected[k] for k in ('Id','Image','Name')}
    (HERE / (tag + '.json')).write_text(json.dumps(data))
    findings = data['summary']['findings']
    print(tag, [(f.get('interface'), f['code'], f['evidence']) if f['code'] == 'CAN_STATE'
                else (f.get('interface'), f['code']) for f in findings], flush=True)
    return data


def repairable(report, fault):
    name = fault.get('interface')
    if name not in BUS:
        return False
    link = report['after'][name]['link'] or {}
    detail = link.get('linkinfo', {}).get('info_data', {})
    if link.get('parentbus') != 'usb' or detail.get('bittiming_const', {}).get('name') != 'pcan_usb_pro_fd':
        return False
    down = 'UP' not in link.get('flags', []) and detail.get('state') == 'STOPPED'
    code = fault['code']
    if code == 'CAN_STATE':
        return down or detail.get('state') in ('BUS-OFF', 'ERROR-PASSIVE', 'ERROR-WARNING')
    if code in ('BITRATE_MISMATCH', 'DATA_BITRATE_MISMATCH', 'FD_DISABLED'):
        return True
    return down and code in ('INTERFACE_DOWN', 'FD_UNVERIFIED', 'BITRATE_UNVERIFIED', 'DATA_BITRATE_UNVERIFIED')


def check_snapshot(data, tag, *, idle=False, allow_repair=False):
    findings = data['summary']['findings']
    for key in ('processes', 'containers'):
        if data[key]['returncode']:
            raise RuntimeError('could not inspect ' + key)
    if idle:
        for finding in findings:
            if finding['code'] in ('TRAFFIC_OBSERVED', 'NO_RX_EVIDENCE'):
                delta = finding['evidence']['delta']
                if delta['rx_packets'] or delta['tx_packets']:
                    raise RuntimeError('CAN traffic continues on ' + finding['interface'])
    faults = [f for f in findings if f['level'] != 'info' and f['code'] != 'NO_RX_EVIDENCE']
    if faults and not (allow_repair and all(repairable(data, f) for f in faults)):
        details = ', '.join(f"{f.get('interface') or 'host'} {f['evidence'] if f['code']=='CAN_STATE' else f['code']}"
                            for f in faults)
        raise RuntimeError(f'CAN preflight failed: {tag} ({details})')
    return sorted({f['interface'] for f in faults})


def preflight(tag, idle=False, quiet=False, inventory=True, allow_repair=False):
    data = snapshot(tag, idle, inventory)
    return check_snapshot(data, tag, idle=idle or quiet, allow_repair=allow_repair)


def recover_idle_links():
    # All retail launchers serialize on the NUC lock. Check other bus users again
    # immediately before bringing down only the affected project interfaces.
    before = snapshot('before_link_recovery', idle=True, inventory=False)
    buses = check_snapshot(before, 'before_link_recovery', idle=True, allow_repair=True)
    current = owners()
    if current:
        raise RuntimeError('CAN recovery requires idle arms; controller owners: ' + str(current))
    if buses:
        require_heartbeat()
        image = os.environ['OPENARM_PROJECT_ID'] if CONTAINER == BACKENDS['project'] else info(CONTAINER)['Image']
        print('復原閒置 CAN 介面', ', '.join(buses), flush=True)
        helper = ['docker', 'run', '--pull=never', '--rm', '--network', 'host', '--cap-drop', 'ALL',
                  '--cap-add', 'NET_ADMIN', '--security-opt', 'no-new-privileges', '--entrypoint', '/bin/sh', image]
        try:
            for bus in buses:
                detail = before['after'][bus]['link']['linkinfo']['info_data']
                configure = ''
                if (detail.get('bittiming', {}).get('bitrate') != 1000000
                        or detail.get('data_bittiming', {}).get('bitrate') != 5000000
                        or 'FD' not in (detail.get('ctrlmode') or [])):
                    configure = 'ip link set dev "$1" type can bitrate 1000000 dbitrate 5000000 fd on; '
                subprocess.run([*helper, '-ec', 'ip link set dev "$1" down; ' + configure + 'ip link set dev "$1" up',
                                'openarm-can', bus], check=True)
        finally:
            after = snapshot('after_link_recovery', idle=True, inventory=False)
        check_snapshot(after, 'after_link_recovery', idle=True)


def verify_startup_feedback():
    preflight('before_feedback', idle=True, inventory=False)
    if owners():
        raise RuntimeError('encoder check requires exclusive CAN ownership')
    require_heartbeat()
    try:
        samples = probe_encoders()
        (HERE / 'startup_feedback.json').write_text(json.dumps(samples))
        print('編碼器回覆', ', '.join(f'{bus} {sum(n in samples for n in names)}/8' for bus, names in BUS.items()),
              flush=True)
        require_supported_feedback(samples)
    finally:
        after = snapshot('after_feedback', idle=True, inventory=False)
    check_snapshot(after, 'after_feedback', idle=True)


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
    if CONTAINER is None or mode not in ('check','feedback','run'):
        raise ValueError('unknown backend or mode')
    if mode != 'check':
        claim_run(HERE)
        require_heartbeat()
    repair = mode != 'check' and os.getenv('OPENARM_ALLOW_LINK_RECOVERY') == '1'
    if preflight('initial', inventory=False, allow_repair=repair):
        recover_idle_links()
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
    if mode == 'feedback':
        verify_startup_feedback()
        return 0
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
    verify_startup_feedback()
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
            if inside(path, 'test -f ' + name).returncode == 0:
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
