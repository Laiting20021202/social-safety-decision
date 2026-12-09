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
CONTAINER = 'openarm-dev'
PHYSICAL_DOMAIN = int((HERE / 'ros-domain-id').read_text())
OLD = 'laiting-openarm-gateway'
LOCK = Path(f'/tmp/laiting-openarm-trial.{os.getuid()}.lock')
ENV = (f'source /root/openarm/environment.sh {PHYSICAL_DOMAIN} >/dev/null; '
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


def recover_idle_links(container_id):
    # All retail launchers serialize on the NUC lock. Check other bus users again
    # immediately before bringing down only the affected project interfaces.
    before = snapshot('before_link_recovery', idle=True, inventory=False)
    buses = check_snapshot(before, 'before_link_recovery', idle=True, allow_repair=True)
    current = owners()
    if current:
        raise RuntimeError('CAN recovery requires idle arms; controller owners: ' + str(current))
    if buses:
        require_heartbeat()
        print('復原閒置 CAN 介面', ', '.join(buses), flush=True)
        helper = ['docker', 'exec', container_id, '/bin/sh']
        try:
            for bus in buses:
                # Reapply both rates while the link is down, including when stale settings look correct.
                subprocess.run([*helper, '-ec', 'ip link set dev "$1" down; '
                                'ip link set dev "$1" type can bitrate 1000000 dbitrate 5000000 fd on; '
                                'ip link set dev "$1" up', 'openarm-can', bus], check=True)
        finally:
            after = snapshot('after_link_recovery', idle=True, inventory=False)
        check_snapshot(after, 'after_link_recovery', idle=True)


def verify_startup_feedback(container_id, path):
    before = snapshot('before_feedback', idle=True, inventory=False)
    check_snapshot(before, 'before_feedback', idle=True)
    if owners():
        raise RuntimeError('encoder check requires exclusive CAN ownership')
    require_heartbeat()
    try:
        command = 'exec python3 startup_feedback.py'
        if os.getenv('OPENARM_ROUTE') == 'active' and os.getenv('OPENARM_VERIFY_LED') == '1':
            command += ' --active'
        result = inside(container_id, path, command, capture_output=True, text=True)
        if result.stdout:
            samples = json.loads(result.stdout)
            (HERE / 'startup_feedback.json').write_text(json.dumps(samples))
            print('編碼器回覆', ', '.join(f'{bus} {sum(n in samples for n in names)}/8' for bus, names in BUS.items()),
                  flush=True)
    finally:
        after = snapshot('after_feedback', idle=True, inventory=False)
    for bus in BUS:
        first = before['after'][bus]['link'] or {}
        last = after['after'][bus]['link'] or {}
        first_stats, last_stats = first.get('stats64'), last.get('stats64')
        if first_stats and last_stats:
            tx = last_stats['tx']['packets'] - first_stats['tx']['packets']
            rx = last_stats['rx']['packets'] - first_stats['rx']['packets']
            state = last.get('linkinfo', {}).get('info_data', {}).get('state', 'unknown')
            print(f'{bus} 查詢期間 TX {tx:+d} RX {rx:+d}，{state}', flush=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or 'openarm-dev encoder check failed')
    if not result.stdout:
        raise RuntimeError('openarm-dev encoder check returned no data')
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


def stage_candump(container_id, path):
    binary = shutil.which('candump')
    if not binary:
        raise RuntimeError('NUC can-utils candump is missing')
    subprocess.run(['docker','cp',binary,container_id + ':' + path + '/candump'],check=True)


def stage_files(container_id, *, driver):
    path = output('docker','exec',container_id,'mktemp','-d','/tmp/cod-native-XXXXXXXX')
    subprocess.run(['docker','cp',str(HERE) + '/.',container_id + ':' + path], check=True)
    if driver:
        stage_candump(container_id, path)
    return path


def inside(container_id, path, command, **kwargs):
    return subprocess.run(['docker','exec', *kwargs.pop('options', []), container_id,'bash','-ec',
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
    def receive():
        chunk = os.read(0, 4096)
        if b'STOP' in chunk or (HERE/'stop-requested').exists():
            raise RuntimeError('stop-all 已取消本輪啟動。')
        return chunk
    while select.select([0], [], [], 0)[0]:
        if not receive():
            raise RuntimeError('operator connection closed before native startup')
    if not select.select([0], [], [], 1.8)[0] or not receive():
        raise RuntimeError('operator heartbeat missing before native startup')


def select_container():
    try:
        installation = info(CONTAINER)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError('NUC 無法讀取 openarm-dev，請確認實驗室的常駐容器與 Docker 服務。') from exc
    if not installation['State']['Running'] or installation['HostConfig']['NetworkMode'] != 'host':
        raise RuntimeError('NUC 的 openarm-dev 需要在運行中，且 Docker 網路模式為 host。')
    record = {key: installation[key] for key in ('Name', 'Id', 'Image')}
    # Retain the legacy startup/shutdown record; driver identity records its actual domain.
    record['ros_domain_id'] = PHYSICAL_DOMAIN
    record['camera_domain'] = PHYSICAL_DOMAIN
    (HERE / 'native_container.json').write_text(json.dumps(record))
    print('Selected', CONTAINER, record['Id'][:12], 'image', record['Image'],
          f'camera domain={PHYSICAL_DOMAIN}; controller domain follows the running driver', flush=True)
    return record['Id']


def use_running_driver(container_id, *, hand, shelf, auto, check_only=False):
    path = stage_files(container_id, driver=True)
    if os.getenv('OPENARM_DIRECT_START') != '1':
        inside(container_id, path, 'python3 image/verify_runtime.py', check=True)
        preflight('existing_native')
    if owners() != [CONTAINER]:
        raise RuntimeError('CAN 控制權已變動，請重新檢查目前的驅動。')
    mode = 'check-existing' if check_only else 'run-existing'
    if not check_only:
        require_heartbeat()
    print('沿用 openarm-dev 手動啟動的雙臂控制器，核對即時回授與本輪起點。', flush=True)
    try:
        return inside(container_id, path, f'exec python3 -u cycle.py {mode} --payload "$OPENARM_PAYLOAD"',
                      options=['-i', '-e', 'OPENARM_SITE_READY=1',
                               '-e', 'OPENARM_GRASP_TEST=' + os.getenv('OPENARM_GRASP_TEST', '0'),
                               '-e', 'OPENARM_DIRECT_START=' + os.getenv('OPENARM_DIRECT_START', '0'),
                               '-e', 'OPENARM_PAYLOAD=' + os.getenv('OPENARM_PAYLOAD', 'empty'),
                               '-e', 'OPENARM_ROUTE=' + os.getenv('OPENARM_ROUTE', 'legacy'),
                               '-e', 'OPENARM_VERIFY_LED=' + os.getenv('OPENARM_VERIFY_LED', '0'),
                               '-e', 'OPENARM_REQUIRE_HAND=' + str(int(hand)),
                               '-e', 'OPENARM_SHELF_STOP=' + str(int(shelf)),
                               '-e', 'OPENARM_SHELF_AUTO=' + str(int(auto))]).returncode
    finally:
        for name in ('tracking.jsonl', 'rgb-holds.png'):
            if inside(container_id, path, 'test -f ' + name).returncode == 0:
                subprocess.run(['docker', 'cp', container_id + ':' + path + '/' + name, str(HERE / name)], check=False)
        preflight('after_existing_native')


def run(mode):
    if mode not in ('check','feedback','run'):
        raise ValueError('unknown mode')
    if mode != 'check':
        claim_run(HERE)
        require_heartbeat()
    repair = mode != 'check' and os.getenv('OPENARM_ALLOW_LINK_RECOVERY') == '1'
    initial = snapshot('initial', inventory=False)
    container_id = select_container()
    active = mode == 'run' and os.getenv('OPENARM_ROUTE') == 'active'
    hand = os.getenv('OPENARM_REQUIRE_HAND') == '1'
    fixed_hand = (mode == 'run' and os.getenv('OPENARM_ROUTE') == 'legacy' and hand
                  and os.getenv('OPENARM_VERIFY_LED') == '1' and not repair)
    if hand != (HERE / 'active-data/hand-session').exists() or (hand and not (active or fixed_hand)):
        raise RuntimeError('Hand-stop launch/session mismatch')
    shelf = os.getenv('OPENARM_SHELF_STOP') == '1'
    auto = os.getenv('OPENARM_SHELF_AUTO') == '1'
    direct = os.getenv('OPENARM_DIRECT_START') == '1'
    grasp = os.getenv('OPENARM_GRASP_TEST') == '1'
    if grasp and not direct:
        raise RuntimeError('Grasp test requires the running native driver')
    if direct and not (active and hand and auto and shelf and not repair
                       and os.getenv('OPENARM_PAYLOAD') == 'package'):
        raise RuntimeError('直接啟動只適用於沿用現有控制器的 shelf-auto。')
    if auto and not shelf:
        raise RuntimeError('Automatic release requires shelf mode')
    if shelf:
        from active.shelf_stop import verify
        if not active or not hand or repair or os.getenv('OPENARM_PAYLOAD') != 'package':
            raise RuntimeError('Shelf stop requires an attended active hand watch')
        verify(json.loads((HERE / 'active-data/request.json').read_text()),
               json.loads((HERE / 'active-data/plan.json').read_text()), auto=auto, grasp=grasp)
    if active and os.environ.get("OPENARM_PAYLOAD") == "empty":
        from active.observer_trial import verify_mode
        if not hand:
            raise RuntimeError("Empty observer requires dual hand watch")
        verify_mode(json.loads((HERE / "active-data/request.json").read_text()), True)
    if active:
        if os.environ.get('OPENARM_VERIFY_LED') != '1' and not direct:
            raise RuntimeError('active requires attended LED verification')
        if not direct:
            inside(container_id, '/', "ros2 pkg prefix moveit_ros_move_group; ros2 pkg prefix moveit_planners_ompl; "
                   "python3 -c 'import cv2, scipy, moveit_msgs; cv2.SIFT_create()'", check=True)
    if check_snapshot(initial, 'initial', allow_repair=repair):
        recover_idle_links(container_id)
    current = owners()
    if direct and current != [CONTAINER]:
        raise RuntimeError('直接啟動時原生控制器已退出，未啟動其他驅動。')
    if (active or fixed_hand) and current and current != [CONTAINER]:
        raise RuntimeError('another controller acquired CAN since t0')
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
    if mode == 'run' and current == [CONTAINER]:
        return use_running_driver(container_id, hand=hand, shelf=shelf, auto=auto)
    if active and json.loads((HERE / 'active-data/request.json').read_text()).get('existing_driver'):
        raise RuntimeError('取像時的手動控制器已退出。請啟動原生驅動後重開本輪。')
    if current and not (mode == 'run' and current == [OLD]):
        raise RuntimeError(f'CAN 已有控制器使用 {current}。可用 check 查看目前的實機狀態。')
    path = stage_files(container_id, driver=mode == 'run')
    if mode == 'feedback':
        verify_startup_feedback(container_id, path)
        return 0
    print('Native driver log', CONTAINER + ':' + path+'/launch.log', flush=True)
    inside(container_id, path, """python3 image/verify_runtime.py --check-fifo
        reader=$(command -v candump || echo ./candump)
        banner=$("$reader" -h 2>&1 || true)
        [[ "$banner" == *'CAN interface'* && "$banner" == *candump* ]]
        bash build-native.sh""", check=True)
    if current == [OLD]:
        stop_old()
    if owners():
        raise RuntimeError('another physical controller owns CAN: ' + str(owners()))
    preflight('before_native', idle=True)
    inside(container_id, path, """source overlay/install/local_setup.bash
        test "$(ros2 pkg prefix openarm_hardware)" = "$PWD/overlay/install"
        python3 -c 'import time,rclpy; rclpy.init(); n=rclpy.create_node("cod_check_domain"); time.sleep(1.2); assert ("controller_manager","/") not in n.get_node_names_and_namespaces(), "another ROS controller manager already exists on this physical domain"'""", check=True)
    verify_startup_feedback(container_id, path)
    require_heartbeat()
    if hand:
        check = 'check-any' if fixed_hand else 'check'
        inside(container_id, path, 'OPENARM_HAND_STOP=$(cat active-data/hand-session) python3 active/hand_stop.py ' + check, check=True)
    # Separate the process lifetime from SSH. Only shut down a process we started,
    # after the cycle records and verifies release at the measured support.
    inside(container_id, path, """source overlay/install/local_setup.bash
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
        rc = inside(container_id, path, 'export OPENARM_SITE_READY=1; exec python3 -u cycle.py run --payload "$OPENARM_PAYLOAD"',
                 options=['-i','-e','OPENARM_REQUIRE_HAND=' + str(int(hand)), '-e','OPENARM_PAYLOAD=' + os.environ['OPENARM_PAYLOAD'],
                          '-e','OPENARM_SHELF_AUTO=' + str(int(auto)),
                          '-e','OPENARM_SHELF_STOP=' + str(int(shelf)),
                          '-e','OPENARM_ROUTE=' + os.getenv('OPENARM_ROUTE','legacy'),
                          '-e','OPENARM_VERIFY_LED=' + os.environ.get('OPENARM_VERIFY_LED','0')]).returncode
    finally:
        inside(container_id, path, 'tail -12 launch.log')
        for name in ('launch.log','tracking.jsonl','rgb-holds.png'):
            if inside(container_id, path, 'test -f ' + name).returncode == 0:
                subprocess.run(['docker','cp',container_id + ':' + path + '/' + name, str(HERE/name)],check=False)
        if inside(container_id, path,'test -f released-at-rest').returncode == 0:
            inside(container_id, path,'p=$(cat launch.pid); test -r "/proc/$p/cmdline"; grep -zFqx "$PWD/native.launch.py" "/proc/$p/cmdline"; kill -INT "$p"',check=True)
            deadline = time.monotonic()+12
            while owners() == [CONTAINER] and time.monotonic() < deadline:
                time.sleep(.15)
            if owners():
                raise RuntimeError('original run still owns the bus after confirmed release')
            preflight('after_native', idle=True)
        else:
            print('Inspect the native launch log and live drive support before changing ownership.', flush=True)
    return rc


def operation_holder(path):
    """Identify the current kernel lock by inode, including holders running older launchers."""
    try:
        st = path.stat()
        device = (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)
        for line in Path('/proc/locks').read_text().splitlines():
            fields = line.split()
            if len(fields) < 8 or fields[1:4] != ['FLOCK', 'ADVISORY', 'WRITE']:
                continue
            major, minor, inode = fields[5].split(':')
            if (int(major, 16), int(minor, 16), int(inode)) == device:
                pid = int(fields[4])
                args = (Path('/proc') / str(pid) / 'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
                if len(args) >= 2 and args[-2].endswith(b'/host.py') and args[-1] in (b'check', b'feedback', b'run'):
                    return pid, args[-1].decode()
                return pid, '另一個程序'
    except (OSError, ValueError):
        pass
    return None


if __name__ == '__main__':
    try:
        with LOCK.open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            sys.exit(run(sys.argv[1]))
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        sys.exit(str(e))
