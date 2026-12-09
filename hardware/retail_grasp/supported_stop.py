"""Identify native drivers and release them after a supported handover."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import sys
import time
from contextlib import ExitStack


STOCK_LIBRARY = Path('/root/openarm/ros2_ws/install/openarm_hardware/lib/libopenarm_hardware.so')
STOCK_BUILD_LIBRARY = Path('/root/openarm/ros2_ws/build/openarm_hardware/libopenarm_hardware.so')
# candidate_core_sha256 in the NUC deployment manifest for fe99c8d3458d.
# This pin identifies the loaded plugin for supervised shutdown only.
DIAGNOSTIC_LIBRARY = Path('/root/openarm/diagnostic_versions/fe99c8d3458d/install/lib/libopenarm_hardware.so')
DIAGNOSTIC_SHA256 = 'd6f7794f773ac674c5c98218cc2471b57a231f3daf3085537f4c02d10e5a46e4'


def manual_plugin_identity(manager_dir):
    mapped = set()
    executable = False
    for line in (manager_dir/'maps').read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and Path(fields[5].removesuffix(' (deleted)')).name == STOCK_LIBRARY.name:
            device, inode, path = fields[3:]
            mapped.add((path, device, int(inode)))
            executable = executable or 'x' in fields[1]
    if len(mapped) != 1 or not executable:
        raise RuntimeError(f'控制器 {manager_dir.name} 需要一個可辨識且已載入執行的 OpenArm 硬體外掛，找到 {len(mapped)} 個檔案。')
    path, device, inode = mapped.pop()
    library = Path(path)
    stock = library in (STOCK_LIBRARY, STOCK_BUILD_LIBRARY) and library == STOCK_LIBRARY.resolve()
    if not stock and library != DIAGNOSTIC_LIBRARY:
        raise RuntimeError(f'控制器 {manager_dir.name} 載入的實機外掛路徑未通過核對：{path}')
    with library.open('rb') as binary:
        st = os.fstat(binary.fileno())
        major, minor = (int(part, 16) for part in device.split(':'))
        if (st.st_dev, st.st_ino) != (os.makedev(major, minor), inode):
            raise RuntimeError(f'實機外掛已被替換，與控制器載入的檔案不符：{path}')
        if library == DIAGNOSTIC_LIBRARY:
            if hashlib.sha256(binary.read()).hexdigest() != DIAGNOSTIC_SHA256:
                raise RuntimeError(f'診斷版實機外掛的 SHA-256 與部署紀錄不符：{path}')
            return 'lab:' + DIAGNOSTIC_SHA256
    return 'lab'


def launch_identity(proc, manager, domain, *, allow_lab=False):
    manager_dir = proc / str(manager)
    args = (manager_dir / 'cmdline').read_bytes().split(b'\0')
    if args[0] != b'/opt/ros/humble/lib/controller_manager/ros2_control_node':
        raise RuntimeError('目前的程序不是原生控制器管理員。')
    pid = int(next(line.split()[1] for line in (manager_dir / 'status').read_text().splitlines()
                   if line.startswith('PPid:')))
    parent = proc / str(pid)
    args = (parent / 'cmdline').read_bytes().split(b'\0')
    # This file also runs alone via stdin during a supported stop.
    def process_domain(directory):
        env = dict(item.split(b'=', 1) for item in (directory / 'environ').read_bytes().split(b'\0') if b'=' in item)
        return int(env.get(b'ROS_DOMAIN_ID', b'0'))

    domain = process_domain(manager_dir) if domain is None else int(domain)
    if process_domain(parent) != domain:
        raise RuntimeError('原生 launch 的 ROS domain 不符。')
    if allow_lab:
        if process_domain(manager_dir) != domain:
            raise RuntimeError(f'控制器 {manager} 的 ROS domain 不符。')
        if ({arg for arg in args if arg.startswith(b'arm_type:=')} != {b'arm_type:=v10'} or
                any(arg.startswith(b'right_can_interface:=') and arg != b'right_can_interface:=can0' or
                    arg.startswith(b'left_can_interface:=') and arg != b'left_can_interface:=can1' for arg in args)):
            raise RuntimeError('控制器的 V10 型號或 CAN 對應不符。')
        lab = [b'/opt/ros/humble/bin/ros2', b'launch', b'openarm_bringup', b'openarm.bimanual.launch.py']
        if args[:4] == lab or args[1:5] == lab:
            if {arg for arg in args if arg.startswith(b'use_fake_hardware:=')} != {b'use_fake_hardware:=false'}:
                raise RuntimeError('手動雙臂 launch 的實機模式不符。')
            return pid, manual_plugin_identity(manager_dir)
    paths = [Path(os.fsdecode(arg)) for arg in args if re.fullmatch(rb'/tmp/cod-native-[A-Za-z0-9]{8}/native\.launch\.py', arg)]
    if (len(paths) != 1 or b'use_fake_hardware:=false' not in args or
            not any(a.endswith(b'/bin/ros2') and b == b'launch' and c == os.fsencode(paths[0])
                    for a, b, c in zip(args, args[1:], args[2:]))):
        raise RuntimeError('這是另一組或手動啟動的驅動。手動 launch 請在原啟動終端結束。')
    directory = paths[0].parent
    if int((directory / 'launch.pid').read_text()) != pid:
        raise RuntimeError('原生 launch 與啟動紀錄的 PID 不符。')
    return pid, hashlib.sha256((directory / 'initial.json').read_bytes()).hexdigest()


def verified_launch(proc, manager, snapshot_hash, domain):
    pid, digest = launch_identity(proc, manager, domain)
    if digest != snapshot_hash:
        raise RuntimeError('正在出力的驅動屬於另一輪。使用 stop-all 可自動核對現行驅動。')
    return pid


def ticket(proc, manager):
    pid, identity = launch_identity(proc, manager, None, allow_lab=True)
    def started(process):
        return (proc/str(process)/'stat').read_text().rsplit(') ', 1)[1].split()[19]
    return [manager, started(manager), pid, started(pid), identity]


def signal_set(expected):
    proc = Path('/proc')
    with ExitStack() as stack:
        launches = {}
        for record in expected:
            if ticket(proc, record[0]) != record:
                raise RuntimeError('支撐確認後驅動已變更。請重新執行 stop-all。')
            parent = record[2]
            if parent not in launches:
                launches[parent] = os.pidfd_open(parent)
                stack.callback(os.close, launches[parent])
        if not expected or [ticket(proc, r[0]) for r in expected] != expected:
            raise RuntimeError('原生驅動身分已變更。')
        for fd in launches.values():
            since = time.time()
            signal.pidfd_send_signal(fd, signal.SIGINT)
        deadline = time.monotonic() + 16.
        for fd in launches.values():
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            if not poll.poll(max(0, int((deadline-time.monotonic())*1000))):
                raise RuntimeError('原生 launch 尚未退出，請維持支撐。')
        print(json.dumps({'launch_pids': list(launches), 'signal_time': since}))


def signal_launch(manager, snapshot_hash, domain):
    proc = Path('/proc')
    pid = verified_launch(proc, manager, snapshot_hash, domain)
    fd = os.pidfd_open(pid)
    try:
        if verified_launch(proc, manager, snapshot_hash, domain) != pid:
            raise RuntimeError('交接前 launch 已變更。')
        since = time.time()
        signal.pidfd_send_signal(fd, signal.SIGINT)
        print(json.dumps({'launch_pid': pid, 'signal_time': since}), flush=True)
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        if not poll.poll(14000):
            raise RuntimeError('原生 launch 仍在退出，請維持支撐。')
    finally:
        os.close(fd)


def release():
    # This file is staged into the original NUC trial. Use its CAN-host helpers.
    import host
    from host import CONTAINER, owners, info, output, snapshot
    from wire import BUS, Wire

    trial = Path.cwd()
    match = re.fullmatch(r'/tmp/cod-trial-[A-Za-z0-9]{8}', str(trial))
    if not match or trial.stat().st_uid != os.getuid():
        raise RuntimeError('NUC 本次紀錄目錄不符。')
    saved = json.loads((trial / 'native_container.json').read_text())
    actual = info(CONTAINER)
    if (saved['Id'] != actual['Id'] or saved['Image'] != actual['Image'] or
            saved['Name'] != '/openarm-dev' or saved['ros_domain_id'] != 4):
        raise RuntimeError('容器身分與本輪紀錄不符。')
    # Older staged launchers use the same kernel lock with an inline path.
    lock_path = getattr(host, 'LOCK', Path(f'/tmp/laiting-openarm-trial.{os.getuid()}.lock'))
    with lock_path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('取放或另一項操作仍在執行。先在取放終端按 Ctrl+C，等動作停止並完成支撐。') from None
        tag = f'supported_stop_{time.time_ns()}'
        snapshot(tag + '_before')
        current = owners()
        if not current:
            print('目前沒有原生控制器。請以現場關節燈確認停用狀態。')
            return
        if current != [CONTAINER]:
            raise RuntimeError(f'控制器持有人不唯一或不符 {current}，請維持支撐。')
        digest = hashlib.sha256((trial / 'initial.json').read_bytes()).hexdigest()
        rows = [row.split() for row in output('docker', 'top', actual['Id'], '-eo', 'pid,comm').splitlines()]
        managers = [int(pid) for pid, comm in rows if comm.startswith('ros2_control_no')]
        if len(managers) != 1:
            raise RuntimeError('控制器數量已變更。')
        status = Path('/proc', str(managers[0]), 'status').read_text().splitlines()
        nested_pid = next(line.split()[-1] for line in status if line.startswith('NSpid:'))
        receiver = Wire()
        try:
            # Establish the passive reader before the disable acknowledgements.
            until = time.monotonic() + 1.
            while not receiver.samples and time.monotonic() < until:
                time.sleep(.01)
            with Path(__file__).open('rb') as code:
                stopped = subprocess.run(['docker', 'exec', '-i', actual['Id'], 'python3', '-', '--signal', nested_pid,
                                digest, '4'], stdin=code, stdout=subprocess.PIPE, check=True, timeout=20)
            receipt = json.loads(stopped.stdout)
            print(f'本輪原生 launch（PID {receipt["launch_pid"]}）已接受 SIGINT 並退出。', flush=True)
            for bus, names in BUS.items():
                receiver.disabled_after(names, receipt['signal_time'])
                print(f'{bus} 8/8 顆馬達已回報未使能。', flush=True)
        finally:
            receiver.close()
            snapshot(tag + '_after')
        if owners():
            raise RuntimeError('仍觀察到控制器，請維持支撐。')
        print('本輪原生驅動已正常結束。請目視兩臂都轉紅後再交接。')


if __name__ == '__main__':
    try:
        if len(sys.argv) == 5 and sys.argv[1] == '--signal':
            signal_launch(int(sys.argv[2]), sys.argv[3], sys.argv[4])
        elif len(sys.argv) == 3 and sys.argv[1] == '--inspect-set':
            print(json.dumps([ticket(Path('/proc'), p) for p in json.loads(sys.argv[2])]))
        elif len(sys.argv) == 3 and sys.argv[1] == '--signal-set':
            signal_set(json.loads(sys.argv[2]))
        else:
            release()
    except (OSError, ValueError, KeyError, StopIteration, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(f'卸力交接未確認完成。{exc}')
