"""Cancel retail trials and release the positively identified live V10 drivers."""
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from uuid import uuid4


HERE = Path(__file__).resolve().parent


def cancel_pending_client(pid, mode, proc=Path('/proc')):
    if mode not in ('run', 'feedback'):
        raise RuntimeError('另一個程序持有實機操作鎖。')
    process = proc/str(pid)
    args = (process/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
    script = Path(os.fsdecode(args[-2]))
    directory = script.parent
    if (not re.fullmatch(r'/tmp/cod-trial-[A-Za-z0-9]{8}/host\.py', str(script))
            or args[-1] != mode.encode() or directory.is_symlink()
            or directory.stat().st_uid != os.getuid() or process.stat().st_uid != os.getuid()
            or (process/'cwd').resolve() != directory):
        raise RuntimeError('目前的任務身分不符，請維持支撐。')
    (directory/'stop-requested').touch(exist_ok=True)


def wait_for_jobs(lock, host):
    deadline = time.monotonic() + 45.
    notified = set()
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            holder = host.operation_holder(host.LOCK)
            if holder and holder[1] != 'check' and holder not in notified:
                try:
                    cancel_pending_client(*holder)
                except FileNotFoundError:
                    continue  # It exited between inspecting the lock and reading procfs.
                notified.add(holder)
                print('已要求目前的取放任務停止，正在等待控制指令結束。', flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError('取放程序尚未交回控制權。驅動保持原狀，可在任務退出後重試。')
            time.sleep(.15)


def container_command(cid, mode, items):
    code = (HERE/'supported_stop.py').read_bytes()
    result = subprocess.run(['docker', 'exec', '-i', cid, 'python3', '-', mode, json.dumps(items)],
                            input=code, stdout=subprocess.PIPE, check=True, timeout=22)
    return json.loads(result.stdout)


def inventory(host):
    owners = host.owners()
    if any(owner != host.CONTAINER for owner in owners):
        raise RuntimeError(f'有其他實機控制端持有 CAN：{owners}。')
    if host.CONTAINER not in host.output('docker', 'ps', '--format', '{{.Names}}').splitlines():
        if owners:
            raise RuntimeError('容器在列舉期間退出。')
        return None, []
    box = host.info(host.CONTAINER)
    if box['Name'] != '/openarm-dev' or not box['State']['Running'] or box['HostConfig']['NetworkMode'] != 'host':
        raise RuntimeError('無法確認 openarm-dev 身分與網路。')
    rows = host.output('docker', 'top', box['Id'], '-eo', 'pid,comm,args').splitlines()[1:]
    managers, launches = [], set()
    launch = re.compile(r'(?:(?:/usr/bin/)?python3\s+)?/opt/ros/humble/bin/ros2 launch '
                        r'(?:openarm_bringup openarm\.bimanual\.launch\.py|/tmp/cod-native-[a-zA-Z0-9]{8}/native\.launch\.py)(?: |$)')
    for row in rows:
        pid, comm, args = row.split(None, 2)
        manager = comm.startswith('ros2_control_no')
        if manager or launch.match(args):
            lines = (Path('/proc')/pid/'status').read_text().splitlines()
            nested = int(next(line.split()[-1] for line in lines if line.startswith('NSpid:')))
            if manager:
                managers.append(nested)
            else:
                launches.add(nested)
    if len(managers) != len(owners):
        raise RuntimeError('列舉期間控制器數量改變。')
    drivers = container_command(box['Id'], '--inspect-set', sorted(managers)) if managers else []
    if launches != {record[2] for record in drivers}:
        raise RuntimeError('雙臂 launch 正在啟動或退出。請等它穩定後重新執行 stop-all。')
    return box['Id'], drivers


def stop_on_nuc():
    import host
    from wire import BUS, Wire

    with host.LOCK.open('a') as lock:
        wait_for_jobs(lock, host)
        host.snapshot('stop_all_before', inventory=False)
        cid, drivers = inventory(host)
        if not drivers:
            print('目前沒有取放任務或原生控制器需結束。馬達燈號請在現場核對。', flush=True)
            return
        print('已停止後續取放指令。目前的雙臂 launch PID：' +
              ', '.join(str(record[2]) for record in drivers), flush=True)
        print('請目視動作已停止，在目前高度獨立承接雙臂與手中物品全重，人員可及急停。'
              '確認後輸入 SUPPORTED 卸力。', flush=True)
        if sys.stdin.readline().strip() != 'SUPPORTED':
            raise RuntimeError('未收到支撐確認。原生驅動繼續保持。')
        if inventory(host) != (cid, drivers):
            raise RuntimeError('確認支撐期間控制器已變更。請重新執行 stop-all。')
        listener = Wire()
        try:
            deadline = time.monotonic() + 1.
            while not listener.samples and time.monotonic() < deadline:
                time.sleep(.01)
            result = container_command(cid, '--signal-set', drivers)
            for bus, names in BUS.items():
                listener.disabled_after(names, result['signal_time'])
                print(f'{bus} 8/8 顆馬達已回報未使能。', flush=True)
        finally:
            listener.close()
            host.snapshot('stop_all_after', inventory=False)
        if host.owners():
            raise RuntimeError('仍有實機控制器，請維持支撐。')
        print('取放任務與驅動已結束。請目視兩臂都轉紅後再托回垂姿。', flush=True)


def workstation(ssh):
    state = Path(os.getenv('XDG_STATE_HOME') or Path.home()/'.local/state')/'openarm-cod-grasp-control'
    state.mkdir(parents=True, exist_ok=True)
    with (state/'.stop-all.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('另一個 stop-all 正在處理，請查看該終端。') from None
        with tempfile.NamedTemporaryFile(mode='w', dir=state, delete=False) as stamp:
            stamp.write(uuid4().hex+'\n')
        os.replace(stamp.name, state/'.stop-generation')
        print('已取消工作站先前的實機取放與等待啟動的任務。正在核對 NUC。', flush=True)
        # The stop program runs on the NUC even if the workstation missed the run receipt.
        with tempfile.TemporaryFile() as packet:
            with tarfile.open(fileobj=packet, mode='w:gz') as archive:
                for name in ('stop_all.py', 'supported_stop.py', 'host.py', 'wire.py', 'route.py', 'shelf-route.json', 'ros-domain-id'):
                    archive.add(HERE/name, arcname=name)
                collector = HERE.parents[1]/'.agents/skills/openarm-can-diagnostics/scripts/can_preflight.py'
                archive.add(collector, arcname=collector.name)
            packet.seek(0)
            stage = 'set -eu; umask 077; d=$(mktemp -d /tmp/cod-stop-XXXXXXXX); tar xz --no-same-owner -C "$d"; echo "$d"'
            directory = subprocess.check_output([*ssh, stage], stdin=packet, text=True).strip()
        if not re.fullmatch(r'/tmp/cod-stop-[A-Za-z0-9]{8}', directory):
            raise RuntimeError('NUC 卸力紀錄路徑無效。')
        print('NUC 卸力紀錄 '+directory, flush=True)
        subprocess.run([*ssh, f'cd -- {directory} && exec python3 -u stop_all.py --nuc'], check=True)


if __name__ == '__main__':
    try:
        if sys.argv[1:] == ['--nuc']:
            stop_on_nuc()
        elif sys.argv[1:2] == ['--station'] and len(sys.argv) > 2:
            workstation(sys.argv[2:])
        else:
            sys.exit(2)
    except (OSError, RuntimeError, ValueError, EOFError, StopIteration, subprocess.SubprocessError) as exc:
        sys.exit(f'卸力交接未確認完成。{exc}')
