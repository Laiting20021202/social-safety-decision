"""Identify the lab's stock bimanual launch and pin its running manager for one client."""
from contextlib import contextmanager
import os
from pathlib import Path
import select

MANAGER = '/opt/ros/humble/lib/controller_manager/ros2_control_node'
LAUNCH = [b'/opt/ros/humble/bin/ros2', b'launch', b'openarm_bringup', b'openarm.bimanual.launch.py']
LIBRARY = Path('/root/openarm/ros2_ws/install/openarm_hardware/lib/libopenarm_hardware.so')


def verify_process(process, domain):
    parent_pid = next(line.split()[1] for line in (process / 'status').read_text().splitlines()
                      if line.startswith('PPid:'))
    args = (process.parent / parent_pid / 'cmdline').read_bytes().rstrip(b'\x00').split(b'\x00')
    if args[:len(LAUNCH)] != LAUNCH and args[1:1 + len(LAUNCH)] != LAUNCH:
        raise RuntimeError('目前的控制器並非由實驗室原生雙臂 launch 啟動。')
    if f'ROS_DOMAIN_ID={domain}'.encode() not in (process / 'environ').read_bytes().split(b'\x00'):
        raise RuntimeError('原生控制器的 ROS domain 與工作站設定不同。')
    mapped = {line.split(maxsplit=5)[-1] for line in (process / 'maps').read_text().splitlines()}
    if str(LIBRARY.resolve(strict=True)) not in mapped:
        raise RuntimeError('原生控制器未載入現場安裝的 OpenArm 實機外掛。')


@contextmanager
def running_driver(domain):
    managers = []
    for process in Path('/proc').glob('[0-9]*'):
        try:
            executable = os.readlink(process / 'exe')
        except FileNotFoundError:
            continue
        if executable == MANAGER:
            managers.append(process)
    if len(managers) != 1:
        raise RuntimeError(f'openarm-dev 內需要一個原生控制器，實際找到 {len(managers)} 個。')
    process = managers[0]
    fd = os.pidfd_open(int(process.name))
    try:
        poll = select.poll()
        poll.register(fd, select.POLLIN)

        def check_alive():
            if poll.poll(0):
                raise RuntimeError('本回合使用的原生控制器已退出。')

        verify_process(process, domain)
        check_alive()
        print(f'沿用原生雙臂控制器 PID {process.name}，ROS_DOMAIN_ID={domain}', flush=True)
        yield check_alive
    finally:
        os.close(fd)
