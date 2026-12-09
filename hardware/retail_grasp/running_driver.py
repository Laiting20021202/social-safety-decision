"""Identify the lab's stock bimanual launch and pin its running manager for one client."""
from contextlib import contextmanager
import os
from pathlib import Path
import select
from supported_stop import manual_plugin_identity
from ros_domains import MANAGER, manager_processes, process_domain

LAUNCH = [b'/opt/ros/humble/bin/ros2', b'launch', b'openarm_bringup', b'openarm.bimanual.launch.py']


def verify_process(process, domain=None):
    parent_pid = next(line.split()[1] for line in (process / 'status').read_text().splitlines()
                      if line.startswith('PPid:'))
    args = (process.parent / parent_pid / 'cmdline').read_bytes().rstrip(b'\x00').split(b'\x00')
    if args[:len(LAUNCH)] != LAUNCH and args[1:1 + len(LAUNCH)] != LAUNCH:
        raise RuntimeError('目前的控制器並非由實驗室原生雙臂 launch 啟動。')
    for key, value in ((b'arm_type:=', b'v10'), (b'use_fake_hardware:=', b'false')):
        if {arg for arg in args if arg.startswith(key)} != {key + value}:
            raise RuntimeError('手動控制器的 V10 實機模式不符。')
    if domain is not None and process_domain(process) != int(domain):
        raise RuntimeError('取像後原生控制器的 ROS domain 已變更。')
    return manual_plugin_identity(process)


@contextmanager
def running_driver(domain=None):
    managers = manager_processes()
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

        plugin = verify_process(process, domain)
        check_alive()
        domain = process_domain(process)
        check_alive.identity = dict(pid=int(process.name), start_ticks=int((process / 'stat').read_text().rsplit(')', 1)[1].split()[19]), domain=int(domain), plugin=plugin)
        print(f'沿用原生雙臂控制器 PID {process.name}，ROS_DOMAIN_ID={domain}', flush=True)
        yield check_alive
    finally:
        os.close(fd)
