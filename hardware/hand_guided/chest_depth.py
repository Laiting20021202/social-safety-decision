"""Restore the registered chest and fixed-left D415 streams inside openarm-dev."""
import fcntl
import os
from pathlib import Path
import select
import signal
import subprocess
import tempfile

import rclpy
import yaml

from camera_domains import RGBDSamples, wait_for_samples

CAMERAS = {'camera1': '319522065801', 'fixed_left': '241222061342'}
LAUNCH = ['/usr/bin/python3', '/opt/ros/humble/bin/ros2', 'launch', 'realsense2_camera', 'rs_launch_top.py']
NODE = '/root/openarm/ros2_ws/install/realsense2_camera/lib/realsense2_camera/realsense2_camera_node'


def camera_owner(name, serial, proc=Path('/proc')):
    """Return the one camera-only launch and child, or None for an idle camera."""
    parents, children = [], []
    namespace = (proc/'self/ns/mnt').stat().st_ino
    for cmdline in proc.glob('[0-9]*/cmdline'):
        process = cmdline.parent
        args = []
        try:
            args = [os.fsdecode(a) for a in cmdline.read_bytes().split(b'\0') if a]
            if not args or (args[:5] != LAUNCH and args[0] != NODE):
                continue
            if (process/'ns/mnt').stat().st_ino != namespace:
                continue
            if args[:5] == LAUNCH:
                options = dict(arg.split(':=', 1) for arg in args[5:] if ':=' in arg)
                if options.get('camera_name', 'camera1') == name:
                    parents.append(int(process.name))
                continue
            node_name = next((a[8:] for a in args if a.startswith('__node:=')), '')
            node_ns = next((a[6:] for a in args if a.startswith('__ns:=')), '').strip('/')
            key = '/'+'/'.join(part for part in (node_ns,node_name) if part)
            parameters = {}
            for flag, file in zip(args, args[1:]):
                if flag == '--params-file':
                    doc = yaml.safe_load(Path(file).read_bytes())
                    parameters.update(doc.get(key, {}).get('ros__parameters', {}))
            device = str(parameters.get('serial_no', '')).strip("'")
            if (node_ns, node_name) != ('camera', name):
                if device == serial:
                    raise RuntimeError(f'{serial} 已由 {key} 使用。')
                continue
            if device != serial:
                raise RuntimeError(f'{key} 的序號為 {device}，預期 {serial}。')
            parent = int(next(row.split()[1] for row in (process/'status').read_text().splitlines()
                              if row.startswith('PPid:')))
            children.append((parent, int(process.name)))
        except (FileNotFoundError, ProcessLookupError):
            if process.exists() and cmdline.exists() and args and args[0] == NODE:
                raise RuntimeError(f'無法核對 PID {process.name} 的相機參數。') from None
    if not parents and not children:
        return None
    if len(parents) != 1 or len(children) != 1 or children[0][0] != parents[0]:
        raise RuntimeError(f'{name} 的相機程序正在更動，或啟動程序不唯一。')
    parent, child = children[0]
    launch = proc/str(parent)
    for path in (launch, proc/str(child)):
        if b'ROS_DOMAIN_ID=4' not in (path/'environ').read_bytes().split(b'\0'):
            raise RuntimeError(f'{name} 的 ROS domain 不符。')
    if (launch/'task'/str(parent)/'children').read_text().split() != [str(child)]:
        raise RuntimeError(f'{name} 的 launch 還有其他子程序。')
    return parent, child


def close_camera(name, serial, owner):
    parent, child = owner
    with os.fdopen(os.pidfd_open(parent), 'rb', buffering=0) as launch, os.fdopen(
            os.pidfd_open(child), 'rb', buffering=0) as node:
        if camera_owner(name, serial) != owner:
            raise RuntimeError(f'{name} 在交接前已換程序。')
        signal.pidfd_send_signal(launch.fileno(), signal.SIGINT)
        for fd, timeout in ((launch, 20000), (node, 1000)):
            poll = select.poll()
            poll.register(fd, select.POLLIN)
            if not poll.poll(timeout):
                raise RuntimeError(f'{name} 的相機程序尚未釋放 USB。')


def start_camera(name, serial):
    args = [*LAUNCH, 'camera_name:='+name, f"serial_no:='{serial}'", 'initial_reset:=false',
            'enable_color:=true', 'rgb_camera.color_profile:=640x360x15',
            'enable_depth:=true', 'depth_module.depth_profile:=640x480x15',
            'align_depth.enable:=true', 'pointcloud.enable:=false']
    if name == 'fixed_left':
        args.append('enable_sync:=true')
    log = Path(tempfile.mkdtemp(prefix='retail-rgbd-'+name+'-'))/'camera.log'
    with log.open('ab') as out:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                start_new_session=True, close_fds=True)
    print(f'{name} 啟動 RGB-D，PID {proc.pid}，紀錄 {log}', flush=True)


def configure(node):
    feeds = {name: RGBDSamples(node, name, name) for name in CAMERAS}
    wait_for_samples(node, feeds.values(), 3.)
    attached = None
    started = []
    failures = {}
    for name, serial in CAMERAS.items():
        try:
            owner = camera_owner(name, serial)
            if feeds[name].ready():
                if not owner:
                    raise RuntimeError(f'已有 {name} 影像，無法確認其來源。')
                continue
            if attached is None:
                attached = subprocess.check_output(['rs-enumerate-devices','-s'], text=True, timeout=12).split()
            if serial not in attached:
                raise RuntimeError(f'NUC 的 RealSense 清單沒有序號 {serial}。')
            if owner:
                # A cold RGB-D launch may still be negotiating its USB streams.
                if wait_for_samples(node, [feeds[name]], 4.):
                    continue
                print(f'{name} 缺少即時 RGB-D，正在正常關閉此相機的 launch。', flush=True)
                close_camera(name, serial, owner)
            if camera_owner(name, serial) is not None:
                raise RuntimeError(f'{name} 已有啟動程序。')
            if not owner and node.count_publishers(f'/camera/{name}/color/image_raw/compressed'):
                raise RuntimeError(f'{name} 話題已由另一個來源提供。')
            start_camera(name, serial)
            started.append(name)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            failures[name] = str(exc)
    wait_for_samples(node, [feed for name, feed in feeds.items() if name not in failures],
                     30. if started else 3.)
    for name, serial in CAMERAS.items():
        if name not in failures and feeds[name].ready() and camera_owner(name, serial):
            print(f'{name} D415 {serial} 的 RGB、對齊深度與內參已連續更新。', flush=True)
        else:
            failures.setdefault(name, '未收到連續且新鮮的 RGB、對齊深度與內參。')
            print(f'{name} D415 {serial} 尚未就緒。{failures[name]}', flush=True)
    if 'camera1' in failures:
        raise RuntimeError('胸口 RGB-D 尚待恢復，Temporal MASt3R 正等待新影格。')


if __name__ == '__main__':
    with open('/tmp/openarm-retail-rgbd-start.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rclpy.init(domain_id=4)
        node = rclpy.create_node('retail_rgbd_sources')
        try:
            configure(node)
        finally:
            node.destroy_node()
            rclpy.try_shutdown()
