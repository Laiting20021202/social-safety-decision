import contextlib
import hashlib
import io
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import host
import stop_all
import supported_stop

HERE = Path(__file__).resolve().parent


def mapping(library, perms='r-xp'):
    st = library.stat()
    device = f'{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}'
    return f'aaa-bbb {perms} 000000 {device} {st.st_ino} {library.resolve()}\n'


class StopAllTest(unittest.TestCase):
    def test_stop_aliases_are_idempotent_and_cancel_a_pending_local_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, code in {
                'ssh': 'for arg do cmd=$arg; done\nexec sh -ec "$cmd"\n',
                # Run the actual staged host imports. These stand-ins present an empty ROS inventory.
                'ps': 'exit 0\n',
                'docker': 'exit 0\n',
            }.items():
                tool = root/name
                tool.write_text('#!/bin/sh\n'+code)
                tool.chmod(0o700)
            env = dict(os.environ, XDG_STATE_HOME=tmp, PATH=tmp+os.pathsep+os.environ['PATH'])
            command = [str(HERE/'openarm-cod-test')]
            with subprocess.Popen(command+['feedback'], env=env, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as pending:
                try:
                    text = b''
                    deadline = time.monotonic()+4
                    while b'READY' not in text:
                        if time.monotonic() >= deadline:
                            self.fail('pending trial never reached READY')
                        if select.select([pending.stdout], [], [], .1)[0]:
                            text += os.read(pending.stdout.fileno(), 4096)
                    for alias in ('stop-all', 'stop-supported'):
                        result = subprocess.run(command+[alias], env=env, input='', text=True,
                                                capture_output=True, timeout=15)
                        for line in result.stdout.splitlines():
                            if line.startswith('NUC 卸力紀錄 /tmp/cod-stop-'):
                                self.addCleanup(shutil.rmtree, line.split()[-1])
                        self.assertEqual(result.returncode, 0, result.stderr)
                        self.assertIn('沒有取放任務', result.stdout)
                    self.assertEqual(pending.wait(timeout=2), 1)
                    self.assertIn('stop-all 取消', pending.stdout.read().decode())
                finally:
                    if pending.poll() is None:
                        pending.terminate()

    def test_active_remote_trial_receives_stop_through_its_lock_and_writes_exit_status(self):
        # Cooperate with the real NUC wrapper and kernel lock using a disposable child.
        with contextlib.ExitStack() as cleanup:
            stage = Path('/tmp', 'cod-trial-'+uuid4().hex[:8])
            stage.mkdir(mode=0o700)
            cleanup.callback(shutil.rmtree, stage)
            lock = stage/'lock'
            shutil.copy(HERE/'run-recorded.sh', stage)
            (stage/'host.py').write_text(
                "import fcntl,sys\nfrom pathlib import Path\n"
                "with Path('lock').open('a') as file:\n"
                " fcntl.flock(file, fcntl.LOCK_EX)\n print('ready', flush=True)\n"
                " assert sys.stdin.readline() == 'STOP\\n'\n sys.exit(17)\n")
            with subprocess.Popen(['bash', str(stage/'run-recorded.sh'), 'run'], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
                try:
                    self.assertEqual(process.stdout.readline(), b'ready\n')
                    self.assertIsNotNone(host.operation_holder(lock))
                    with patch.object(host, 'LOCK', lock), lock.open('a') as gate:
                        stop_all.wait_for_jobs(gate, host)
                    self.assertEqual(process.wait(timeout=3), 17)
                    self.assertEqual((stage/'host-exit').read_text(), '17\n')
                finally:
                    if process.poll() is None:
                        (stage/'stop-requested').touch()
                        process.stdin.close()

    def test_support_confirmation_changed_driver_and_missing_acknowledgements(self):
        drivers = ('cid', [[10,'tick',5,'tick','lab']])
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(host, 'LOCK', Path(tmp)/'lock'))
            stack.enter_context(patch.object(host, 'snapshot'))
            stack.enter_context(patch.object(host, 'owners', return_value=[]))
            scan = stack.enter_context(patch.object(stop_all, 'inventory', return_value=drivers))
            signal = stack.enter_context(patch.object(stop_all, 'container_command', return_value={'signal_time':12.}))
            listener = stack.enter_context(patch('wire.Wire')).return_value
            for answer in ('', 'NO\n'):
                with patch('sys.stdin', io.StringIO(answer)), self.assertRaisesRegex(RuntimeError, '未收到支撐確認'):
                    stop_all.stop_on_nuc()
            scan.side_effect = [drivers, ('cid', [[11,'tick',6,'tick','lab']])]
            with patch('sys.stdin', io.StringIO('SUPPORTED\n')), self.assertRaisesRegex(RuntimeError, '已變更'):
                stop_all.stop_on_nuc()
            signal.assert_not_called()
            scan.side_effect = None
            listener.disabled_after.side_effect = [None, RuntimeError('missing acknowledgements')]
            with patch('sys.stdin', io.StringIO('SUPPORTED\n')), self.assertRaisesRegex(RuntimeError, 'acknowledgements'):
                stop_all.stop_on_nuc()
            listener.disabled_after.side_effect = None
            with patch('sys.stdin', io.StringIO('SUPPORTED\n')):
                stop_all.stop_on_nuc()
            self.assertEqual(listener.disabled_after.call_count, 4)
            self.assertEqual(listener.close.call_count, 2)

    def test_foreign_controller_is_left_alone(self):
        with patch.object(host, 'owners', return_value=['openarm-dev','foreign']), patch.object(stop_all, 'container_command') as signal:
            with self.assertRaisesRegex(RuntimeError, '其他實機控制端'):
                stop_all.inventory(host)
            signal.assert_not_called()

    def test_launch_without_manager_is_reported_as_pending(self):
        live = {'Id':'lab', 'Name':'/openarm-dev', 'State':{'Running':True}, 'HostConfig':{'NetworkMode':'host'}}
        launch = f'{os.getpid()} ros2 /usr/bin/python3 /opt/ros/humble/bin/ros2 launch openarm_bringup openarm.bimanual.launch.py'
        rows = 'PID COMMAND COMMAND\n'+launch
        with patch.object(host, 'owners', return_value=[]), patch.object(host, 'info', return_value=live), \
                patch.object(host, 'output', side_effect=['openarm-dev',rows]), patch.object(stop_all, 'container_command') as signal:
            with self.assertRaisesRegex(RuntimeError, '啟動或退出'):
                stop_all.inventory(host)
            signal.assert_not_called()

    def test_manual_driver_must_match_loaded_plugin_domain_and_can_sides(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            proc = Path(tmp)
            manager, parent = proc/'10',proc/'7'
            manager.mkdir()
            parent.mkdir()
            (manager/'cmdline').write_bytes(b'/opt/ros/humble/lib/controller_manager/ros2_control_node\0')
            (manager/'status').write_text('PPid: 7\n')
            for folder in (manager,parent):
                (folder/'environ').write_bytes(b'ROS_DOMAIN_ID=4\0')
            binary = proc/'libopenarm_hardware.so'
            binary.write_bytes(b'stock build')
            stock_link = proc/'install'/binary.name
            stock_link.parent.mkdir()
            stock_link.symlink_to(binary)
            stack.enter_context(patch.object(supported_stop, 'STOCK_LIBRARY', stock_link))
            stack.enter_context(patch.object(supported_stop, 'STOCK_BUILD_LIBRARY', binary))
            (manager/'maps').write_text(mapping(binary, 'r--p') + mapping(binary))
            args = [b'/usr/bin/python3', b'/opt/ros/humble/bin/ros2',b'launch',b'openarm_bringup',
                    b'openarm.bimanual.launch.py', b'arm_type:=v10',b'use_fake_hardware:=false']
            (parent/'cmdline').write_bytes(b'\0'.join(args))
            self.assertEqual(supported_stop.launch_identity(proc,10,'4',allow_lab=True),(7,'lab'))
            for extra in (b'left_can_interface:=can0', b'right_can_interface:=can1',
                          b'arm_type:=v9', b'use_fake_hardware:=true'):
                (parent/'cmdline').write_bytes(b'\0'.join([*args,extra]))
                with self.assertRaises(RuntimeError):
                    supported_stop.launch_identity(proc,10,'4',allow_lab=True)
            (parent/'cmdline').write_bytes(b'\0'.join(args))
            for folder in (parent, manager):
                (folder/'environ').write_bytes(b'ROS_DOMAIN_ID=88\0')
                with self.assertRaisesRegex(RuntimeError, 'domain'):
                    supported_stop.launch_identity(proc,10,'4',allow_lab=True)
                (folder/'environ').write_bytes(b'ROS_DOMAIN_ID=4\0')

            for folder in (parent, manager):
                (folder/'environ').write_bytes(b'PATH=/bin\0')
                (folder/'stat').write_text(folder.name + ' (controller) ' + ' '.join(['0'] * 19 + [folder.name + '123']))
            self.assertEqual(supported_stop.ticket(proc, 10), [10, '10123', 7, '7123', 'lab'])
            (parent/'environ').write_bytes(b'ROS_DOMAIN_ID=4\0')
            with self.assertRaisesRegex(RuntimeError, 'domain'):
                supported_stop.ticket(proc, 10)
            (manager/'environ').write_bytes(b'ROS_DOMAIN_ID=4\0')

            overlay = proc/'diagnostic_versions'/'fe99c8d3458d'/'install'/'lib'/binary.name
            overlay.parent.mkdir(parents=True)
            overlay.write_bytes(b'diagnostic build')
            digest = hashlib.sha256(overlay.read_bytes()).hexdigest()
            stack.enter_context(patch.object(supported_stop, 'DIAGNOSTIC_LIBRARY', overlay))
            stack.enter_context(patch.object(supported_stop, 'DIAGNOSTIC_SHA256', digest))
            (manager/'maps').write_text(mapping(overlay, 'r--p') + mapping(overlay))
            self.assertEqual(supported_stop.launch_identity(proc,10,'4',allow_lab=True), (7,'lab:'+digest))
            with self.assertRaises(RuntimeError):
                supported_stop.verified_launch(proc,10,digest,'4')
            foreign = proc/'foreign'/binary.name
            foreign.parent.mkdir()
            foreign.write_bytes(overlay.read_bytes())
            for maps in ('', mapping(overlay,'r--p'), mapping(binary) + mapping(overlay),
                         mapping(foreign), mapping(overlay).rstrip('\n') + ' (deleted)\n'):
                (manager/'maps').write_text(maps)
                with self.subTest(maps=maps), self.assertRaises(RuntimeError):
                    supported_stop.launch_identity(proc,10,'4',allow_lab=True)
            stock_link.unlink()
            stock_link.symlink_to(foreign)
            (manager/'maps').write_text(mapping(foreign))
            with self.assertRaisesRegex(RuntimeError, '路徑'):
                supported_stop.launch_identity(proc,10,'4',allow_lab=True)
            (manager/'maps').write_text(mapping(overlay))
            foreign.replace(overlay)
            with self.assertRaisesRegex(RuntimeError, '替換'):
                supported_stop.launch_identity(proc,10,'4',allow_lab=True)
            (manager/'maps').write_text(mapping(overlay))
            overlay.write_bytes(b'a different build at the approved path')
            with self.assertRaisesRegex(RuntimeError, 'SHA-256'):
                supported_stop.launch_identity(proc,10,'4',allow_lab=True)

    def test_stop_multiple_verified_launches_and_reject_changed_identity(self):
        code = 'import signal; signal.signal(signal.SIGINT, lambda *_: exit(0)); print("ok",flush=True); signal.pause()'
        with contextlib.ExitStack() as stack:
            children = [stack.enter_context(subprocess.Popen([sys.executable,'-c',code], stdout=subprocess.PIPE)) for _ in range(2)]
            for child in children:
                stack.callback(lambda child=child: child.terminate() if child.poll() is None else None)
                self.assertEqual(child.stdout.readline(), b'ok\n')
            records = [[i, 'manager-start', child.pid, 'launch-start', 'id'] for i,child in enumerate(children, 1)]
            with patch.object(supported_stop,'ticket', side_effect=lambda _, idx: records[idx-1]):
                with self.assertRaisesRegex(RuntimeError, '已變更'):
                    supported_stop.signal_set([records[0], [*records[1][:-1], 'wrong']])
                self.assertTrue(all(child.poll() is None for child in children))
                supported_stop.signal_set(records)
            self.assertEqual([child.wait(timeout=1) for child in children], [0,0])
