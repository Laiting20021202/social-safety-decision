import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from supported_stop import release, signal_launch, verified_launch


class SupportedStopTest(unittest.TestCase):
    def temporary_stage(self, prefix):
        directory = Path('/tmp', prefix + uuid4().hex[:8])
        directory.mkdir(mode=0o700)
        self.addCleanup(shutil.rmtree, directory)
        return directory

    def test_matching_manager_parent_domain_pid_and_snapshot_are_all_required(self):
        stage = self.temporary_stage('cod-native-')
        (stage/'launch.pid').write_text('7')
        evidence = b'unique initial CAN snapshot'
        (stage/'initial.json').write_bytes(evidence)
        digest = hashlib.sha256(evidence).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            proc = Path(tmp)
            parent, child = proc/'7', proc/'10'
            parent.mkdir()
            child.mkdir()
            (child/'cmdline').write_bytes(b'/opt/ros/humble/lib/controller_manager/ros2_control_node\0--ros-args\0')
            (child/'status').write_text('PPid:\t7\n')
            (parent/'environ').write_bytes(b'ROS_DOMAIN_ID=4\0')
            args = [b'python3', b'/opt/ros/humble/bin/ros2', b'launch', os.fsencode(stage/'native.launch.py'), b'use_fake_hardware:=false']
            (parent/'cmdline').write_bytes(b'\0'.join(args))
            self.assertEqual(verified_launch(proc, 10, digest, '4'), 7)
            for wrong_digest, wrong_domain in [('wrong', '4'), (digest, '88')]:
                with self.assertRaises(RuntimeError):
                    verified_launch(proc, 10, wrong_digest, wrong_domain)
            (stage/'launch.pid').write_text('12')
            with self.assertRaises(RuntimeError):
                verified_launch(proc, 10, digest, '4')
            (parent/'cmdline').write_bytes(b'\0'.join([*args[:3], b'openarm_bringup', b'openarm.bimanual.launch.py', args[-1]]))
            with self.assertRaisesRegex(RuntimeError, '手動'):
                verified_launch(proc, 10, digest, '4')

    def test_exact_signal_exits_a_disposable_process(self):
        program = 'import signal; signal.signal(signal.SIGINT, lambda *_: exit(0)); print("ready", flush=True); signal.pause()'
        with subprocess.Popen([sys.executable, '-c', program], stdout=subprocess.PIPE) as child:
            try:
                self.assertEqual(child.stdout.readline(), b'ready\n')
                with patch('supported_stop.verified_launch', return_value=child.pid):
                    signal_launch(123, 'mock', '4')
                self.assertEqual(child.wait(timeout=2), 0)
            finally:
                if child.poll() is None:
                    child.terminate()

    def test_idle_contended_and_already_stopped_never_signal(self):
        trial = self.temporary_stage('cod-trial-')
        saved = {'Id': 'abc', 'Image': 'lab', 'Name': '/openarm-dev', 'ros_domain_id': 4}
        (trial/'native_container.json').write_text(json.dumps(saved))
        lock = trial/'lock'
        with patch('supported_stop.Path.cwd', return_value=trial), patch('host.info', return_value=saved), \
                patch('host.LOCK', lock, create=True), patch('host.snapshot'), patch('host.owners', return_value=[]) as owners, \
                patch('wire.Wire') as listener, patch('supported_stop.subprocess.run') as command:
            release()
            with lock.open('a') as other:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, '仍在執行'):
                    release()
            owners.return_value = ['openarm-dev', 'other']
            with self.assertRaisesRegex(RuntimeError, '不唯一'):
                release()
            listener.assert_not_called()
            command.assert_not_called()

    def test_cli_support_confirmation_and_idle_exit_with_a_local_transport(self):
        trial = self.temporary_stage('cod-trial-')
        (trial/'native_container.json').write_text(json.dumps({'Id':'one', 'Image':'lab', 'Name':'/openarm-dev', 'ros_domain_id':4}))
        (trial/'host.py').write_text("from pathlib import Path\nCONTAINER='openarm-dev'\nLOCK=Path('lock')\n"
                                    "def info(_): return {'Id':'one','Image':'lab'}\n"
                                    "def snapshot(tag): Path(tag).touch()\ndef owners(): return []\ndef output(*args): raise AssertionError()\n")
        (trial/'wire.py').write_text('BUS={}\nclass Wire: pass\n')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/'record with spaces'
            run.mkdir()
            (run/'nuc-run.txt').write_text(str(trial)+'\n')
            ssh = root/'ssh'
            ssh.write_text('#!/bin/sh\nfor arg do cmd=$arg; done\nexec sh -ec "$cmd"\n')
            ssh.chmod(0o700)
            command = [Path(__file__).with_name('openarm-cod-test'), 'stop-supported', run]
            env = dict(os.environ, PATH=str(root)+os.pathsep+os.environ['PATH'])
            declined = subprocess.run(command, input='NO\n', text=True, capture_output=True, env=env)
            self.assertNotEqual(declined.returncode, 0)
            self.assertFalse((run/'supported-stop.log').exists())
            idle = subprocess.run(command, input='SUPPORTED\n', text=True, capture_output=True, env=env)
            self.assertEqual(idle.returncode, 0, idle.stderr)
            self.assertIn('沒有原生控制器', (run/'supported-stop.log').read_text())
            self.assertEqual(list(trial.glob('supported-stop-*.py')), [])
