import io
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

from trial_records import download


HERE = Path(__file__).resolve().parent
REMOTE = '/tmp/cod-trial-a1B2c3D4'


def archive(path, records):
    with tarfile.open(path, 'w:gz') as tar:
        for name, data in records.items():
            info = tarfile.TarInfo('./' + name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


class TrialRecordsTest(unittest.TestCase):
    def test_interrupted_or_unexpected_archive_preserves_existing_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            previous = root / 'tracking.jsonl'
            previous.write_bytes(b'previous')
            packed = root / 'remote.tar.gz'
            transport = ['sh', '-c', 'cat "$1"', 'mock-ssh', str(packed)]
            records = {'tracking.jsonl': b'new', 'initial.json': b'{}'}
            archive(packed, records)
            packed.write_bytes(packed.read_bytes()[:-4])
            with self.assertRaises(EOFError):
                download(root, REMOTE, transport)
            archive(packed, {**records, 'events.log': b'overwrite workstation events'})
            with self.assertRaises(ValueError):
                download(root, REMOTE, transport)
            self.assertEqual(previous.read_bytes(), b'previous')
            self.assertFalse((root / 'initial.json').exists())
            self.assertFalse((root / 'events.log').exists())

    def test_ssh_failure_keeps_original_status_and_collect_never_repeats_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive(root / 'remote.tar.gz', {'nuc-events.log': b'STOP: operator heartbeat lost\n',
                                             'initial.json': b'{}', 'host-exit': b'1\n'})
            ssh = root / 'ssh'
            ssh.write_text("""#!/usr/bin/env bash
case "${!#}" in
  *'mktemp -d /tmp/cod-trial-'*) echo stage >> "$FIXTURE/calls"; cat >/dev/null; echo /tmp/cod-trial-a1B2c3D4 ;;
  *'run-recorded.sh feedback') echo control >> "$FIXTURE/calls"; echo 'test connection lost'; exit 255 ;;
  *'find . -maxdepth 1'*) echo collect >> "$FIXTURE/calls"; cat "$FIXTURE/remote.tar.gz" ;;
  *) echo unexpected >> "$FIXTURE/calls"; exit 2 ;;
esac
""")
            ssh.chmod(0o700)
            env = dict(os.environ, FIXTURE=tmp, XDG_STATE_HOME=tmp, PATH=tmp + ':' + os.environ['PATH'])
            launcher = str(HERE / 'openarm-cod-test')
            attempt = subprocess.run([launcher, 'feedback'], env=env, input='READY\n', text=True,
                                     capture_output=True, timeout=15)
            self.assertEqual(attempt.returncode, 255, (attempt.stdout, attempt.stderr))
            run, = (root / 'openarm-cod-grasp').iterdir()
            self.assertEqual((run / 'nuc-run.txt').read_text().strip(), REMOTE)
            self.assertIn('test connection lost', (run / 'events.log').read_text())
            self.assertIn('operator heartbeat lost', (run / 'nuc-events.log').read_text())
            subprocess.run([launcher, 'collect', str(run)], env=env, capture_output=True, check=True)
            self.assertEqual((root / 'calls').read_text().splitlines(), ['stage', 'control', 'collect', 'collect'])

    def test_nuc_records_operator_eof_and_preserves_first_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / 'run-recorded.sh'
            shutil.copyfile(HERE / script.name, script)
            (root / 'host.py').write_text(
                'import sys\nassert sys.stdin.readline() == ".\\n"\nassert sys.stdin.read() == ""\n'
                'print("STOP: operator connection closed", file=sys.stderr)\nsys.exit(17)\n')
            first = subprocess.run(['bash', str(script), 'run'], input=b'.\n', capture_output=True)
            self.assertEqual(first.returncode, 17)
            again = subprocess.run(['bash', str(script), 'run'], input=b'', capture_output=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual((root / 'nuc-events.log').read_text(), 'STOP: operator connection closed\n')
            self.assertEqual((root / 'host-exit').read_text(), '17\n')


if __name__ == '__main__':
    unittest.main()
