import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import snapshot


class SnapshotTests(unittest.TestCase):
    def test_export_excludes_credentials_and_data_but_keeps_software(self):
        source = io.BytesIO()
        with tarfile.open(fileobj=source, mode='w') as archive:
            for name in ['usr/lib/driver.so', 'root/.codex/auth.json', 'root/openarm_bags/run.db3',
                         'etc/shadow', 'root/.docker/config.json', 'app/.env.production']:
                data = b'installed software'
                member = tarfile.TarInfo(name); member.size = len(data); member.mode = 0o755
                archive.addfile(member, io.BytesIO(data))
        source.seek(0)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / 'rootfs.tar.gz'
            files, _ = snapshot.copy_archive(source, dest)
            self.assertEqual(list(files), ['usr/lib/driver.so'])
            with tarfile.open(dest) as archive:
                self.assertEqual(archive.getmember('usr/lib/driver.so').mode, 0o755)
                self.assertEqual(archive.getnames(), ['usr/lib/driver.so'])

    def test_rejects_traversal_and_unexpected_private_key(self):
        with self.assertRaises(ValueError):
            snapshot.excluded('../outside')
        reader = snapshot.CheckedReader(io.BytesIO(b'-----BEGIN OPENSSH PRIVATE KEY-----\n' + b'A' * 48), 'config.txt')
        with self.assertRaises(ValueError):
            reader.read()

    def test_scans_across_read_boundaries(self):
        reader = snapshot.CheckedReader(io.BytesIO(b'-----BEGIN OPENSSH PRIVATE KEY-----\n' + b'A' * 48), 'config.txt')
        reader.read(20)
        with self.assertRaises(ValueError):
            reader.read(100)

    def test_solver_symbols_are_not_github_credentials(self):
        data = b'highs_' + b'LongSolverFunctionName' * 3
        self.assertEqual(snapshot.CheckedReader(io.BytesIO(data), 'solver.so').read(), data)

    def test_public_fixture_requires_exact_reviewed_bytes(self):
        data = b'-----BEGIN OPENSSH PRIVATE KEY-----\n' + b'A' * 48
        with patch.dict(snapshot.PUBLIC_FIXTURES, {'test.key': hashlib.sha256(data).hexdigest()}):
            reader = snapshot.CheckedReader(io.BytesIO(data), 'test.key')
            reader.read(); self.assertEqual(reader.finish(), hashlib.sha256(data).hexdigest())
            reader = snapshot.CheckedReader(io.BytesIO(data + b'changed'), 'test.key')
            reader.read()
            with self.assertRaises(ValueError):
                reader.finish()

    def test_workspace_preserves_install_and_absolute_source_symlinks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'source'; root.mkdir()
            (root / 'ros2_ws/install').mkdir(parents=True)
            (root / 'ros2_ws/install/driver.so').write_bytes(b'compiled driver')
            os.link(root / 'ros2_ws/install/driver.so', root / 'ros2_ws/install/driver-copy.so')
            (root / 'ros2_ws/install/source.py').symlink_to('/root/openarm/ros2_ws/src/source.py')
            (root / '.aws').mkdir(); (root / '.aws/credentials').write_text('private')
            (root / 'cfdp_dataset').mkdir(); (root / 'cfdp_dataset/large.bin').write_bytes(b'data')
            dest = Path(folder) / 'workspace.tar.gz'
            files = snapshot.workspace_archive(root, dest)
            self.assertEqual(files, {name: hashlib.sha256(b'compiled driver').hexdigest()
                                     for name in ('ros2_ws/install/driver.so', 'ros2_ws/install/driver-copy.so')})
            with tarfile.open(dest) as archive:
                self.assertEqual(archive.getmember('ros2_ws/install/source.py').linkname,
                                 '/root/openarm/ros2_ws/src/source.py')
                self.assertNotIn('.aws', archive.getnames())
                self.assertNotIn('cfdp_dataset', archive.getnames())
                self.assertTrue(archive.getmember('ros2_ws/install/driver.so').islnk())


if __name__ == '__main__':
    unittest.main()
