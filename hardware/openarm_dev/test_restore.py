import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import restore


class RestoreTests(unittest.TestCase):
    def test_valid_cached_asset_requires_no_network(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder); data = b'pinned archive'
            (cache / 'rootfs.part00').write_bytes(data)
            asset = {'name': 'rootfs.part00', 'sha256': hashlib.sha256(data).hexdigest(),
                     'bytes': len(data), 'url': 'https://github.com/Laiting20021202/social-safety-decision/releases/download/test/rootfs.part00'}
            with patch('restore.urllib.request.urlopen', side_effect=AssertionError('network used')):
                self.assertEqual(restore.download(asset, cache).read_bytes(), data)

    def test_rejects_path_escape_and_untrusted_download_origin(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, url in [('../outside', 'https://github.com/'), ('archive', 'https://untrusted.invalid/archive')]:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    restore.download({'name': name, 'sha256': '0' * 64, 'bytes': 0, 'url': url}, Path(folder))

    def test_refuses_to_retag_an_unrelated_existing_image(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'snapshot.lock.json').write_text(json.dumps({'tag': 'existing:tag',
                'snapshot_id': 'expected', 'assets': [], 'archives': {}}))
            result = type('Result', (), {'returncode': 0, 'stdout': json.dumps([{'Config': {'Labels': {}}}])})()
            with patch.object(restore, 'HERE', root), \
                    patch('sys.argv', ['restore.py', '--cache', str(root / 'cache')]), \
                    patch('restore.subprocess.run', return_value=result) as run:
                with self.assertRaisesRegex(ValueError, 'Refusing to replace'):
                    restore.main()
                self.assertEqual(run.call_count, 1)


if __name__ == '__main__':
    unittest.main()
