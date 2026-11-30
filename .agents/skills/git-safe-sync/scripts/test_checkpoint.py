import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("checkpoint", Path(__file__).with_name("checkpoint.py"))
checkpoint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checkpoint)


class RecoveryTest(unittest.TestCase):
    def test_dirty_worktree_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / "source"
            repo.mkdir()
            def git(*args):
                return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE)
            git("init", "-q")
            git("config", "user.name", "Recovery test")
            git("config", "user.email", "recovery@example.invalid")
            (repo / "mixed.bin").write_bytes(b"initial\x00binary")
            (repo / "deleted").write_text("delete me")
            (repo / "unstaged-delete").write_text("delete later")
            (repo / "run.sh").write_text("#!/bin/sh\nexit 0\n")
            (repo / ".gitignore").write_text("private/\n")
            git("add", ".")
            git("commit", "-qm", "initial")
            (repo / "mixed.bin").write_bytes(b"staged\x00binary")
            (repo / "deleted").unlink()
            (repo / "run.sh").chmod(0o755)
            git("add", "mixed.bin", "deleted", "run.sh")
            (repo / "mixed.bin").write_bytes(b"unstaged\x00binary")
            (repo / "unstaged-delete").unlink()
            (repo / "中文 space\nname").write_text("untracked payload")
            (repo / "link").symlink_to("mixed.bin")
            (repo / "private").mkdir()
            (repo / "private" / "ignored.env").write_text("excluded")
            before = checkpoint.status(repo)
            index = checkpoint.index_digest(repo)
            snapshot = root / "backup"
            result = checkpoint.create(repo, snapshot)
            self.assertTrue(result["recovery_verified"])
            self.assertEqual(before, checkpoint.status(repo))
            self.assertEqual(index, checkpoint.index_digest(repo))
            target = root / "recovered"
            checkpoint.restore(snapshot, target)
            self.assertEqual(before, checkpoint.status(target))
            self.assertFalse((target / "private").exists())
            with self.assertRaisesRegex(ValueError, "must not exist"):
                checkpoint.restore(snapshot, target)
            with self.assertRaisesRegex(ValueError, "outside"):
                checkpoint.create(repo, repo / "unsafe-backup")
            with (snapshot / "staged.patch").open("ab") as stream:
                stream.write(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                checkpoint.restore(snapshot, root / "bad-recovery")
            self.assertFalse((root / "bad-recovery").exists())


if __name__ == "__main__":
    unittest.main()
