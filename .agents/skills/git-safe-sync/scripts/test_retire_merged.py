import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

import retire_merged as retire


class RetireMergedTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.repo = self.root / "work"
        self.remote = self.root / "origin.git"
        git = retire.git
        git(self.root, "init", "--bare", "--quiet", self.remote)
        git(self.root, "init", "--quiet", "-b", "main", self.repo)
        git(self.repo, "config", "user.name", "Test author")
        git(self.repo, "config", "user.email", "test@invalid")
        git(self.repo, "config", "commit.gpgsign", "false")
        git(self.repo, "remote", "add", "origin", self.remote)
        git(self.repo, "commit", "--allow-empty", "-m", "baseline")
        self.base = git(self.repo, "rev-parse", "HEAD")
        self.prs = {}
        self.opens = []
        for number, branch in enumerate(["fix/arm", "docs/arm"], start=1):
            git(self.repo, "switch", "-c", branch)
            (self.repo / f"part{number}").write_text(branch)
            git(self.repo, "add", f"part{number}")
            git(self.repo, "commit", "-m", f"work for {number}")
            head = git(self.repo, "rev-parse", "HEAD")
            git(self.repo, "switch", "main")
            git(self.repo, "merge", "--squash", branch)
            git(self.repo, "commit", "-m", f"squash PR {number}")
            self.prs[number] = {
                "number": number, "merged": True, "state": "closed", "draft": False,
                "merge_commit_sha": git(self.repo, "rev-parse", "HEAD"),
                "base": {"ref": "main", "repo": {"full_name": retire.REPOSITORY}},
                "head": {"ref": branch, "sha": head, "repo": {"full_name": retire.REPOSITORY}},
            }
        git(self.repo, "push", "origin", "main", "fix/arm", "docs/arm")
        self.protected = False
        self.dest = self.root / "backup"

    def read(self, path):
        if path.startswith("pulls?"):
            return self.opens
        if path.startswith("branches/"):
            branch = unquote(path.removeprefix("branches/"))
            return {"protected": self.protected,
                    "commit": {"sha": retire.remote_heads(self.repo)[branch]}}
        return self.prs[int(path.removeprefix("pulls/"))]

    def test_backup_recovers_exact_squashed_heads_and_dry_run_keeps_them(self):
        before = retire.remote_heads(self.repo)
        with patch.object(retire, "github_reader", return_value=self.read):
            retire.run(self.repo, self.dest, [1, 2], apply=False)
        self.assertEqual(before, retire.remote_heads(self.repo))
        receipt = json.loads((self.dest / "verification.json").read_text())
        bundle = self.dest / "heads.bundle"
        self.assertEqual(retire.digest(bundle), receipt["bundle_sha256"])
        self.assertEqual(receipt["phase"], "backup verified")
        fresh = self.root / "fresh.git"
        retire.git(self.root, "init", "--bare", "--quiet", fresh)
        retire.git(fresh, "fetch", "--no-tags", self.remote, "refs/heads/main:refs/heads/main")
        for row in receipt["branches"]:
            with self.assertRaises(RuntimeError):
                retire.git(fresh, "cat-file", "-e", row["head"])
        retire.git(fresh, "bundle", "verify", bundle)
        retire.git(fresh, "fetch", bundle, retire.ANCHOR + ":refs/recovery/test")
        for row in receipt["branches"]:
            retire.git(fresh, "branch", row["branch"], row["head"])
            self.assertEqual(row["head"], retire.git(fresh, "rev-parse", row["branch"]))

    def test_changed_head_aborts_every_deletion(self):
        _, rows = retire.audit(self.repo, self.read, [1, 2])
        self.dest.mkdir()
        retire.guarded_push(self.repo, self.dest, rows, dry_run=True)
        retire.git(self.repo, "switch", "docs/arm")
        retire.git(self.repo, "commit", "--allow-empty", "-m", "concurrent new work")
        retire.git(self.repo, "push", "origin", "docs/arm")
        changed = retire.remote_heads(self.repo)
        with self.assertRaisesRegex(RuntimeError, "Advertised remote heads"):
            retire.guarded_push(self.repo, self.dest, rows, dry_run=False)
        self.assertEqual(changed, retire.remote_heads(self.repo))
        with self.assertRaisesRegex(RuntimeError, "changed"):
            retire.audit(self.repo, self.read, [2])

    def test_original_hooks_get_argv_and_input_and_can_veto(self):
        _, rows = retire.audit(self.repo, self.read, [1])
        self.dest.mkdir()
        hooks = self.root / "existing hooks"
        hooks.mkdir()
        retire.git(self.repo, "config", "core.hooksPath", hooks)
        hook = hooks / "pre-push"
        hook.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > args-seen\ncat > refs-seen\nexit 1\n')
        hook.chmod(0o700)
        with self.assertRaisesRegex(RuntimeError, "existing pre-push hook"):
            retire.guarded_push(self.repo, self.dest, rows, dry_run=False)
        self.assertEqual(["origin", str(self.remote)], (self.repo / "args-seen").read_text().splitlines())
        retire.verify_advertisement((self.repo / "refs-seen").read_bytes(), retire.tips_for(rows))
        self.assertIn("fix/arm", retire.remote_heads(self.repo))
        self.assertEqual(str(hooks), retire.git(self.repo, "config", "core.hooksPath"))

    def test_apply_deletes_only_approved_remote_refs_in_local_fixture(self):
        before = retire.remote_heads(self.repo)
        with patch.object(retire, "github_reader", return_value=self.read), patch.object(retire, "verified_origin"):
            retire.run(self.repo, self.dest, [1], apply=True)
        self.assertEqual({k: v for k, v in before.items() if k != "fix/arm"},
                         retire.remote_heads(self.repo))
        self.assertEqual(before["fix/arm"], retire.git(self.repo, "rev-parse", "fix/arm"))
        receipt = json.loads((self.dest / "verification.json").read_text())
        self.assertEqual(receipt["phase"], "retired")

    def test_refuses_historical_non_task_and_cross_repository_prs(self):
        side = self.prs[1]["head"]
        for branch in ("main", "2d_version", "3d_version", "layer/perception", "release/v1", "random/work"):
            with self.subTest(branch=branch), patch.dict(side, ref=branch):
                with self.assertRaisesRegex(RuntimeError, "short-lived"):
                    retire.audit(self.repo, self.read, [1])
        for side in ("base", "head"):
            with self.subTest(side=side), patch.dict(self.prs[1][side], repo={"full_name": "fork/other"}):
                with self.assertRaisesRegex(RuntimeError, "project PR"):
                    retire.audit(self.repo, self.read, [1])
        with patch.dict(self.prs[1], draft=True), self.assertRaisesRegex(RuntimeError, "project PR"):
            retire.audit(self.repo, self.read, [1])

    def test_refuses_protected_heads_open_dependencies_and_unreachable_merge(self):
        self.protected = True
        with self.assertRaisesRegex(RuntimeError, "Protected"):
            retire.audit(self.repo, self.read, [1])
        self.protected = False
        branch = self.prs[1]["head"]
        self.opens = [{"base": branch, "head": self.prs[2]["head"]}]
        with self.assertRaisesRegex(RuntimeError, "open PR"):
            retire.audit(self.repo, self.read, [1])
        self.opens = []
        with patch.dict(self.prs[1], merge_commit_sha=branch["sha"]), self.assertRaises(RuntimeError):
            retire.audit(self.repo, self.read, [1])

    def test_stale_clone_fetches_objects_without_changing_local_refs(self):
        fresh = self.root / "stale"
        retire.git(self.root, "init", "--quiet", "-b", "unborn", fresh)
        retire.git(fresh, "remote", "add", "origin", self.remote)
        retire.git(fresh, "fetch", "--no-tags", self.remote, self.base + ":refs/heads/main")
        refs = retire.git(fresh, "show-ref")
        fetch_head = (fresh / ".git/FETCH_HEAD").read_bytes()
        current_main, rows = retire.audit(fresh, self.read, [1])
        self.assertEqual(self.prs[2]["merge_commit_sha"], current_main)
        self.assertEqual(self.prs[1]["head"]["sha"], rows[0]["head"])
        self.assertEqual(refs, retire.git(fresh, "show-ref"))
        self.assertEqual(fetch_head, (fresh / ".git/FETCH_HEAD").read_bytes())

    def test_rejects_missing_extra_duplicate_and_update_hook_records(self):
        oid = self.prs[1]["head"]["sha"]
        ref = "refs/heads/fix/arm"
        expected = {ref: oid}
        line = f"(delete) {'0' * len(oid)} {ref} {oid}\n".encode()
        retire.verify_advertisement(line, expected)
        for data in (b"", line * 2, line.replace(b"fix/arm", b"main"), line.replace(b"(delete)", b"HEAD")):
            with self.subTest(data=data), self.assertRaises(RuntimeError):
                retire.verify_advertisement(data, expected)

    def test_rejects_other_configured_push_targets_before_asking_for_credentials(self):
        expected = "https://github.com/" + retire.REPOSITORY + ".git"
        retire.git(self.repo, "remote", "set-url", "origin", expected)
        retire.git(self.repo, "remote", "set-url", "--add", "--push", "origin", expected)
        retire.git(self.repo, "remote", "set-url", "--add", "--push", "origin", "https://example.org/fork")
        with self.assertRaisesRegex(RuntimeError, "origin"):
            retire.github_reader(self.repo)


if __name__ == "__main__":
    unittest.main()
