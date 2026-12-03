#!/usr/bin/env python3
"""Back up merged task PRs, verify an isolated restore, then optionally retire their heads."""

import argparse
import http.client
import json
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

from checkpoint import digest
from git_credential_keyring import ACCOUNT, REPOSITORY


TASK_TYPES = {"build", "chore", "ci", "codex", "docs", "feat", "feature", "fix",
              "perf", "refactor", "revert", "style", "test"}
ANCHOR = "refs/heads/archived-tips"
GUARD = "OPENARM_RETIRE_GUARD"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(repo, *args, data=None, extra_env=None):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_NO_REPLACE_OBJECTS": "1"}
    env.update(extra_env or {})
    result = subprocess.run(["git", "-C", str(repo), *map(str, args)],
                            input=data, capture_output=True, env=env)
    if result.returncode:
        # Git diagnostics can contain a remote URL or credential-helper output.
        raise RuntimeError(f"Git {args[0]} failed (exit {result.returncode})")
    return result.stdout.decode().strip()


def verified_origin(repo):
    urls = git(repo, "remote", "get-url", "--all", "origin").splitlines()
    pushes = git(repo, "remote", "get-url", "--push", "--all", "origin").splitlines()
    expected = "https://github.com/" + REPOSITORY
    require(len(urls) == len(pushes) == 1 and
            all(u.lower().removesuffix(".git") == expected for u in urls + pushes),
            "origin must fetch and push only the project's GitHub HTTPS repository")
    return urls[0]


def github_reader(repo):
    origin = verified_origin(repo)
    fields = git(repo, "credential", "fill", data=f"url={origin}\n\n".encode())
    credential = dict(line.split("=", 1) for line in fields.splitlines() if "=" in line)
    token = credential.get("password")
    require(token and token.isascii() and token.isprintable()
            and credential.get("username", "").lower() == ACCOUNT,
            "Project GitHub credential unavailable")

    def read(path):
        # A fixed host prevents following a redirect with the bearer credential.
        conn = http.client.HTTPSConnection("api.github.com", timeout=30)
        try:
            conn.request("GET", f"/repos/{REPOSITORY}/{path}", headers={
                "Accept": "application/vnd.github+json", "User-Agent": "openarm-retire-merged",
                "Authorization": f"Bearer {token}",
            })
            response = conn.getresponse()
            require(response.status == 200, f"GitHub {path} returned HTTP {response.status}")
            return json.load(response)
        finally:
            conn.close()

    return read


def same_project(side):
    return ((side.get("repo") or {}).get("full_name") or "").lower() == REPOSITORY


def remote_heads(repo):
    lines = git(repo, "ls-remote", "--heads", "origin").splitlines()
    return {ref.removeprefix("refs/heads/"): oid for oid, ref in
            (line.split("\t") for line in lines)}


def open_branches(read):
    busy = set()
    page = 1
    while True:
        prs = read(f"pulls?state=open&per_page=100&page={page}")
        for pr in prs:
            for side in (pr["base"], pr["head"]):
                if same_project(side):
                    busy.add(side["ref"])
        if len(prs) < 100:
            return busy
        page += 1


def audit(repo, read, numbers):
    heads = remote_heads(repo)
    main = heads["main"]
    busy = open_branches(read)
    rows = []
    for number in numbers:
        pr = read(f"pulls/{number}")
        base, source = pr["base"], pr["head"]
        branch, head = source["ref"], source["sha"]
        require(pr["number"] == number and pr["state"] == "closed" and pr["merged"] is True
                and not pr["draft"] and base["ref"] == "main" and same_project(base)
                and same_project(source), f"PR #{number} is not a merged project PR into main")
        prefix, sep, name = branch.partition("/")
        require(sep and name and prefix in TASK_TYPES, f"Not a short-lived task branch: {branch}")
        require(branch not in busy, f"An open PR depends on {branch}")
        require(heads.get(branch) == head, f"Remote head missing or changed: {branch}")
        status = read("branches/" + quote(branch, safe=""))
        require(status["protected"] is False and status["commit"]["sha"] == head,
                f"Protected or changed branch: {branch}")
        rows.append({"pr": number, "branch": branch, "head": head, "merge": pr["merge_commit_sha"]})

    require(len(rows) == len({row["branch"] for row in rows}), "Duplicate task branch")
    # Bring missing objects into a stale checkout without moving its refs or FETCH_HEAD.
    tips = [main, *(row["head"] for row in rows), *(row["merge"] for row in rows)]
    objects = git(repo, "cat-file", "--batch-check", data=("\n".join(tips) + "\n").encode())
    if any(line.endswith(" missing") for line in objects.splitlines()):
        refs = ["refs/heads/main", *("refs/heads/" + row["branch"] for row in rows)]
        git(repo, "fetch", "--no-tags", "--no-prune", "--no-write-fetch-head",
            "--recurse-submodules=no", "--refmap=", "origin", *refs)
    for row in rows:
        git(repo, "cat-file", "-e", row["head"] + "^{commit}")
        git(repo, "merge-base", "--is-ancestor", row["merge"], main)
    return main, rows


def tips_for(rows):
    return {"refs/heads/" + row["branch"]: row["head"] for row in rows}


def save_receipt(dest, receipt):
    pending = dest / "verification.json.tmp"
    with pending.open("w") as output:
        json.dump(receipt, output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    pending.replace(dest / "verification.json")
    directory = os.open(dest, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def backup(repo, dest, main, rows):
    common = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir"))
    root = Path(git(repo, "rev-parse", "--show-toplevel"))
    require(not dest.is_relative_to(root) and not dest.is_relative_to(common),
            "Choose a new backup directory outside the worktree and its Git directory")
    dest.mkdir(mode=0o700)
    bundle = dest / "heads.bundle"
    tips = tips_for(rows)
    with tempfile.TemporaryDirectory(prefix="openarm-restore-") as temporary:
        tmp = Path(temporary)
        build, trial = tmp / "build.git", tmp / "trial.git"
        for bare in (build, trial):
            git(tmp, "init", "--quiet", "--bare", "--template=", bare)

        # Only the builder borrows objects. Its synthetic commit names every tip,
        # so ordinary Git can store a small bundle whose prerequisite is main.
        (build / "objects/info/alternates").write_text(str(common / "objects") + "\n")
        parents = []
        for oid in dict.fromkeys([main, *tips.values()]):
            parents.extend(["-p", oid])
        message = json.dumps({"project": REPOSITORY, "branches": rows}, indent=2)
        tree = git(repo, "rev-parse", main + "^{tree}")
        anchor = git(build, "-c", "user.name=Branch recovery", "-c", "user.email=offline@invalid",
                     "-c", "commit.gpgSign=false", "commit-tree", tree, *parents,
                     data=(message + "\n").encode())
        git(build, "update-ref", ANCHOR, anchor)
        git(build, "bundle", "create", bundle, ANCHOR, "^" + main)
        with bundle.open("rb") as saved:
            os.fsync(saved.fileno())

        # Restore into a separate object database containing only main and the bundle.
        git(trial, "fetch", "--no-tags", common, main + ":refs/heads/main")
        git(trial, "bundle", "verify", bundle)
        git(trial, "fetch", "--no-tags", bundle, ANCHOR + ":refs/recovery/archived-tips")
        require(git(trial, "rev-parse", "refs/recovery/archived-tips") == anchor,
                "Restored bundle anchor differs")
        for ref, oid in tips.items():
            git(trial, "merge-base", "--is-ancestor", oid, anchor)
            git(trial, "update-ref", ref, oid)
            require(git(trial, "rev-parse", ref) == oid, f"Failed to restore {ref}")
        git(trial, "fsck", "--connectivity-only", "--no-reflogs")

    receipt = {"repository": REPOSITORY, "remote": "origin", "main": main, "branches": rows, "anchor": anchor,
               "bundle_sha256": digest(bundle), "isolated_restore_verified": True,
               "phase": "backup verified"}
    save_receipt(dest, receipt)
    (dest / "restore.txt").write_text(
        "In a fresh clone with the main commit named in verification.json:\n"
        "  git bundle verify /absolute/path/to/heads.bundle\n"
        f"  git fetch /absolute/path/to/heads.bundle {ANCHOR}:refs/recovery/archived-tips\n"
        "For each selected branch use its branch name and exact head from verification.json:\n"
        "  git branch <original-branch> <original-head>\n"
        "Before republishing, check the remote name is still free:\n"
        "  git ls-remote --heads origin refs/heads/<original-branch>\n"
        "  git push origin <original-branch>:refs/heads/<original-branch>\n")
    return receipt


def verify_advertisement(data, expected):
    seen = {}
    for record in data.decode().splitlines():
        fields = record.split()
        require(len(fields) == 4, "Invalid pre-push record")
        action, local, ref, old = fields
        require(action == "(delete)" and local == "0" * len(old) and ref not in seen,
                "Unapproved update in pre-push record")
        seen[ref] = old
    require(seen == expected, "Advertised remote heads differ from the verified deletion set")


def pre_push(args, data):
    config = json.loads(os.environ[GUARD])
    try:
        verify_advertisement(data, config["expected"])
        if config["original"]:
            result = subprocess.run([config["original"], *args], input=data)
            require(result.returncode == 0, "The existing pre-push hook declined the push")
    except RuntimeError as error:
        Path(config["failure"]).write_text(str(error))
        raise
    Path(config["ack"]).touch()


def guarded_push(repo, dest, rows, dry_run):
    # Use the private backup filesystem for the executable shim. Other hooks and the
    # original pre-push hook keep their normal arguments, working directory and stdin.
    original = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-path", "hooks/pre-push"))
    expected = tips_for(rows)
    with tempfile.TemporaryDirectory(prefix="push-hooks-", dir=dest) as temporary:
        scratch = Path(temporary)
        hooks = scratch / "hooks"
        hooks.mkdir()
        if original.parent.is_dir():
            for entry in original.parent.iterdir():
                if entry.name != "pre-push":
                    (hooks / entry.name).symlink_to(entry)
        wrapper = hooks / "pre-push"
        command = shlex.join([sys.executable, str(Path(__file__).resolve()), "--pre-push"])
        wrapper.write_text('#!/bin/sh\nexec ' + command + ' "$@"\n')
        wrapper.chmod(0o700)
        require(os.access(wrapper, os.X_OK), "The backup filesystem must allow executable hooks")
        ack, failure = scratch / "guard-ran", scratch / "guard-failed"
        config = {"expected": expected, "ack": str(ack), "failure": str(failure),
                  "original": str(original) if os.access(original, os.X_OK) else None}
        flags = ["--atomic", "--porcelain", "--no-follow-tags"]
        if dry_run:
            flags.append("--dry-run")
        try:
            git(repo, "-c", "core.hooksPath=" + str(hooks), "push", *flags, "origin",
                *(":" + ref for ref in expected), extra_env={GUARD: json.dumps(config)})
        except RuntimeError:
            if failure.is_file():
                raise RuntimeError(failure.read_text()) from None
            raise RuntimeError("Atomic push declined. Recheck remote state and Git server permissions.") from None
        require(ack.is_file(), "Git did not invoke the deletion guard")


def run(repo, dest, numbers, apply):
    require(all(n > 0 for n in numbers) and len(set(numbers)) == len(numbers),
            "Use distinct positive PR numbers")
    read = github_reader(repo)
    main, rows = audit(repo, read, numbers)
    receipt = backup(repo, dest, main, rows)
    guarded_push(repo, dest, rows, dry_run=True)
    if not apply:
        print(f"Dry run verified a recoverable backup for {len(rows)} task branches at {dest}")
        return

    current_main, current_rows = audit(repo, read, numbers)
    require(current_rows == rows, "PR or source metadata changed during verification")
    git(repo, "merge-base", "--is-ancestor", main, current_main)
    verified_origin(repo)
    receipt["phase"] = "push requested"
    save_receipt(dest, receipt)
    guarded_push(repo, dest, rows, dry_run=False)
    remaining = remote_heads(repo)
    for row in rows:
        require(row["branch"] not in remaining, f"Remote name still exists: {row['branch']}")
        require(read(f"pulls/{row['pr']}")["merged"] is True, f"Merged state changed: #{row['pr']}")
    receipt.update(phase="retired", verified_main=current_main, remaining_branches=len(remaining))
    save_receipt(dest, receipt)
    print(f"Retired {len(rows)} merged task branches. {len(remaining)} remain. Backup: {dest}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", default=".", type=Path)
    cli.add_argument("--backup-dir", required=True, type=Path,
                     help="New private directory, outside the repository, on an executable filesystem")
    cli.add_argument("--apply", action="store_true",
                     help="Delete verified refs after backing up. Default: back up and dry-run only.")
    cli.add_argument("pr", type=int, nargs="+", help="Merged GitHub pull request number(s)")
    args = cli.parse_args()
    # Do not follow an existing final symlink. mkdir must reject every pre-existing destination.
    dest = args.backup_dir.parent.resolve() / args.backup_dir.name
    run(args.repo.resolve(), dest, args.pr, args.apply)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        if sys.argv[1:2] == ["--pre-push"]:
            pre_push(sys.argv[2:], sys.stdin.buffer.read())
        else:
            main()
    except (RuntimeError, OSError, KeyError, ValueError, http.client.HTTPException) as error:
        sys.exit(str(error))
