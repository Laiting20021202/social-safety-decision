#!/usr/bin/env python3
"""Check that OpenArm changes carry a substantive root README update."""
import argparse
import os
import subprocess
import sys

README = "README.md"


def git(*args):
    return subprocess.check_output(["git", *args])


def readme_at(revision):
    spec = f"{revision}:{README}"
    result = subprocess.run(["git", "show", spec], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    return b" ".join(result.stdout.split()) if result.returncode == 0 else b""


def check(before, after, label):
    revisions = ["--cached"] if after is None else [before, after]
    names = git("diff", "--no-ext-diff", "--no-renames", "--name-only", "-z", *revisions, "--").split(b"\0")
    changed = {os.fsdecode(name) for name in names if name}
    if not changed:
        return True
    updated = readme_at(after or "")
    if not updated:
        print(f"{label} requires a nonempty root {README}", file=sys.stderr)
        return False
    if changed - {README} and (README not in changed or updated == readme_at(before)):
        print(f"{label} needs a root {README} update describing the change or its verification.", file=sys.stderr)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true", help="check the exact index about to be committed")
    mode.add_argument("--range", nargs=2, metavar=("BASE", "HEAD"), help="check each new commit and the net PR diff")
    args = parser.parse_args()
    os.chdir(os.fsdecode(git("rev-parse", "--show-toplevel").rstrip(b"\n")))
    if args.staged:
        return check("HEAD", None, "Staged changes")

    base, head = (git("rev-parse", "--verify", rev + "^{commit}").decode().strip() for rev in args.range)
    fork = git("merge-base", base, head).decode().strip()
    passed = check(fork, head, "Pull request")
    for line in git("rev-list", "--reverse", "--parents", "--no-merges", base + ".." + head).decode().splitlines():
        commit, *parents = line.split()
        if parents:
            # Existing published drafts can predate this rule. Their net PR diff is checked above.
            policy_present = subprocess.run(["git", "cat-file", "-e", parents[0] + ":scripts/check_delivery.py"],
                                            stderr=subprocess.DEVNULL).returncode == 0
            if policy_present:
                passed = check(parents[0], commit, commit[:12]) and passed
    return passed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
