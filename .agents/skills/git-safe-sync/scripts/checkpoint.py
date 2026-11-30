#!/usr/bin/env python3
"""Back up ordinary Git worktrees and prove recovery in a separate directory.

No index/ref/worktree mutations in the source. Ignored files, submodule contents,
Git configuration, hooks, reflog-only objects and remote service state are excluded.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tarfile
import tempfile


def git(repo, *args):
    env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}
    return subprocess.check_output(["git", "-C", str(repo), *args], env=env,
                                   stderr=subprocess.PIPE)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def paths(data):
    return [os.fsdecode(item) for item in data.split(b"\0") if item]


def safe_path(root, name):
    parts = PurePosixPath(name).parts
    if not parts or name.startswith("/") or any(p in ("..", ".git") for p in parts):
        raise ValueError("Unsafe archive path: " + name)
    target = root.joinpath(*parts)
    for parent in target.parents:
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("Archive path crosses a symlink: " + name)
    return target


def fingerprint(root, names):
    result = {}
    for name in sorted(names):
        p = safe_path(root, name)
        if p.is_symlink():
            result[name] = {"symlink": os.readlink(p)}
        elif p.is_file():
            result[name] = {"sha256": digest(p), "executable": bool(p.stat().st_mode & 0o111)}
        elif not p.exists():
            result[name] = {"missing": True}
        else:
            raise ValueError("Unsupported file type: " + name)
    return result


def status(repo):
    return git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all")


def index_digest(repo):
    return hashlib.sha256(git(repo, "ls-files", "--stage", "-z")).hexdigest()


def restore(snapshot, destination):
    snapshot, destination = snapshot.resolve(), destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError("Recovery destination must not exist")
    meta = json.loads((snapshot / "manifest.json").read_text())
    if meta.get("schema") != 1:
        raise ValueError("Unsupported snapshot format")
    for name, expected in meta["artifacts"].items():
        if digest(safe_path(snapshot, name)) != expected:
            raise ValueError("Backup checksum mismatch: " + name)
    destination.parent.mkdir(parents=True, exist_ok=True)
    git(destination.parent, "init", "--quiet", str(destination))
    # Fetch only from this local bundle. Do not contact or configure origin.
    git(destination, "fetch", "--quiet", str(snapshot / "history.bundle"), "HEAD")
    git(destination, "checkout", "--quiet", "-b", "codex/recovered", meta["head"])
    for name, options in (("staged.patch", ["--index"]), ("unstaged.patch", [])):
        patch = snapshot / name
        if patch.stat().st_size:
            git(destination, "apply", "--binary", "--whitespace=nowarn", *options, str(patch))
    with tarfile.open(snapshot / "untracked.tar.gz", "r:gz") as archive:
        for member in archive:
            p = safe_path(destination, member.name)
            if p.exists() or p.is_symlink():
                raise ValueError("Archive would overwrite a tracked file: " + member.name)
            p.parent.mkdir(parents=True, exist_ok=True)
            if member.issym():
                p.symlink_to(member.linkname)
            elif member.isfile():
                with archive.extractfile(member) as source, p.open("xb") as target:
                    shutil.copyfileobj(source, target)
                p.chmod(member.mode & 0o777)
            else:
                raise ValueError("Unsupported archive member: " + member.name)
    if fingerprint(destination, meta["files"]) != meta["files"]:
        raise ValueError("Recovered file contents or executable modes differ")
    if index_digest(destination) != meta["index_sha256"]:
        raise ValueError("Recovered staging area differs")
    actual_untracked = paths(git(destination, "ls-files", "--others", "--exclude-standard", "-z"))
    if sorted(actual_untracked) != sorted(meta["untracked"]):
        raise ValueError("Recovered untracked file inventory differs (check ignore configuration)")
    return {"destination": str(destination), "files_verified": len(meta["files"]),
            "index_verified": True, "head": meta["head"]}


def create(repo, output, verify=True, exclude_untracked=()):
    repo = Path(os.fsdecode(git(repo, "rev-parse", "--show-toplevel")).strip()).resolve()
    output = output.absolute()
    common = Path(os.fsdecode(git(repo, "rev-parse", "--git-common-dir")).strip())
    if not common.is_absolute():
        common = repo / common
    for excluded in (repo, common.resolve()):
        if output.resolve().is_relative_to(excluded):
            raise ValueError("Store the backup outside both the worktree and Git directory")
    if output.exists() or output.is_symlink():
        raise ValueError("Backup destination already exists")
    if git(repo, "ls-files", "--unmerged"):
        raise ValueError("Resolve or separately preserve the unmerged index before checkpointing")
    entries = git(repo, "ls-files", "--stage", "-z")
    if any(entry.startswith(b"160000 ") for entry in entries.split(b"\0")):
        raise ValueError("Submodules require separate checkpoints; this helper will not omit them silently")
    if any(line[:1] == b"S" for line in git(repo, "ls-files", "-v").splitlines()):
        raise ValueError("Sparse/skip-worktree indexes need a separate recovery procedure")
    before_status, before_index = status(repo), index_digest(repo)
    tracked = paths(git(repo, "ls-files", "--cached", "-z"))
    exclusions = [str(PurePosixPath(name)) for name in exclude_untracked]
    for name in exclusions:
        safe_path(repo, name)
    untracked = [name for name in paths(git(repo, "ls-files", "--others", "--exclude-standard", "-z"))
                 if not any(name.rstrip("/") == x or name.startswith(x + "/") for x in exclusions)]
    names = set(tracked + untracked)
    before_files = fingerprint(repo, names)
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".checkpoint-", dir=output.parent) as scratch:
        stage = Path(scratch)
        stage.chmod(0o700)
        git(repo, "bundle", "create", str(stage / "history.bundle"), "--all", "HEAD")
        git(repo, "bundle", "verify", str(stage / "history.bundle"))
        for filename, extra in (("staged.patch", ["--cached", "HEAD"]), ("unstaged.patch", [])):
            (stage / filename).write_bytes(git(repo, "diff", "--binary", "--full-index",
                                                "--no-ext-diff", "--no-textconv", *extra))
        with tarfile.open(stage / "untracked.tar.gz", "w:gz", dereference=False) as archive:
            for name in untracked:
                archive.add(repo / name, arcname=name, recursive=False)
        meta = {"schema": 1, "repo": str(repo), "head": head,
                "branch": git(repo, "branch", "--show-current").decode().strip(),
                "status_base64": base64.b64encode(before_status).decode(),
                "index_sha256": before_index, "files": before_files, "untracked": untracked,
                "excluded": ["ignored files", "submodule contents", "Git config/hooks",
                             "reflog-only/unreachable objects", "remote service and hardware state",
                             *["untracked path: " + name for name in exclusions]],
                "artifacts": {name: digest(stage / name) for name in
                              ("history.bundle", "staged.patch", "unstaged.patch", "untracked.tar.gz")}}
        if (status(repo) != before_status or index_digest(repo) != before_index
                or fingerprint(repo, names) != before_files
                or git(repo, "rev-parse", "HEAD").decode().strip() != head):
            raise ValueError("Source changed during backup; retry when writers are idle")
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=True) + "\n")
        if verify:
            with tempfile.TemporaryDirectory(prefix=".recovery-check-", dir=output.parent) as trial:
                meta["recovery_test"] = restore(stage, Path(trial) / "restored")
                meta["recovery_test"].pop("destination")
            (stage / "manifest.json").write_text(json.dumps(meta, indent=2, ensure_ascii=True) + "\n")
        # TemporaryDirectory cleans only its own now-empty wrapper, never the destination.
        output.mkdir(mode=0o700)
        for artifact in stage.iterdir():
            artifact.rename(output / artifact.name)
    return {"snapshot": str(output), "files": len(names), "recovery_verified": verify,
            "excluded": meta["excluded"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    save = commands.add_parser("create")
    save.add_argument("--repo", type=Path, default=Path.cwd())
    save.add_argument("--output", type=Path, required=True)
    save.add_argument("--exclude-untracked", action="append", default=[],
                      help="Explicitly exclude an unrelated untracked path; recorded in manifest")
    recover = commands.add_parser("restore")
    recover.add_argument("--snapshot", type=Path, required=True)
    recover.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = (create(args.repo, args.output, exclude_untracked=args.exclude_untracked) if args.command == "create"
                  else restore(args.snapshot, args.destination))
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        detail = exc.stderr.decode(errors="replace") if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        parser.exit(1, detail + "\n")


if __name__ == "__main__":
    main()
