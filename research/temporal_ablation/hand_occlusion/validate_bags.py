"""Check every SQLite split. Recover only verified data to a separate folder."""

import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from isaac_hand_evidence import decode_split, metadata


def digest(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def check(base, bag):
    report = []
    info = metadata(bag)
    recovery = base / "verified" / bag.parent.name / "bag"
    damaged = []
    with TemporaryDirectory(dir=base) as temp:
        decoded = Path(temp) / "decoded.db3"
        for path, split in zip(info["relative_file_paths"], info["files"], strict=True):
            z = bag / path
            assert path.removesuffix(".zstd") == split["path"].removesuffix(".zstd")
            valid = (
                subprocess.run(["zstd", "-qt", str(z)], stderr=subprocess.DEVNULL).returncode == 0
            )
            count = split["message_count"]
            decode_split(z, decoded, count)
            with closing(sqlite3.connect(f"{decoded.resolve().as_uri()}?mode=ro", uri=True)) as db:
                assert db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
                assert db.execute("SELECT count(*) FROM messages").fetchone()[0] == count
            sha = digest(decoded)
            report.append(
                dict(
                    trial=bag.parent.name,
                    file=z.name,
                    sha256=digest(z),
                    sqlite_sha256=sha,
                    messages=count,
                    original_zstd=valid,
                )
            )
            if not valid:
                recovery.mkdir(parents=True, exist_ok=True)
                out = recovery / z.name
                if not out.exists():
                    subprocess.run(["zstd", "-q", "-3", str(decoded), "-o", str(out)], check=True)
                subprocess.run(["zstd", "-qt", str(out)], check=True)
                decode_split(out, decoded, count)
                assert digest(decoded) == sha
                damaged.append(z.name)
        assert sum(r["messages"] for r in report) == info["message_count"]
        if damaged:
            for f in bag.iterdir():
                if f.name not in damaged and f.is_file():
                    target = recovery / f.name
                    if not target.exists():
                        shutil.copyfile(f, target)
                    assert digest(f) == digest(target)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    args = p.parse_args()
    for source in sorted((args.base / "audit").glob("[0-9]*.json")):
        info = json.loads(source.read_text())
        dest = args.base / "qa" / (info["name"] + "-bag.json")
        if not dest.exists():
            rows = check(args.base, args.base / "live" / info["name"] / "bag")
            assert {x["file"]: x["sha256"] for x in rows} == info["files"]
            dest.write_text(json.dumps(rows, indent=2) + "\n")
            print(
                info["name"],
                len(rows),
                "splits, rewrote",
                sum(not r["original_zstd"] for r in rows),
                "in the verified copy",
                flush=True,
            )
