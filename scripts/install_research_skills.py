#!/usr/bin/env python3
"""Check or install the project's pinned research and Isaac Sim skills."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".agents/skills"
LOCK = DEST / "skill-sources.lock.json"


def check_guide(directory, expected):
    guide = directory / "SKILL.md"
    if not guide.is_file() or hashlib.sha256(guide.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{directory.name} differs from its pinned guide. Review the existing files before replacing it.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="fetch missing skills with the Codex skill installer")
    args = parser.parse_args()
    sources = json.loads(LOCK.read_text())["research_skill_sources"]
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    installer = home / "skills/.system/skill-installer/scripts/install-skill-from-github.py"
    missing = []
    for source in sources:
        absent = []
        for name, digest in source["guides_sha256"].items():
            directory = DEST / name
            if os.path.lexists(directory):
                check_guide(directory, digest)
            else:
                absent.append(name)
        if absent:
            missing.append((source, absent))
    if missing and not args.install:
        print("Missing skills: " + ", ".join(name for _, names in missing for name in names), file=sys.stderr)
        return 1
    if missing and not installer.is_file():
        raise ValueError(f"Codex skill installer is unavailable at {installer}")
    if missing:
        # Verify all downloads before moving anything into the discoverable skills directory.
        with tempfile.TemporaryDirectory(prefix=".research-skill-install-", dir=DEST.parent) as tmp:
            stage = Path(tmp)
            for source, names in missing:
                subprocess.run([sys.executable, str(installer), "--repo", source["repository"], "--ref", source["commit"],
                                "--dest", str(stage), "--path", *("skills/" + n for n in names)], check=True)
                for name in names:
                    check_guide(stage / name, source["guides_sha256"][name])
            for source, names in missing:
                for name in names:
                    target = DEST / name
                    if target.exists():
                        check_guide(target, source["guides_sha256"][name])
                    else:
                        (stage / name).rename(target)
    total = sum(len(s["guides_sha256"]) for s in sources)
    print(f"Verified {total} pinned research and Isaac Sim skill guides.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
