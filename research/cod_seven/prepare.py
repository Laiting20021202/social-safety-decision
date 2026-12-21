"""Create a separate local copy from the tested bottle program. No remote access."""

import argparse
import json
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN_SHA = "5be8522c9cb10e4daddb2504dc95660d0bb3e59bb4387cc1ed994e7366cb50e0"


def check(condition, why):
    if not condition:
        raise ValueError(why)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stage(seven, source, destination):
    seven, destination = seven.resolve(), destination.absolute()
    check(
        not destination.exists() and not destination.is_symlink(),
        "Destination must be new",
    )
    check(seven not in destination.resolve().parents, "Keep the water program intact")
    data = source.read_bytes()
    check(sha256(data).hexdigest() == PLAN_SHA, "This route has not been validated")
    plan = json.loads(data)
    expected = json.loads((HERE / "sources.json").read_text())
    for name, key in expected.items():
        check(digest(seven / name) == key, "Changed seven-step input " + name)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        new = Path(temp) / "profile"
        shutil.copytree(
            seven,
            new,
            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".git"),
        )
        subprocess.run(
            [
                "patch",
                "--batch",
                "--forward",
                "-p1",
                "--fuzz=0",
                "-i",
                HERE / "profile.patch",
            ],
            cwd=new,
            check=True,
        )
        segments = new / "robot/cod_segments.json"
        segments.write_text(
            json.dumps(plan["segments"], separators=(",", ":"), allow_nan=False)
        )
        motion = new / "robot/cod_motion.py"
        motion.write_text(
            (HERE / motion.name).read_text().replace("SEGMENT_DIGEST", digest(segments))
        )
        (new / "cod_plan.json").write_bytes(data)
        check(digest(new / "site/native.urdf") == plan["urdf_sha256"], "Model changed")
        for name in expected:
            if name.endswith(".py"):
                compile((new / name).read_text(), name, "exec")
        compile(motion.read_text(), motion.name, "exec")
        files = [
            *expected,
            "robot/cod_motion.py",
            "robot/cod_segments.json",
            "cod_plan.json",
        ]
        manifest = {name: digest(new / name) for name in files}
        (new / "cod_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        shutil.copyfile(HERE / "FIELD.md", new / "README.md")
        shutil.copyfile(HERE / "field.html", new / "field.html")
        check(not destination.exists(), "Destination appeared during preparation")
        new.rename(destination)
    print(f"Local candidate only. No controller started. {destination}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("seven", "source", "destination"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    stage(args.seven, args.source, args.destination)
