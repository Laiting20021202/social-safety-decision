"""Bind the subsequent active launch to this completed empty observation."""
import hashlib
import json
import sys
from pathlib import Path


def verified_mount(run, pointer):
    data = run / "active-data"
    poses = (data / "rgb-poses").resolve(strict=True)
    path = pointer.resolve(strict=True)
    meta = json.loads(path.read_text())
    captures = [Path(p).resolve(strict=True) for p in meta["captures"]]
    if (not pointer.is_symlink() or path.name != "mount.json"
            or meta["method"] != "rgb_fk_multiview_pnp" or meta["held_out"] != 2
            or len(set(captures)) < 6 or len(set(captures)) != len(captures)
            or any(c.parent != poses or not c.name.startswith("pose-") for c in captures)
            or hashlib.sha256((captures[0] / "data.npz").read_bytes()).hexdigest()
            != meta["anchor_sha256"]):
        raise ValueError("外參不屬於本輪共視資料，取消取放")
    if ((run / "host-exit").read_text().strip() != "0"
            or not (run / "after_native.json").is_file()
            or not (data / "survey-rgb").is_file()):
        raise ValueError("未確認本輪空手回程與控制器釋放")
    records = [json.loads(line) for line in (run / "nuc-events.log").read_text().splitlines()
               if line.startswith("{") and '"observer_complete"' in line]
    if (len(records) != 1 or records[0].get("event") != "observer_complete"
            or records[0].get("returned_to_rest") is not True
            or records[0].get("payload") != "empty" or records[0].get("grasps") != 0):
        raise ValueError("缺少本輪空手回程紀錄")
    return path


def cached_mount(pointer):
    # Pin a single resolved file and its original completed, empty survey.
    path = pointer.resolve(strict=True)
    first = Path(json.loads(path.read_text())["captures"][0]).resolve(strict=True)
    if verified_mount(first.parents[2], pointer) != path:
        raise ValueError("外參在驗證期間變更")
    return path


if __name__ == "__main__":
    try:
        pointer = Path.home() / ".local/state/openarm-readiness/survey-mount.json"
        print(cached_mount(pointer) if sys.argv[1] == "--cached" else verified_mount(Path(sys.argv[1]), pointer))
    except (OSError, KeyError, IndexError, ValueError, TypeError) as exc:
        raise SystemExit(f"本輪不啟動右臂取料。{exc}") from exc
