"""Forecast a left-only observation from a recorded RGB trial, never a live driver."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
import station
from geometry import at_exposure
from rgb_start import color, correspondences
from scene import printed_face, rgb_guard

from active.fixture import mock_shelf
from route import ARM


def request(folder):
    """A synthetic shelf is sufficient for isolated tests, never for real commands."""
    with np.load(folder / "data.npz", allow_pickle=False) as data:
        image, k = color(data, "camera1")
        stamp = int(data["camera1_stamps"][0])
        q = at_exposure(data["names"], data["before"], data["after"], stamp)
        if rgb_guard(data, "camera1")["hold"]:
            raise ValueError("Unstable chest RGB")
        _, hits = printed_face(image)
        # Wrist visibility is diagnostic only. Do not require overlap to plan a view.
        overlap = "unavailable"
        if "fixed_left_jpeg" in data:
            try:
                wrist, _ = color(data, "fixed_left")
                overlap = len(correspondences(image, wrist)[0])
            except (ValueError, cv2.error) as exc:
                overlap = str(exc)
    survey = station.ROOT / "hardware/hand_guided/chest-survey.json"
    return {
        "lift_only": True,
        "motion_authority": False,
        "synthetic_fixture": True,
        "scene": mock_shelf(),
        "joints": q,
        "rgb_only": True,
        "print_inliers": hits,
        "initial_overlap": overlap,
        "chest": {
            "base_from_chest": json.loads(survey.read_text())["base_from_camera"],
            "K": k.tolist(),
            "size": list(image.shape[:2]),
        },
    }


def check(req, plan):
    if (
        plan.get("motion_authority") is not False
        or plan.get("stages") != ["left_view", "observe_again"]
        or not plan.get("observation_after_lift_required")
        or "right_transfer" in plan
        or "assisted_pickup" in plan
    ):
        raise ValueError("Expected only a checked left observation and rescan")
    view = plan["left_view"]
    path = np.asarray(view.get("path", []), float)
    if (
        "hold" in view
        or path.ndim != 2
        or path.shape[1] != 7
        or len(path) < 2
        or not np.isfinite(path).all()
        or not np.allclose(
            path[0], [req["joints"][n] for n in ARM["left"]], atol=1e-6, rtol=0
        )
        or view.get("validated_samples", 0) < len(path)
    ):
        raise ValueError("No verified left-only path from the recorded pose")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument(
        "--obstacle",
        action="store_true",
        help="inject a 40 mm virtual box during mock motion",
    )
    args = parser.parse_args()
    os.umask(0o077)
    root = Path.home() / ".local/state/openarm-readiness"
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="rgb-left-", dir=root))
    print("離線左臂演練，模擬貨架，無實機驅動。", folder, flush=True)
    for name in ("native.urdf", "data.npz"):
        shutil.copyfile(args.capture / name, folder / name)
    req = request(folder)
    plan = station.plan(folder, req)
    plan["capture_sha256"] = station.digest(folder / "data.npz")
    plan["synthetic_fixture"] = True
    (folder / "plan.json").write_text(json.dumps(plan, allow_nan=False))
    view = plan["left_view"]
    print(
        "初始雙鏡匹配",
        req["initial_overlap"],
        "胸鏡印花內點",
        req["print_inliers"],
        flush=True,
    )
    print(
        "左臂",
        {k: v for k, v in view.items() if k not in ("hand_trace_m", "path")},
        flush=True,
    )
    check(req, plan)
    command = [station.HERE / "rehearse-left.sh", folder]
    if args.obstacle:
        command.append("--obstacle")
    logfile = folder / "left-mock.log"
    with logfile.open("w") as log:
        subprocess.run(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=120,
        )
    prefix = "LEFT_MOCK_STOP " if args.obstacle else "LEFT_MOCK_RESULT "
    rows = [
        line for line in logfile.read_text().splitlines() if line.startswith(prefix)
    ]
    if len(rows) != 1:
        raise ValueError("No confirmed controller result")
    print(rows[0])
    print("左臂模擬演練完成。未啟動實機。")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        subprocess.SubprocessError,
        cv2.error,
    ) as exc:
        raise SystemExit(f"離線演練未完成。{exc}") from exc
