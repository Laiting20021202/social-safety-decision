"""Measure the local shelf height from nine archived chest depth frames, offline."""

import argparse
import json
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from plan import MODEL, require, sha


def measure(root, database):
    require(sha(root / "native.urdf") == MODEL, "Recording model changed")
    transform = np.array(
        json.loads((root / "mount.json").read_text())["base_from_chest"]
    )
    k = np.array(
        json.loads((root / "intrinsics.json").read_text())["camera1"]["K"]
    ).reshape(3, 3)
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        rows = db.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id=5 AND timestamp "
            "BETWEEN ? AND ? ORDER BY timestamp LIMIT 9",
            (1797670642100000000, 1797670642900000000),
        ).fetchall()
    finally:
        db.close()
    require(
        len(rows) == 9
        and all(
            len(d) == 614472
            and b"16UC1" in d[:72]
            and b"camera1_color_optical_frame" in d[:72]
            for _, d in rows
        ),
        "Different depth encoding",
    )
    depth = np.median(
        [np.frombuffer(d[72:], "<u2").reshape(480, 640) for _, d in rows], axis=0
    )
    uv = np.dstack([*np.indices(depth.shape)[::-1], np.ones_like(depth)])
    camera = uv @ np.linalg.inv(k).T * depth[:, :, None]
    x, y, z = (camera @ transform[:3, :3].T + transform[:3, 3] * 1000).reshape(-1, 3).T
    samples = z[
        (x >= 468) & (x <= 492) & (y >= -148) & (y <= -12) & (z > 280) & (z < 380)
    ]
    require(len(samples) >= 100, "Insufficient depth support")
    return {
        "frame": "openarm_body_link0",
        "motion_authorized": False,
        "recording": root.name,
        "urdf_sha256": MODEL,
        "mount_sha256": sha(root / "mount.json"),
        "timestamps_ns": [t for t, _ in rows],
        "roi_mm": [[468, -148, 280], [492, -12, 380]],
        "count": len(samples),
        "z_p05_p50_p95_mm": np.percentile(samples, [5, 50, 95]).round(2).tolist(),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument(
        "--recording",
        type=Path,
        default=Path.home() / ".local/state/laiting-seven/20261219-165618-024267",
    )
    args = cli.parse_args()
    bag = args.recording / "bag/bag_0.db3"
    with tempfile.TemporaryDirectory() as temp:
        if not bag.is_file():
            archive = bag.with_suffix(".db3.zst")
            bag = Path(temp) / bag.name
            subprocess.run(["zstd", "-dq", archive, "-o", bag], check=True)
        report = measure(args.recording, bag)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
