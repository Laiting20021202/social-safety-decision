"""Read-only comparison of serialized RViz inputs on archived exposures."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "single"), str(ROOT)]

from active.metric import SelfFilter, World
from geometry import decode
from live_view import display_map
from map_viewer import capture_surface, cloud
from sim3d.hand_scene import HandScene, background, paired_surface


def wire(surface):
    # CDR padding is unspecified. Hash every declared field and the raw payload.
    msg = cloud(*surface)
    fields = [(f.name, f.offset, f.datatype, f.count) for f in msg.fields]
    header = (msg.header.frame_id, msg.header.stamp.sec, msg.header.stamp.nanosec,
              msg.height, msg.width, fields, msg.is_bigendian, msg.point_step,
              msg.row_step, msg.is_dense)
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode())
    digest.update(bytes(msg.data))
    return digest.hexdigest()


def compare(folder, active):
    pose = json.loads((active / "request.json").read_text())["chest"]["base_from_chest"]
    reference = capture_surface(active, pose)
    with np.load(active / "data.npz") as record:
        bgr, z, K = decode(record, "camera1", paired="fixed_left_stamps" in record)
    adapted = background(dict(rgb=bgr[:, :, ::-1], depth=z, K=K, pose=np.asarray(pose)))
    if not len(reference[0]) or wire(reference) != wire(adapted):
        raise ValueError("RGB-D reference mismatch")

    viewer = HandScene(folder)
    model = SelfFilter.load(
        (folder / "model/native.urdf").read_text(),
        os.environ["OPENARM_DESCRIPTION_ROOT"],
    )
    world = World(json.loads((folder / "reference.json").read_text()), model)
    with np.load(folder / "anchor.npz") as anchor:
        initial = len(background(anchor)[0])
    rows = []
    for path in sorted(
        folder.glob("sample-*-map.json"), key=lambda p: int(p.name.split("-")[1])
    ):
        seq = int(path.name.split("-")[1])
        actual = viewer.read(seq)
        with np.load(folder / f"sample-{seq:03d}.npz") as sample:
            expected = display_map(
                json.loads(path.read_text()),
                int(sample["camera_stamps_ns"][0]),
                None,
                sample["q"],
                model,
                world,
            )
            if wire(expected["surface"]) != wire(actual["surface"]):
                raise ValueError(f"Chest surface mismatch at {seq}")
            shown, objects = paired_surface(
                folder / f"sample-{seq:03d}-rgbd.npz",
                sample,
                actual["surface"],
                actual.get("objects", []),
            )
        rows.append(
            dict(
                seq=seq,
                registered=bool(actual.get("metric")),
                surface=len(actual["surface"][0]),
                cloud_sha256=wire(actual["surface"]),
                shown=len(shown[0]),
                objects=[
                    [int(cls), int(t), np.round(size, 3).tolist()]
                    for cls, t, _, size in objects
                ],
            )
        )
    if not any(row["registered"] for row in rows):
        raise ValueError("No registered chest surface was compared")
    return dict(
        physical_reference=len(reference[0]),
        sim_reference=initial,
        matched=len(rows),
        registered=sum(row["registered"] for row in rows),
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("active", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.folder, args.active), indent=2))
