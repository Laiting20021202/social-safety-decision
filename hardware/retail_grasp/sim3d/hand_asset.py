"""Convert the verified LibHand skeleton and skin to an Isaac pose archive."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def convert(source, implementation, output):
    sys.path.insert(0, str(implementation))
    import fetch_libhand_asset as libhand

    mesh = ET.parse(source / "hand.mesh.xml").getroot()
    skeleton = source / "hand.skeleton.xml"
    vb = next(
        b
        for b in mesh.findall("./sharedgeometry/vertexbuffer")
        if b.attrib.get("positions") == "true"
    )

    def attribute(name):
        return np.array([[float(v.find(name).attrib[k]) for k in "xyz"] for v in vb])

    points, normals = attribute("position"), attribute("normal")
    bones = {
        int(b.attrib["id"]): b.attrib["name"]
        for b in ET.parse(skeleton).findall("./bones/bone")
    }
    assignments = {}
    for row in mesh.findall("./boneassignments/vertexboneassignment"):
        i, j, weight = (
            int(row.attrib["vertexindex"]),
            int(row.attrib["boneindex"]),
            float(row.attrib["weight"]),
        )
        if i not in assignments or weight > assignments[i][1]:
            assignments[i] = (j, weight)
    dominant = np.asarray([assignments.get(i, (-1, 0))[0] for i in range(len(points))])
    weights = np.array([1.0, 0.93, 0.82, 0.73, 0.55])
    spread = dict(libhand.SPREAD_POSE)
    poses = []
    rotations = []
    colliders = []
    angles = []
    for flex in np.linspace(0, 1, 9):
        libhand.SPREAD_POSE = dict(spread)
        for finger, w in enumerate(weights, 1):
            for joint, bend in enumerate((0.54, 0.94, 0.48), 1):
                name = f"finger{finger}joint{joint}"
                delta = np.asarray(spread.get(name, (0.0, 0.0, 0.0)))
                delta[0] += w * bend * flex
                libhand.SPREAD_POSE[name] = tuple(delta)
        p, n = libhand._spread_vertices(mesh, skeleton, points, normals)
        v = p * 0.052
        poses.append(v.astype("f4"))
        rotations.append(n.astype("f4"))
        row = []
        for j, name in bones.items():
            if "finger" not in name and name != "carpals":
                continue
            sample = v[dominant == j]
            if len(sample) < 8:
                continue
            center = np.median(sample, axis=0)
            _, _, axes = np.linalg.svd(sample - center, full_matrices=False)
            main = axes[0]
            if main[0] > 0:
                main = -main
            span = (sample - center) @ main
            radius = float(
                np.quantile(
                    np.linalg.norm(sample - center - span[:, None] * main, axis=1), 0.97
                )
            )
            ends = np.quantile(span, [0.03, 0.97])
            row.append(
                [
                    *(center + main * np.mean(ends)),
                    *main,
                    max(0.007, radius),
                    max(0.006, float(np.diff(ends)[0]) - radius),
                ]
            )
        colliders.append(row)
        angles.append(
            [
                list(libhand.SPREAD_POSE.get(f"finger{f}joint{j}", (0, 0, 0)))
                for f in range(1, 6)
                for j in range(1, 4)
            ]
        )
    np.savez_compressed(
        output, positions=poses, normals=rotations, colliders=colliders, angles=angles
    )


if __name__ == "__main__":
    convert(*map(Path, sys.argv[1:]))
