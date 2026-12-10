"""Paired RGB and independent instance labels for the two-hand simulator study."""

import copy
import json
from pathlib import Path

from sim3d.visitor import Visitor


def second_hand(first):
    from pxr import Sdf, UsdGeom

    src, dst = "/World/VisitorHand", "/World/VisitorOtherHand"
    layer = first.stage.GetRootLayer()
    if not Sdf.CopySpec(layer, Sdf.Path(src), layer, Sdf.Path(dst)):
        raise RuntimeError("Could not duplicate the authored hand rig")
    second = copy.copy(first)
    second.camera_hand = UsdGeom.Xformable(
        first.stage.GetPrimAtPath(dst)
    ).GetOrderedXformOps()[0]
    second.mesh = UsdGeom.Mesh.Get(first.stage, dst + "/Skin")
    second.capsules = []
    for part, _, _ in first.capsules:
        path = str(part.GetPath()).replace(src, dst, 1)
        capsule = UsdGeom.Capsule.Get(first.stage, path)
        move, rotate = UsdGeom.Xformable(capsule).GetOrderedXformOps()
        second.capsules.append((capsule, move, rotate))
    return second


def labels(data, np):
    image = np.asarray(data["data"]).squeeze()
    if image.shape != (360, 640):
        raise ValueError(f"Invalid Isaac instance IDs: {image.shape}")
    output = np.zeros(image.shape, np.uint8)
    for identifier, prim in data["info"]["idToLabels"].items():
        prim = str(prim)
        if "/VisitorHand/Skin" in prim:
            output[image == int(identifier)] = 1
        elif "/VisitorOtherHand/Skin" in prim:
            output[image == int(identifier)] = 2
        elif "/Pouch1/Film" in prim:
            output[image == int(identifier)] = 3
    return output


def run(lab, world, seed):
    import omni.replicator.core as rep

    np = lab.np
    trial = lab.Trial(world, seed, False)
    out = Path(lab.args.out)
    audit = out / "audit"
    audit.mkdir()
    first = Visitor(trial, lab.HZ, out)
    second = second_hand(first)
    packet = trial.packets[0]
    cameras = (trial.chest, trial.side)
    sensors = []
    for camera in cameras:
        source = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
        source.attach([camera.get_render_product_path()])
        sensors.append(source)
    records = []
    rng = np.random.default_rng(seed)
    try:
        for episode in range(5):
            center = np.array([0.315, -0.135, trial.fixture["deck_z_m"] + 0.084])
            center += [rng.uniform(-0.016, 0.016), rng.uniform(-0.030, 0.030), 0]
            angle = rng.uniform(-14, 14)
            packet.asset.release_at(
                center, lab.Rotation.from_euler("z", angle, degrees=True)
            )
            packet.update_skin()
            y0 = (-0.24, -0.16, -0.10, -0.23, -0.19)[episode]
            for index in range(16):
                u = index / 15
                t = np.sin(np.pi * u) ** 2
                a = np.array(
                    [0.315 + 0.024 * u, 0.37 + (y0 - 0.37) * t, 0.300 + 0.04 * u]
                )
                b = np.array(
                    [0.267 + 0.010 * u, 0.38 + (-0.045 - 0.38) * t, 0.41 - 0.04 * u]
                )
                first.pose(a, float(0.75 * t))
                second.pose(
                    b if episode != 0 else np.array([0.3, 0.68, 0.4]), float(0.9 * t)
                )
                view = trial.read_cameras(settle_render=True)
                q = trial.robot.get_joint_positions()
                sequence = 16 * episode + index + 1
                stem = f"sample-{sequence:03d}"
                np.savez_compressed(
                    out / (stem + ".npz"),
                    rgb=view["chest_rgb"],
                    wrist_rgb=view["left_rgb"],
                    chest_K=view["chest_K"],
                    wrist_K=view["left_K"],
                    chest_pose=view["base_from_chest"],
                    wrist_pose=view["base_from_left"],
                    q=np.r_[
                        q[trial.li], q[trial.ri], q[trial.grip[0]], q[trial.lgrip[0]]
                    ],
                    camera_stamps_ns=np.full(2, 1_000_000_000 + sequence * 100_000_000),
                )
                mask = np.stack([labels(sensor.get_data(), np) for sensor in sensors])
                np.savez_compressed(
                    audit / (stem + ".npz"),
                    labels=mask,
                    depth_m=np.stack(
                        [view["chest_depth_m"], view["left_depth_m"]]
                    ).astype("f2"),
                    hand_centers=np.stack([a, b]),
                )
                records.append(
                    {
                        "seq": sequence,
                        "episode": episode,
                        "stage": "train" if episode < 3 else "test",
                        "pixels": [
                            [int((m == i).sum()) for i in (1, 2, 3)] for m in mask
                        ],
                    }
                )
        observed = np.asarray([r["pixels"] for r in records])
        report = {
            "physics_passed": bool((observed.max((0, 1)) > 100).all()),
            "purpose": "Stationary robot RGB perception dataset with independent instance supervision",
            "seed": seed,
            "samples": records,
        }
        (out / "summary.json").write_text(json.dumps(report, indent=2))
    finally:
        trial.close()
