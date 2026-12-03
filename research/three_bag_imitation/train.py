"""Fit an arc-length movement primitive on whole, complete three-bag demonstrations."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

from calibration import fit_left
from policy import ARM, FINGER, TIP, Arm, basis


def json_save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def episode(folder):
    meta = json.loads((folder / "session.json").read_text())
    if (
        meta.get("status"),
        meta.get("recording_layout"),
        meta.get("completed_bags"),
    ) != ("complete", "continuous_three_bags", 3):
        raise ValueError(
            f"Expected a completed continuous three-bag episode in {folder}"
        )
    if (
        meta["joint_names"][:8] != ARM + [FINGER]
        or meta["pose_reference"] != "openarm_body_link0"
    ):
        raise ValueError(
            "Joint order or pose convention differs from the trained model"
        )
    rows = [json.loads(s) for s in (folder / "frames.jsonl").read_text().splitlines()]
    if len(rows) != meta["frames"]:
        raise ValueError(f"Incomplete frame index in {folder}")
    for r in rows:
        for v in ["chest", "left"]:
            if not all((folder / p).is_file() for p in r["views"][v].values()):
                raise ValueError(f"RGB-D payload missing at {folder.name}/{r['frame']}")
    q = np.array([r["q"] for r in rows])
    xyz = np.array([r["links_in_base"][TIP][:3] for r in rows])
    t = np.array([r["stamps"]["joint_ns"] for r in rows], dtype="int64")
    t = (t - t[0]) * 1e-9
    flags = median_filter(q[:, 7], size=3) < 0.011
    transfers = []
    for closed, group in itertools.groupby(range(len(rows)), key=lambda n: flags[n]):
        ix = list(group)
        a, b = ix[0], ix[-1]
        if closed and t[b] - t[a] > 1 and xyz[b, 0] - xyz[a, 0] > 0.12:
            transfers.append((a, b))
    if len(transfers) != 3:
        raise ValueError(
            f"{folder.name} has {len(transfers)} unambiguous closed-jaw transports; inspect before training"
        )
    return dict(
        name=folder.name, folder=folder, q=q, xyz=xyz, t=t, rows=rows, events=transfers
    )


def segment(e, i, j, count=101):
    q = e["q"][i : j + 1, :8]
    p = e["xyz"][i : j + 1]
    # Encoder jitter and idle frames should not dominate alignment.
    qs = median_filter(q, size=(3, 1))
    ds = np.linalg.norm(np.diff(p, axis=0), axis=1) + 0.018 * np.linalg.norm(
        np.diff(qs[:, :7], axis=0), axis=1
    )
    s = np.r_[0, np.cumsum(np.maximum(ds, 1e-9))]
    s /= s[-1]
    return np.column_stack([np.interp(np.linspace(0, 1, count), s, qv) for qv in qs.T])


def series(e):
    pairs = e["events"]
    return [
        [segment(e, a, b) for a, b in pairs],
        [segment(e, b, c) for (_, b), (c, _) in zip(pairs, pairs[1:])],
    ]


def surface(e, T):
    # Empty display samples before the first transfer. Board above, foam deck below.
    r = e["rows"][max(0, e["events"][0][0] - 40)]
    cam = json.loads((e["folder"] / "camera.json").read_text())["chest"]
    d = cv2.imread(
        str(e["folder"] / r["views"]["chest"]["depth"]), cv2.IMREAD_UNCHANGED
    )
    if d is None or d.dtype != np.uint16:
        raise ValueError("Expected 16-bit aligned depth")
    k = np.array(cam["k"]).reshape(3, 3)
    yy, xx = np.indices(d.shape)
    z = d.astype(float) * 0.001
    cloud = (
        np.stack(
            [(xx - k[0, 2]) * z / k[0, 0], (yy - k[1, 2]) * z / k[1, 1], z], axis=-1
        )
        @ T[:3, :3].T
        + T[:3, 3]
    )
    values = []
    for mask, coord in [
        ((xx > 230) & (xx < 505) & (yy > 110) & (yy < 180), 0),
        ((xx > 310) & (xx < 520) & (yy > 244) & (yy < 355), 2),
    ]:
        v = cloud[(z > 0.15) & (z < 0.9) & mask, coord]
        if len(v) < 80:
            raise ValueError("Insufficient valid depth on the fixture")
        values.append(float(np.median(v)))
    return values


def train(folders, out, survey):
    if len(folders) < 3 or len(set(p.resolve() for p in folders)) != len(folders):
        raise ValueError(
            "Require distinct whole sessions for training and a reserved final session"
        )
    episodes = [episode(p) for p in folders]
    trainset, test = episodes[:-1], episodes[-1]
    hashes = [
        hashlib.sha256((p / "robot.urdf").read_bytes()).hexdigest() for p in folders
    ]
    if len(set(hashes)) != 1:
        raise ValueError("Recorded robot URDF differs between demonstrations")
    out.mkdir(exist_ok=True, parents=True)
    centres = np.linspace(0, 1, 17)
    design = basis(np.linspace(0, 1, 101), centres)
    curves = [series(e) for e in trainset]
    weights = []
    for k in range(2):
        X = np.vstack([design for cs in curves for _ in cs[k]])
        Y = np.vstack([p for cs in curves for p in cs[k]])
        weights.append(np.linalg.solve(X.T @ X + 1e-4 * np.eye(len(centres)), X.T @ Y))
    model = out / "three-bag-bc.npz"
    np.savez_compressed(
        model,
        format=1,
        centres=centres,
        weights=weights,
        joint_names=ARM + [FINGER],
        start_q=np.median([e["q"][0, :7] for e in trainset], axis=0),
        left_q=np.median([e["q"][0, 8:] for e in trainset], axis=0),
    )
    arm = Arm(folders[0] / "robot.urdf")
    errors = {}
    for k, (name, held) in enumerate(zip(["carry", "return"], series(test))):
        model_q = design @ weights[k]

        def metric(paths):
            errs = [
                np.array(
                    [
                        np.linalg.norm(arm.fk(a)[:3, 3] - arm.fk(b)[:3, 3])
                        for a, b in zip(pred, truth)
                    ]
                )
                for pred, truth in zip(paths, held)
            ]
            return round(1000 * np.sqrt(np.mean(np.square(errs))), 2)

        u = np.linspace(0, 1, 101)[:, None]
        lines = [(1 - u) * truth[0] + u * truth[-1] for truth in held]
        conditioned = [
            model_q + (1 - u) * (truth[0] - model_q[0]) + u * (truth[-1] - model_q[-1])
            for truth in held
        ]
        errors[name] = dict(
            unconditioned_tcp_rmse_mm=metric([model_q] * len(held)),
            endpoint_conditioned_tcp_rmse_mm=metric(conditioned),
            endpoint_linear_baseline_tcp_rmse_mm=metric(lines),
        )
    T = np.array(json.loads(survey.read_text())["base_from_camera"])
    planes = np.array([surface(e, T) for e in trainset])

    def record(e):
        return dict(
            session=e["name"],
            frames=len(e["q"]),
            duration_s=round(float(e["t"][-1]), 2),
            transfer_frames=e["events"],
            pickup_tip_m=e["xyz"][[i for i, _ in e["events"]]].round(5).tolist(),
            release_tip_m=e["xyz"][[j for _, j in e["events"]]].round(5).tolist(),
            frame_index_sha256=hashlib.sha256(
                (e["folder"] / "frames.jsonl").read_bytes()
            ).hexdigest(),
        )

    json_save(
        out / "training.json",
        dict(
            train=[record(e) for e in trainset],
            holdout=record(test),
            metrics=errors,
            urdf_sha256=hashes[0],
            weight_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
            split="Whole sessions. Holdout is never used in fitting weights or scene geometry.",
            conditional_metric="Endpoint-conditioned errors use the held-out endpoints, and measure shape only.",
        ),
    )
    json_save(
        out / "fixture.json",
        dict(
            board_x_m=float(np.median(planes[:, 0])),
            deck_z_m=float(np.median(planes[:, 1])),
            train_session_plane_m=planes.round(5).tolist(),
            chest_base_from_optical=T.tolist(),
            pickup_center_m=np.median(
                [e["xyz"][i] for e in trainset for i, _ in e["events"]], axis=0
            ).tolist(),
            release_centres_m=np.median(
                [e["xyz"][[j for _, j in e["events"]]] for e in trainset], axis=0
            ).tolist(),
            left_mount="external fixed",
            **fit_left(trainset, T),
            source_pose="long edge down, face nearly vertical",
            placement_pose="standing on short bottom edge",
        ),
    )
    print(json.dumps(errors))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("sessions", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--survey", type=Path, required=True)
    a = p.parse_args()
    train(a.sessions, a.out, a.survey)
