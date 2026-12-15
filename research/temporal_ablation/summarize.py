"""Paired, trial-weighted summaries. All differences are ON minus OFF."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

MODES = ["off", "geometry", "features", "on"]
STATIC = [
    "front_recall",
    "support_precision",
    "support",
    "off_surface",
    "class_iou",
    "class_recall",
    "flicker",
    "current_coverage",
    "half_supported",
    "class_precision",
    "equal_count_coverage",
    "close_coverage",
    "candidate_tp_min",
    "candidate_tp_max",
    "candidate_fp_min",
    "candidate_fp_max",
    "candidate_iou_min",
    "candidate_iou_max",
]
HAND = ["box_return", "hand_hit", "hand_iou25", "hand_iou", "hand_mesh_iou", "hand_center_mm"]
SEED = 20261215


def load(folder, final):
    files = sorted((folder / "scores").glob("*.csv"))
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert not raw.duplicated(["attempt", "time_ns", "mode"]).any()
    assert raw.groupby(["attempt", "time_ns"]).size().eq(4).all()
    assert raw.groupby(["attempt", "time_ns"]).scene_current_points.nunique().max() == 1
    raw["half_supported"] = (raw.front_recall >= 0.5).astype(float)
    raw["box_return"] = (raw.box_count > 0).where(raw.box_count.notna()).astype(float)
    raw["visible"] = raw.visible_chest.fillna(0) + raw.visible_wrist.fillna(0) > 0
    raw["block"] = np.select(
        [raw.block_chest.ge(0.5), raw.block_chest.lt(0.1), raw.block_chest.notna()],
        ["strong", "low", "partial"],
        default="unmatched",
    )
    raw["current_coverage"] = (
        raw.front_recall.where(raw["mode"] == "off")
        .groupby([raw.attempt, raw.time_ns])
        .transform("max")
    )
    assert raw.joint_dt_ms.abs().max() <= 25
    assert raw.loc[raw.block_chest.notna(), "physics_dt_ms"].abs().max() <= 65
    raw = raw.loc[raw.warm == 0].copy()
    controls = pd.concat([pd.read_csv(f) for f in sorted((folder / "controls").glob("*.csv"))])
    keys = ["attempt", "time_ns", "mode"]
    if final:
        assert len(raw) == len(controls)
    matched = raw.merge(controls, on=keys, validate="1:1")
    if final:
        assert (
            len(raw) == len(matched)
            and (matched.close_coverage <= matched.front_recall + 1e-12).all()
        )
        assert (matched.equal_count_coverage <= matched.front_recall + 1e-12).all()
        assert (matched.candidate_iou_min <= matched.candidate_iou_max).all()
    return matched


def paired(values, rng):
    """One observation per visit, resampled together across the two conditions."""
    data = values.dropna(subset=["off", "on"])
    d = (data.on - data.off).to_numpy()
    assert np.isfinite(d).all()
    if not len(d):
        return {}
    ci = np.percentile(d[rng.integers(0, len(d), size=(10000, len(d)))].mean(1), [2.5, 97.5])
    counts = [int((d > 1e-12).sum()), int((abs(d) <= 1e-12).sum()), int((d < -1e-12).sum())]
    return dict(
        n_trials=len(data),
        **{k: data[k].mean() for k in MODES},
        delta=d.mean(),
        ci_low=ci[0],
        ci_high=ci[1],
        higher=counts[0],
        equal=counts[1],
        lower=counts[2],
    )


def summarize(df, cohort, seed=SEED):
    rng = np.random.default_rng(seed)
    summary, per_trial = [], []

    def part(key, sub, fields):
        if sub.empty:
            return
        index = ["attempt", "time_ns"]
        for field in fields:
            # A center error is only defined for returned boxes. The main
            # OFF/ON center comparison uses the exact same exposure pairs.
            table = sub.pivot(index=index, columns="mode", values=field)[MODES]
            table = table.dropna(subset=["off", "on"])
            if table.empty:
                continue
            if field in ("hand_center_mm", "class_precision", "support_precision"):
                table.loc[:, ["geometry", "features"]] = np.nan
            avg = table.groupby(level="attempt").mean()
            result = paired(avg, rng)
            summary.append(
                dict(cohort=cohort, subset=key, measure=field, n_pairs=len(table), **result)
            )
            for n, rec in avg.iterrows():
                per_trial.append(
                    dict(
                        cohort=cohort,
                        subset=key,
                        measure=field,
                        attempt=n,
                        n_pairs=len(table.loc[n]),
                        **rec.to_dict(),
                        delta=rec.on - rec.off,
                    )
                )

    part("all", df, STATIC)
    part("strong", df[df.block == "strong"], STATIC)
    part("low", df[df.block == "low"], STATIC)
    part("partial", df[df.block == "partial"], STATIC)
    part("visible", df[df.visible], HAND)
    part("visible_prompt", df[df.visible & (df.regions == 1)], HAND)
    part("both_eyes", df[(df.visible_chest > 0) & (df.visible_wrist > 0)], HAND)
    part("one_eye", df[(df.visible_chest > 0) ^ (df.visible_wrist > 0)], HAND)
    for side, sub in df.groupby("side"):
        part(side + "_visible", sub[sub.visible], HAND)
    for (side, condition, speed), sub in df.groupby(["side", "condition", "hand_speed"]):
        key = f"{side}_{condition}_{int(speed)}x"
        part(key, sub, ["front_recall", "class_iou", "off_surface"])
        part(key + "_visible", sub[sub.visible], ["hand_iou", "hand_hit", "hand_center_mm"])
    return pd.DataFrame(summary), pd.DataFrame(per_trial)


def audit(base, combined):
    flags = []
    for (cohort, n), grp in combined.groupby(["cohort", "attempt"]):
        path = base / ("dense" if cohort == "full" else ".") / "inputs" / f"{n:03d}" / "inputs.json"
        case = json.loads(path.read_text())
        first = grp[grp["mode"] == "off"]
        assert len(first) == sum(not x["warm"] for x in case["frames"])
        flags.append(
            dict(
                cohort=cohort,
                attempt=n,
                trial=case["trial"],
                side=case["side"],
                condition=case["condition"],
                speed=case["speed"],
                eligible=case["eligible"],
                aligned=case["aligned"],
                warm=sum(f["warm"] for f in case["frames"]),
                scored=len(first),
                visible=int(first.visible.sum()),
                strong=int((first.block == "strong").sum()),
                low=int((first.block == "low").sum()),
                no_match=int((first.block == "unmatched").sum()),
                max_joint_ms=first.joint_dt_ms.abs().max(),
            )
        )
    return pd.DataFrame(flags)


def build(base, final):
    main = load(base, final)
    formal = main[main.attempt < 100].copy()
    demo = main[main.attempt >= 100].copy()
    chunks = [("sampled", formal)]
    if len(demo):
        chunks.append(("demo", demo))
    if list((base / "dense/scores").glob("*.csv")):
        dense = load(base / "dense", final)
        chunks.insert(0, ("full", dense))
        # First and last enrolled visit in each of the eight original cells.
        order = dense.sort_values("attempt").drop_duplicates("attempt")
        groups = order.groupby(["side", "condition", "hand_speed"]).attempt
        early = pd.concat([groups.first(), groups.last()]).unique()
        if final:
            assert len(early) == 16
        chunks.append(("check16", dense[dense.attempt.isin(early)]))
        ids = ["attempt", "time_ns", "mode"]
        compare = dense.merge(formal[ids], on=ids, validate="1:1")
        if len(compare):
            chunks.append(("full_matched", compare))
    if final:
        assert (
            formal.attempt.nunique() == 80
            and demo.attempt.nunique() == 2
            and dense.attempt.nunique() == 80
        )
        assert len(formal) == 4 * 2480 and len(dense) == 4 * 9620 and len(demo) == 4 * 165
        assert len(compare) == len(formal[formal.attempt.isin(dense.attempt)])
        assert formal.groupby(["side", "condition", "hand_speed"]).attempt.nunique().eq(10).all()
    all_stats, all_trials, data = [], [], []
    for name, df in chunks:
        summary, trials = summarize(df, name)
        all_stats.append(summary)
        all_trials.append(trials)
        if name not in ("full_matched", "check16"):
            data.append(df.assign(cohort=name))
    out = base / ("analysis" if final else "preview")
    out.mkdir(exist_ok=True)
    evidence = pd.concat(data, ignore_index=True)
    audit(base, evidence).to_csv(out / "sampling.csv", index=False)
    evidence.to_csv(out / "exposures.csv", index=False)
    for filename, tables in [("contrasts", all_stats), ("trials", all_trials)]:
        df = pd.concat(tables, ignore_index=True)
        df.to_csv(out / f"{filename}.csv", index=False)
    print(out, "rows", len(evidence), "pairs", len(evidence) // 4)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    build(a.base, a.final)
