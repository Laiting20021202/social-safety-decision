"""Summarize at the observation level, preserving control and attempt membership."""

import argparse
from pathlib import Path

import pandas as pd

METHODS = ("off", "on", "geometry", "features")


def read(base, kind):
    # A score file is produced only for an entered run. Preserve exact nanoseconds.
    files = sorted((base / "scores").glob(f"*-{kind}.csv"))
    frames = []
    for file in files:
        rows = pd.read_csv(file)
        rows["attempt"] = int(file.name[:3])
        frames.append(rows)
    all_rows = pd.concat(frames, ignore_index=True)
    assert not all_rows.duplicated(
        ["trial", "t", "mode"] + (["hand"] if kind == "hands" else [])
    ).any()
    all_rows.to_csv(base / f"analysis/{kind}.csv", index=False)
    return all_rows[all_rows.attempt >= 4]


def main(base):
    hands, scene, updates = [read(base, k) for k in ("hands", "scene", "updates")]
    dest = base / "analysis"
    for df in (hands, scene, updates):
        a = df[df["mode"] == "off"][["trial", "t"]].reset_index(drop=True)
        for m in METHODS:
            assert a.equals(df[df["mode"] == m][["trial", "t"]].reset_index(drop=True))
    summary = []

    def add(data, window, metric, values, unit="fraction"):
        if data.empty:
            return
        modes = {k: g for k, g in data.groupby("mode")}
        off = modes["off"]
        pairs = off[["trial", "t"]].drop_duplicates()
        row = dict(
            window=window,
            measure=metric,
            units=unit,
            visits=off.trial.nunique(),
            pairs=len(pairs),
            n=len(off),
        )
        for key in (*METHODS, "live", "carry450"):
            row[key] = values(modes[key]) if key in modes else None
        row["on_minus_off"] = row["on"] - row["off"]
        summary.append(row)

    for name, x in [
        ("verified_panel", scene[scene.blocked == 1]),
        ("dual_hidden", scene[scene.dual_hidden == 1]),
        ("all", scene),
        *((n, g[g.blocked == 1]) for n, g in scene.groupby("trial")),
    ]:
        for k in ("cover", "equal_count_cover", "semantic_iou", "off_surface", "near"):
            add(
                x,
                name,
                k,
                lambda d: d[k].mean(),
                "voxels" if k in ("off_surface", "near") else "fraction",
            )
        add(x, name, "half_face_supported", lambda d: (d.cover >= 0.5).mean())
        add(x, name, "near_fraction", lambda d: d.near.sum() / max(1, d.points.sum()))
    for name, x in [
        ("dual_hidden", hands[hands.dual_hidden == 1]),
        ("individual_hidden", hands[hands.category == "both_blocked"]),
        ("partly_visible", hands[hands.category.isin(["partial", "one_blocked_other_visible"])]),
        ("visible_no_panel_hit", hands[hands.category == "visible"]),
        ("all", hands),
        *hands.groupby("trial"),
    ]:
        for k in ("hit25", "any_hit", "mesh_iou", "mesh_recall", "box_iou"):
            add(x, name, k, lambda d: d[k].mean())
        add(x, name, "hits25", lambda d: int(d.hit25.sum()), "hands")
    for name, x in [
        ("all", updates),
        ("verified_panel", updates[updates.blocked == 1]),
        ("dual_hidden", updates[updates.dual_hidden == 1]),
    ]:
        add(x, name, "both_hands_localized", lambda d: int(d.both25.sum()), "updates")
        add(x, name, "unmatched_boxes", lambda d: int(d.unmatched.sum()), "boxes")
        add(
            x[x["mode"].isin(METHODS)],
            name,
            "fresh_sweep_hits",
            lambda d: int((d.shadow == "hit").sum()),
            "updates",
        )
    frame = pd.DataFrame(summary)
    frame.to_csv(dest / "comparison.csv", index=False, float_format="%.9f")
    # Also provide the individual paired changes and the complete shadow cross-tab.
    by = updates[updates["mode"].isin(["on", "off"])].pivot(
        index=["trial", "t"], columns="mode", values="shadow"
    )
    pd.crosstab(by.off, by.on).to_csv(dest / "shadow.csv")
    by.reset_index().to_csv(dest / "sweep_pairs.csv", index=False)
    print(
        frame[
            frame.window.isin(
                ["verified_panel", "dual_hidden", "partly_visible", "visible_no_panel_hit", "all"]
            )
            & frame.measure.isin(
                ["cover", "equal_count_cover", "near_fraction", "hits25", "fresh_sweep_hits"]
            )
        ][["window", "measure", "pairs", "n", "off", "on", "on_minus_off"]]
        .round(4)
        .to_string(index=False)
    )
    ratios = updates[(updates["mode"] == "on") & updates.exact_live_match.notna()]
    print(
        "Main worker boxes exactly reproduced", int(ratios.exact_live_match.sum()), "/", len(ratios)
    )
    per_run = []
    for trial, g in scene[scene["mode"] == "on"].groupby("trial"):
        tab = hands[(hands.trial == trial) & (hands["mode"] == "on")]
        chosen = updates[(updates.trial == trial) & (updates["mode"] == "on")]
        mask = g[g.dual_hidden == 1]
        rec = dict(
            trial=trial,
            pairs=len(g),
            detector_known=int(g.logged.sum()),
            blocked=int(g.blocked.sum()),
            dual_hidden=len(mask),
            positive_updates=int(((g.chest_2d + g.wrist_2d) > 0).sum()),
            both_visible_before=None,
            both_localized_before=None,
            first_box_after_ms=None,
        )
        if not mask.empty:
            start, end = mask.t.min(), mask.t.max()
            rec["both_visible_before"] = int(
                (tab[(tab.t < start) & (tab.category == "visible")].groupby("t").size() == 2).sum()
            )
            rec["both_localized_before"] = int(chosen[chosen.t < start].both25.sum())
            later = chosen[(chosen.t > end) & (chosen.matched25 > 0)]
            if not later.empty:
                rec["first_box_after_ms"] = (int(later.t.min()) - int(end)) / 1e6
        per_run.append(rec)
    pd.DataFrame(per_run).to_csv(dest / "windows.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base", type=Path)
    main(p.parse_args().base)
