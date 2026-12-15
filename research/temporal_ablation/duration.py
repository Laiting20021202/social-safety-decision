"""Convert repeated coverage observations into supported intervals per visit."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from summarize import MODES, SEED, paired


def measured_seconds(frames, gap_limit=1.0):
    x = frames.pivot(index="time_ns", columns="mode", values="front_recall")[MODES]
    heavy = frames[frames["mode"] == "off"].set_index("time_ns").loc[x.index, "block"].eq("strong")
    dt = np.diff(x.index.to_numpy(dtype=np.int64)) / 1e9
    both = heavy.to_numpy()[:-1] & heavy.to_numpy()[1:]
    valid = both & (dt <= gap_limit)
    if not valid.any():
        return None
    covered = x.to_numpy() >= 0.5
    ok = covered[1:] & covered[:-1] & valid[:, None]
    return dict(
        n_intervals=int(valid.sum()), blocked_s=dt[valid].sum(), **dict(zip(MODES, dt @ ok))
    )


def run(out):
    data = pd.read_csv(out / "exposures.csv")
    rows = []
    summary = []
    for cohort in ("full", "demo"):
        for trial, frames in data[data.cohort == cohort].groupby("attempt"):
            values = measured_seconds(frames)
            if values:
                rows.append(
                    dict(cohort=cohort, attempt=trial, **values, delta=values["on"] - values["off"])
                )
        subset = pd.DataFrame([r for r in rows if r["cohort"] == cohort])
        if len(subset):
            outcome = paired(subset[MODES], np.random.default_rng(SEED))
            summary.append(
                dict(
                    cohort=cohort,
                    mean_blocked_s=subset.blocked_s.mean(),
                    n_intervals=subset.n_intervals.sum(),
                    **outcome,
                )
            )
    pd.DataFrame(rows).to_csv(out / "seconds_by_visit.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "seconds.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("analysis", type=Path)
    run(p.parse_args().analysis)
