"""Join carried and stationary coverage strictly at the same map update."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from predict import PRIMARY

KEY = ["attempt", "time_ns", "method"]
METRICS = ["coverage", "new_support", "both25", "both50", "both75", "minimum"]


def match(fixed, moving):
    source = moving[moving.threshold_mm.eq(75)]
    df = source.merge(fixed[KEY + ["block", "coverage"]], on=KEY, how="left", validate="one_to_one")
    assert df[["coverage", "new_support"]].notna().all().all()
    assert set(df.method) == set(PRIMARY)
    assert df.groupby(KEY[:2]).size().eq(4).all()
    assert df.groupby(KEY[:2]).block.nunique().eq(1).all()
    df["minimum"] = df[["coverage", "new_support"]].min(axis=1)
    for level in [25, 50, 75]:
        df[f"both{level}"] = df.minimum.ge(level / 100).astype(int)
    return df


def summarize(analysis):
    df = match(pd.read_csv(analysis / "exposures.csv"), pd.read_csv(analysis / "motion_pairs.csv"))
    assert len(df) == 4 * 4195 and df.attempt.nunique() == 74
    entries, results, contrasts = [], [], []
    for label, rows in [("all", df), ("strong", df[df.block.eq("strong")])]:
        per = rows.groupby(["attempt", "method"])[METRICS].mean()
        per["updates"] = rows.groupby(["attempt", "method"]).size()
        entries.append(per.reset_index().assign(stratum=label))
        for key in PRIMARY:
            values = per.xs(key, level="method")
            method = rows[rows.method.eq(key)]
            results.append(
                {
                    "stratum": label,
                    "method": key,
                    "visits": len(values),
                    "updates": len(method),
                    "both50_count": method.both50.sum(),
                    **values[METRICS].mean().to_dict(),
                }
            )
        for metric in METRICS:
            matrix = per[metric].unstack()
            for key in PRIMARY[:-1]:
                d = (matrix.temporal - matrix[key]).values
                rng = np.random.default_rng(20261216)
                low, high = np.quantile(rng.choice(d, (10000, len(d))).mean(axis=1), [0.025, 0.975])
                contrasts.append(
                    {
                        "stratum": label,
                        "metric": metric,
                        "baseline": key,
                        "visits": len(d),
                        "delta": d.mean(),
                        "lower": low,
                        "upper": high,
                        "higher": (d > 1e-12).sum(),
                        "same": (abs(d) <= 1e-12).sum(),
                        "lower_count": (d < -1e-12).sum(),
                    }
                )
    res = pd.DataFrame(results)
    targets = res[res.stratum.eq("all")].set_index("method")[["coverage", "new_support"]]
    matrix = df.pivot(
        index=["attempt", "time_ns", "past_ns"], columns="method", values=targets.columns
    )
    distances = (matrix - targets.T.stack().loc[matrix.columns].to_numpy()).abs().sum(axis=1)
    best = matrix.loc[[distances.idxmin()]].reset_index()
    best.columns = ["_".join(k for k in col if k) for col in best.columns]
    for name, table in [
        ("summary", res),
        ("paired", pd.DataFrame(contrasts)),
        ("visits", pd.concat(entries)),
        ("updates", df),
        ("example", best),
    ]:
        table.to_csv(analysis / f"joint_{name}.csv", index=False, float_format="%.12g")
    print(res.round(5).to_string(index=False))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]) / "analysis")
