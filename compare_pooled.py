"""Compare per-day kernel estimates with kernels pooled over the other dates."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS = {"main": "results", "unguarded": "results/unguarded",
        "power_1_3": "results/power_1_3", "power_1_7": "results/power_1_7"}
FOCAL = "Tweedie GPBoost"


def leaders(summary):
    best = summary.loc[summary.groupby(["dataset", "scenario"]).crps.idxmin()]
    return best.set_index(["dataset", "scenario"]).model


def main():
    rows, settings = [], []
    for run, before_dir in RUNS.items():
        before = pd.read_csv(ROOT / before_dir / "summary.csv")
        after = pd.read_csv(ROOT / "results/pooled" / run / "summary.csv")
        merged = before.merge(after, on=["dataset", "scenario", "model"], suffixes=("_per_day", "_pooled"))
        merged.insert(0, "run", run)
        rows.append(merged[["run", "dataset", "scenario", "model", "crps_per_day", "crps_pooled",
                            "rmse_per_day", "rmse_pooled", "brier_per_day", "brier_pooled"]])
        if run != "main":
            continue
        for label, summary, daily_dir in (("per_day", before, before_dir),
                                          ("pooled", after, "results/pooled/main")):
            rank = summary.assign(rank=summary.groupby(["dataset", "scenario"]).crps.rank())
            daily = pd.read_csv(ROOT / daily_dir / "daily_scores.csv")
            crps = daily.pivot_table(index=["dataset", "scenario", "date"], columns="model", values="crps")
            mse = daily.pivot_table(index=["dataset", "scenario", "date"], columns="model", values="mse")
            gap = (crps[FOCAL] - crps["Tweedie GP"]).groupby(level=[0, 1])
            paired = pd.read_csv(ROOT / ("results" if label == "per_day" else "results/pooled/main")
                                 / "paired_differences.csv").query("metric == 'crps'")
            frame = pd.DataFrame({
                "leader": leaders(summary),
                "focal_rank": rank[rank.model.eq(FOCAL)].set_index(["dataset", "scenario"])["rank"],
                "vs_tweedie_gp_mean": gap.mean(),
                "vs_tweedie_gp_median": gap.median(),
                "max_daily_mse_ratio_vs_sqrt_gp": (mse[FOCAL] / mse["Sqrt Gaussian GP"]).groupby(level=[0, 1]).max(),
                "paired_better": paired.groupby(["dataset", "scenario"]).upper_95.apply(lambda s: int((s < 0).sum())),
                "paired_worse": paired.groupby(["dataset", "scenario"]).lower_95.apply(lambda s: int((s > 0).sum())),
            })
            frame.columns = pd.MultiIndex.from_product([[label], frame.columns])
            settings.append(frame)
    out = ROOT / "results/pooled"
    pd.concat(rows).to_csv(out / "comparison_scores.csv", index=False, float_format="%.7g")
    pd.concat(settings, axis=1).to_csv(out / "comparison_settings.csv", float_format="%.7g")
    status = pd.concat({label: pd.read_csv(ROOT / path / "fit_status.csv").groupby(["model", "status"]).fits.sum()
                        for label, path in (("per_day", "results"), ("pooled", "results/pooled/main"))}, axis=1)
    status.fillna(0).astype(int).to_csv(out / "comparison_fit_status.csv")


if __name__ == "__main__":
    np.seterr(divide="ignore", invalid="ignore")
    main()
