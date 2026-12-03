"""Before/after tables for the switch from a fixed Tweedie power (p = 1.5) to GPBoost's estimate.

Usage: python compare_power.py BEFORE_DIR, where BEFORE_DIR holds copies of the result folders from
the fixed-power version (for example a checkout of the previous commit). Writes results/estimated_power.
"""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "estimated_power"
RUNS = {"per-day": "results", "pooled": "results/pooled/main", "pooled unguarded": "results/pooled/unguarded",
        "per-day unguarded": "results/unguarded", "+ ERA5": "results/covariates/era5",
        "+ terrain": "results/covariates/terrain", "+ terrain + ERA5": "results/covariates/terrain_era5"}
FOCAL = ("Tweedie GPBoost", "Tweedie GP")
METRICS = ["crps", "brier", "brier_1mm", "brier_10mm", "zero_ece", "rmse"]


def leaders(summary):
    return summary.loc[summary.groupby(["dataset", "scenario"]).crps.idxmin()].set_index(["dataset", "scenario"]).model


def main(before_dir):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, settings = [], []
    for label, folder in RUNS.items():
        old_path, new_path = before_dir / folder / "summary.csv", ROOT / folder / "summary.csv"
        if not old_path.exists() or not new_path.exists():
            continue
        old, new = pd.read_csv(old_path), pd.read_csv(new_path)
        merged = old.merge(new, on=["dataset", "scenario", "model"], suffixes=("_fixed_p", "_estimated_p"))
        merged.insert(0, "run", label)
        rows.append(merged[["run", "dataset", "scenario", "model"]
                           + [f"{m}_{v}" for m in METRICS for v in ("fixed_p", "estimated_p")]])
        lead_old, lead_new = leaders(old), leaders(new)
        for key in lead_old.index:
            rank = {}
            for tag, frame in (("fixed_p", old), ("estimated_p", new)):
                part = frame[frame.dataset.eq(key[0]) & frame.scenario.eq(key[1])].sort_values("crps")
                rank[tag] = list(part.model).index("Tweedie GPBoost") + 1
            settings.append((label, *key, lead_old[key], lead_new[key], rank["fixed_p"], rank["estimated_p"]))
    scores = pd.concat(rows, ignore_index=True)
    scores.to_csv(OUT / "comparison_scores.csv", index=False, float_format="%.6g")
    table = pd.DataFrame(settings, columns=["run", "dataset", "scenario", "leader_fixed_p", "leader_estimated_p",
                                            "focal_rank_fixed_p", "focal_rank_estimated_p"])
    table.to_csv(OUT / "comparison_settings.csv", index=False)
    focal = scores[scores.model.isin(FOCAL)]
    change = focal.assign(crps_change=focal.crps_estimated_p / focal.crps_fixed_p - 1)
    change.groupby(["run", "model"]).crps_change.describe()[["mean", "min", "50%", "max"]].to_csv(
        OUT / "crps_change.csv", float_format="%.4f")
    wins = table.groupby("run")[["leader_fixed_p", "leader_estimated_p"]].agg(
        lambda s: int(s.eq("Tweedie GPBoost").sum()))
    wins.to_csv(OUT / "leads.csv")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
