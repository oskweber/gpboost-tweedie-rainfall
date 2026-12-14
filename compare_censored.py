"""Compare the censored GP with the nine models of the main gauge runs.

The censored GP was run after the main runs, with the square-root Gaussian GP as a check, into
results/censored/ (same folders as the main runs). Each model draws from its own random stream, so
the two runs share holdouts, gauges and seeds, and the square-root Gaussian GP of both runs must agree.
Writes results/censored/comparison_settings.csv (scores per setting and the leaders among all ten
models) and results/censored/comparison_paired.csv (95 % date-level bootstrap intervals of paired
differences, as in benchmark.summarize).

The simulation run in results/censored/simulation repeats the square-root Gaussian GP, the Tweedie GP
and Tweedie GPBoost, which must agree with results/simulation. Writes
results/censored/comparison_simulation.csv: per cell, the calibration error and CRPS of these models
and the censored GP, and the verdict of Tweedie GPBoost against the best of all nine alternatives.

Usage: python compare_censored.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import benchmark as bm

ROOT = Path(__file__).resolve().parent
RUNS = {  # covariates: main runs, each mirrored under results/censored/
    "none": ["pooled/main", "radar_panels/base", "radar_panels/germany/base"],
    "radar": ["radar_panels/radar", "radar_panels/germany/radar"],
}
PAIRS = [("Tweedie GPBoost", "Censored GP"), ("Tweedie GP", "Censored GP"), ("Censored GP", "Sqrt Gaussian GP")]
METRICS = ["crps", "brier", "brier_1mm", "mae"]


def read(folders, name, censored):
    base = ROOT / "results" / ("censored" if censored else "")
    return pd.concat([pd.read_csv(base / folder / name) for folder in folders], ignore_index=True)


def main():
    settings, paired = [], []
    for covariates, folders in RUNS.items():
        main_summary, new_summary = read(folders, "summary.csv", False), read(folders, "summary.csv", True)
        main_days, new_days = read(folders, "daily_scores.csv", False), read(folders, "daily_scores.csv", True)
        check = main_summary.merge(new_summary, on=["dataset", "scenario", "model"], suffixes=("", "_new"))
        gap = (check.crps - check.crps_new).abs().max()
        if gap > 1e-6:
            raise SystemExit(f"square-root Gaussian GP differs between the runs ({gap:g})")
        summary = pd.concat([main_summary, new_summary[new_summary.model.eq("Censored GP")]], ignore_index=True)
        days = pd.concat([main_days, new_days[new_days.model.eq("Censored GP")]], ignore_index=True)
        for (dataset, scenario), frame in summary.groupby(["dataset", "scenario"]):
            row = {"covariates": covariates, "dataset": dataset, "scenario": scenario}
            for metric in ("crps", "brier", "brier_1mm", "zero_ece"):
                scores = frame.set_index("model")[metric]
                row[f"leader_{metric}"] = scores.idxmin()
                row[f"leader_{metric}_without_censored"] = scores.drop("Censored GP").idxmin()
                for model in ("IDW", "Sqrt Gaussian GP", "Censored GP", "Tweedie GP", "Tweedie GPBoost"):
                    row[f"{metric}|{model}"] = scores[model]
            settings.append(row)
        for (dataset, scenario), frame in days.groupby(["dataset", "scenario"]):
            for metric in METRICS:
                pivot = frame.pivot(index="date", columns="model", values=metric)
                for focal, baseline in PAIRS:
                    diff = (pivot[focal] - pivot[baseline]).dropna().to_numpy()
                    lower = upper = np.nan
                    if len(diff) > 1:
                        rng = np.random.default_rng(bm.seed(f"{dataset}|{scenario}|{metric}|{focal}|{baseline}"))
                        average = rng.choice(diff, size=(4000, len(diff)), replace=True).mean(axis=1)
                        lower, upper = np.quantile(average, [0.025, 0.975])
                    paired.append((covariates, dataset, scenario, metric, focal, baseline, len(diff),
                                   diff.mean(), pivot[baseline].mean(), lower, upper))
    folder = ROOT / "results" / "censored"
    pd.DataFrame(settings).to_csv(folder / "comparison_settings.csv", index=False, float_format="%.7g")
    paired = pd.DataFrame(paired, columns=["covariates", "dataset", "scenario", "metric", "model", "baseline",
                                           "days", "difference", "baseline_mean", "lower_95", "upper_95"])
    paired["relative_difference"] = paired.difference / paired.baseline_mean
    paired.to_csv(folder / "comparison_paired.csv", index=False, float_format="%.7g")
    simulation(folder)


def simulation(folder):
    old = pd.read_csv(ROOT / "results" / "simulation" / "summary.csv")
    new = pd.read_csv(folder / "simulation" / "summary.csv")
    check = old.merge(new, on=["cell", "model"], suffixes=("", "_new"))
    gap = (check.crps - check.crps_new).abs().max()
    if gap > 1e-5 or len(check) != 3 * old.cell.nunique():
        raise SystemExit(f"simulation reruns differ from results/simulation ({gap:g})")
    verdict = pd.read_csv(ROOT / "results" / "simulation" / "verdict.csv")
    paired = pd.read_csv(folder / "simulation" / "paired.csv").query("metric == 'crps'")
    summary = pd.concat([old, new[new.model.eq("Censored GP")]], ignore_index=True)
    crps = summary.pivot(index="cell", columns="model", values="crps")
    ece = summary.pivot(index="cell", columns="model", values="zero_ece")
    brier = summary.pivot(index="cell", columns="model", values="brier")
    out = verdict[["cell", "family", "dry_target", "signal_share", "signal_shape", "n_train", "skew",
                   "covariate_range_km", "designs", "best_alternative", "outcome"]].set_index("cell")
    for model in ("Sqrt Gaussian GP", "Censored GP", "Tweedie GP", "Tweedie GPBoost"):
        out[f"crps|{model}"] = crps[model]
        out[f"zero_ece|{model}"] = ece[model]
        out[f"brier|{model}"] = brier[model]
    out["best_alternative_with_censored"] = crps.drop(columns="Tweedie GPBoost").idxmin(axis=1)
    censored = paired[paired.baseline.eq("Censored GP")].set_index("cell")
    out["relative_difference_censored"] = censored.relative_difference
    out["outcome_censored"] = pd.Series(np.select(
        [censored.upper_95 < 0, censored.lower_95 > 0], ["Tweedie GPBoost better", "Tweedie GPBoost worse"],
        "no clear difference"), index=censored.index)
    # The verdict changes only where the censored GP becomes the best alternative.
    out["outcome_with_censored"] = out.outcome.where(out.best_alternative_with_censored.ne("Censored GP"),
                                                     out.outcome_censored)
    out.reset_index().to_csv(folder / "comparison_simulation.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
