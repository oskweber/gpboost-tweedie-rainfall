"""Date-level bootstrap intervals for the calibration error of P(Y = 0).

For the square-root Gaussian GP, the Tweedie GP and Tweedie GPBoost, reruns the first repeat of every
holdout setting of the five multi-day panels, without covariates and, on Arizona and southern Germany,
with radar, exactly as in the main runs (pooled kernels, estimated power, same seeds). It stores the
forecasts of each date in the ten equal-width probability bins of the calibration error, and resamples
dates to get a 95 % interval for the difference in calibration error between the square-root Gaussian
GP and each Tweedie model.

Usage: python checks/calibration_intervals.py <repo> [--workers 4]
Writes results/checks/calibration_daily_bins.csv and results/checks/calibration_intervals.csv.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import sys

import numpy as np
import pandas as pd

MODELS = ["Sqrt Gaussian GP", "Tweedie GP", "Tweedie GPBoost"]
FAMILIES = ["sqrt_gaussian", "tweedie", "tweedie_boosted"]
RUNS = [  # (panel, data folder, covariate sets)
    ("meteoswiss_daily", "data", []), ("noaa_florida", "data", []), ("noaa_pacific_nw", "data", []),
    ("noaa_arizona", "data/radar_panels", []), ("dwd_germany", "data/radar_panels", []),
    ("noaa_arizona", "data/radar_panels", ["radar"]), ("dwd_germany", "data/radar_panels", ["radar"]),
]
BINS = 10
RESAMPLES = 4000


def jobs_for(root, bm, key, folder, covariates):
    data = pd.read_csv(root / folder / f"{key}.csv")
    if covariates:
        data = bm.add_covariates(data, key, covariates, root / folder / "covariates")
    features = bm.FEATURES + [c for name in covariates for c in bm.COVARIATES[name]]
    splits = {}
    for date, day in data.groupby("date", sort=True):
        for scenario, repeat, train, test in bm.split_day(key, day):
            if repeat == 0:
                splits.setdefault(scenario, {})[date] = (train, test)
    label = "radar" if covariates else "none"
    for scenario, by_date in splits.items():
        for date, (train, test) in by_date.items():
            frames = [tr for other, (tr, _) in by_date.items() if other != date]
            yield key, label, date, scenario, train, test, frames, features


def run(job):
    root, (key, label, date, scenario, train, test, frames, features) = job
    sys.path.insert(0, str(root))
    import benchmark as bm
    pooled = {}
    for family in FAMILIES:
        try:
            result = bm.pooled_kernel(frames, family, None, features)
        except bm.FIT_ERRORS:
            continue
        if result is None:
            continue
        pooled[family] = result[0]
        if result[2] is not None:
            pooled[f"{family}_power"] = result[2]
    values, _ = bm.run_one([key, date, scenario, 0, train, test, MODELS, None, False, pooled, features])
    out = []
    for row in values:
        model, rain, p_zero, status = row[4], row[6], row[8], row[14]
        out.append((key, label, scenario, model, date, min(int(p_zero * BINS), BINS - 1), p_zero,
                    float(rain == 0), status))
    return out


def ece(n, forecast, observed):
    """Calibration error from per-bin counts and sums; arrays are (..., bins)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.abs(forecast - observed) / n
    return np.nansum(gap * n, axis=-1) / n.sum(axis=-1)


def intervals(bins):
    """95 % date-level bootstrap intervals of the calibration-error difference, from per-date bin sums."""
    rows = []
    for (key, label, scenario), part in bins.groupby(["panel", "covariates", "scenario"]):
        dates = sorted(part.date.unique())
        position = {date: i for i, date in enumerate(dates)}
        digest = hashlib.sha256(f"{key}|{label}|{scenario}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        draws = rng.integers(0, len(dates), size=(RESAMPLES, len(dates)))
        weights = np.stack([np.bincount(d, minlength=len(dates)) for d in draws]).astype(float)
        stats = {}
        for model, g in part.groupby("model"):
            cube = np.zeros((3, len(dates), BINS))
            i = g.date.map(position).to_numpy()
            b = g.bin.to_numpy()
            cube[0, i, b] = g.n.to_numpy()
            cube[1, i, b] = g.p_zero_sum.to_numpy()
            cube[2, i, b] = g.dry_sum.to_numpy()
            point = ece(cube[0].sum(0), cube[1].sum(0), cube[2].sum(0))
            boot = ece(weights @ cube[0], weights @ cube[1], weights @ cube[2])
            stats[model] = (point, boot)
        sq_point, sq_boot = stats["Sqrt Gaussian GP"]
        for model in ["Tweedie GP", "Tweedie GPBoost"]:
            point, boot = stats[model]
            lower, upper = np.quantile(sq_boot - boot, [0.025, 0.975])
            rows.append((key, label, scenario, model, len(dates), sq_point, point, sq_point - point, lower, upper))
    return pd.DataFrame(rows, columns=["panel", "covariates", "scenario", "model", "dates", "ece_sqrt_gaussian_gp",
                                       "ece_model", "difference", "lower_95", "upper_95"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path.insert(0, str(root))
    import benchmark as bm
    jobs = [(root, job) for key, folder, covariates in RUNS for job in jobs_for(root, bm, key, folder, covariates)]
    print(len(jobs), "jobs", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for index, out in enumerate(pool.map(run, jobs, chunksize=2), start=1):
            rows.extend(out)
            if index % 100 == 0:
                print(index, "done", flush=True)
    forecasts = pd.DataFrame(rows, columns=["panel", "covariates", "scenario", "model", "date", "bin", "p_zero",
                                            "dry", "status"])
    bins = forecasts.groupby(["panel", "covariates", "scenario", "model", "date", "bin"]).agg(
        n=("dry", "size"), p_zero_sum=("p_zero", "sum"), dry_sum=("dry", "sum")).reset_index()
    out = root / "results" / "checks"
    bins.to_csv(out / "calibration_daily_bins.csv", index=False, float_format="%.7g")
    table = intervals(bins)
    table.to_csv(out / "calibration_intervals.csv", index=False, float_format="%.5g")
    status = forecasts.drop_duplicates(["panel", "covariates", "scenario", "model", "date"]).groupby(
        ["covariates", "model", "status"]).size()
    print(status.to_string())
    print(table.to_string())


if __name__ == "__main__":
    main()
