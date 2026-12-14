"""Sensitivity of Tweedie GPBoost and Tweedie trees to the boosting hyperparameters.

Reruns the first repeat of every holdout setting of the three original multi-day panels without
covariates and of Arizona and southern Germany with the radar covariate, on every second date (the
first, third, ... in calendar order, to keep the run time at about an hour on 4 cores), as in the main
runs (pooled kernels from all other dates, estimated power, same seeds), for Tweedie GPBoost and
Tweedie trees under each setting of CONFIGS. Each setting changes one thing in the main settings
(learning rate 0.07, 40 rounds, depth 3 with at most 7 leaves, at least 8 gauges per leaf), except the
slow-learning setting, which halves the learning rate and doubles the rounds. The boosted pooled kernel of Tweedie GPBoost is learned with the
same trees as the model. The settings were fixed before the check was run. IDW and the square-root
Gaussian GP are rerun as references.

Usage: python checks/boosting_sensitivity.py <repo> [--workers 4]
Writes results/checks/boosting_sensitivity.csv (per date: mean CRPS, zero-rain Brier score, forecast
counts and sums per probability bin for the calibration error, fit status) and prints the setting means.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

CONFIGS = {  # name: (changes to benchmark.TREE, rounds)
    "main": ({}, 40),
    "rounds 20": ({}, 20),
    "rounds 100": ({}, 100),
    "learning rate 0.03": ({"learning_rate": 0.03}, 40),
    "learning rate 0.15": ({"learning_rate": 0.15}, 40),
    "learning rate 0.035, rounds 80": ({"learning_rate": 0.035}, 80),
    "stumps": ({"max_depth": 1, "num_leaves": 2}, 40),
    "depth 5, 31 leaves": ({"max_depth": 5, "num_leaves": 31}, 40),
    "min. 3 per leaf": ({"min_data_in_leaf": 3}, 40),
    "min. 20 per leaf": ({"min_data_in_leaf": 20}, 40),
}
BOOSTED = ["Tweedie trees", "Tweedie GPBoost"]
REFERENCES = ["IDW", "Sqrt Gaussian GP"]
RUNS = [  # (panel, data folder, covariate sets)
    ("meteoswiss_daily", "data", []), ("noaa_florida", "data", []), ("noaa_pacific_nw", "data", []),
    ("noaa_arizona", "data/radar_panels", ["radar"]), ("dwd_germany", "data/radar_panels", ["radar"]),
]
BINS = 10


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
        for date, (train, test) in list(by_date.items())[::2]:
            frames = [tr for other, (tr, _) in by_date.items() if other != date]
            yield key, label, date, scenario, train, test, frames, features


def pooled_kernels(bm, frames, families, features):
    pooled = {}
    for family in families:
        try:
            result = bm.pooled_kernel(frames, family, None, features)
        except bm.FIT_ERRORS:
            continue
        if result is None:
            continue
        pooled[family] = result[0]
        if result[2] is not None:
            pooled[f"{family}_power"] = result[2]
    return pooled


def rows_for(values, config, key, label, scenario, date):
    frame = pd.DataFrame([(row[4], row[6], row[8], row[9], row[14]) for row in values],
                         columns=["model", "rain", "p_zero", "crps", "status"])
    frame["dry"] = frame.rain.eq(0).astype(float)
    frame["bin"] = np.minimum((frame.p_zero * BINS).astype(int), BINS - 1)
    out = []
    for model, part in frame.groupby("model", sort=False):
        counts = np.bincount(part.bin, minlength=BINS)
        forecast = np.bincount(part.bin, weights=part.p_zero, minlength=BINS)
        observed = np.bincount(part.bin, weights=part.dry, minlength=BINS)
        out.append((key, label, scenario, date, model, config, part.crps.mean(),
                    ((part.p_zero - part.dry) ** 2).mean(), len(part), part.status.iloc[0],
                    *counts, *forecast, *observed))
    return out


def run(job):
    root, (key, label, date, scenario, train, test, frames, features) = job
    sys.path.insert(0, str(root))
    import benchmark as bm
    main_tree, main_rounds = dict(bm.TREE), bm.ROUNDS
    out = []
    try:
        pooled = pooled_kernels(bm, frames, ["sqrt_gaussian"], features)
        values, _ = bm.run_one([key, date, scenario, 0, train, test, REFERENCES, None, False, pooled, features])
        out.extend(rows_for(values, "reference", key, label, scenario, date))
        for config, (changes, rounds) in CONFIGS.items():
            bm.TREE, bm.ROUNDS = dict(main_tree, **changes), rounds
            pooled = pooled_kernels(bm, frames, ["tweedie_boosted"], features)
            values, _ = bm.run_one([key, date, scenario, 0, train, test, BOOSTED, None, False, pooled, features])
            out.extend(rows_for(values, config, key, label, scenario, date))
    finally:
        bm.TREE, bm.ROUNDS = main_tree, main_rounds
    return out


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
        for index, out in enumerate(pool.map(run, jobs), start=1):
            rows.extend(out)
            if index % 50 == 0:
                print(index, "done", flush=True)
    columns = (["panel", "covariates", "scenario", "date", "model", "config", "crps", "brier", "evaluations",
                "status"] + [f"n_{b}" for b in range(BINS)] + [f"forecast_{b}" for b in range(BINS)]
               + [f"observed_{b}" for b in range(BINS)])
    frame = pd.DataFrame(rows, columns=columns)
    frame.to_csv(root / "results" / "checks" / "boosting_sensitivity.csv", index=False, float_format="%.7g")
    means = frame.groupby(["panel", "scenario", "model", "config"])[["crps", "brier"]].mean()
    print(means.unstack("config").round(4).to_string())
    print(frame.groupby(["model", "config", "status"]).size().to_string())


if __name__ == "__main__":
    main()
