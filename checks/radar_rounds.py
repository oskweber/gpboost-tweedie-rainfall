"""More boosting rounds for the tree models on the radar panels.

Reruns the first repeat of every holdout setting of Arizona and southern Germany with the radar
covariate, for Tweedie trees and Tweedie GPBoost with the main 40 boosting rounds and with 200 rounds
(same learning rate and tree settings), and for the square-root Gaussian GP as the reference. Pooled
kernels are learned as in the main runs; the boosted pooled kernel uses the same number of rounds as
the model. The 200 rounds were fixed before the check was run.

Usage: python checks/radar_rounds.py <repo> [--workers 4]
Writes results/checks/radar_rounds.csv (mean CRPS and zero-rain Brier score per date) and prints the
setting means.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

ROUNDS = (40, 200)
PANELS = ["noaa_arizona", "dwd_germany"]


def splits_for(root, bm, key):
    folder = root / "data" / "radar_panels"
    data = bm.add_covariates(pd.read_csv(folder / f"{key}.csv"), key, ["radar"], folder / "covariates")
    splits = {}
    for date, day in data.groupby("date", sort=True):
        for scenario, repeat, train, test in bm.split_day(key, day):
            if repeat == 0:
                splits.setdefault(scenario, {})[date] = (train, test)
    for scenario, by_date in splits.items():
        for date, (train, test) in by_date.items():
            frames = [tr for other, (tr, _) in by_date.items() if other != date]
            yield key, date, scenario, train, test, frames


def run(job):
    root, (key, date, scenario, train, test, frames) = job
    sys.path.insert(0, str(root))
    import benchmark as bm
    features = bm.FEATURES + bm.COVARIATES["radar"]
    out = []
    for rounds in ROUNDS:
        bm.ROUNDS = rounds
        pooled = {}
        families = ["tweedie_boosted"] + (["sqrt_gaussian"] if rounds == ROUNDS[0] else [])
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
        models = ["Tweedie trees", "Tweedie GPBoost"] + (["Sqrt Gaussian GP"] if rounds == ROUNDS[0] else [])
        values, _ = bm.run_one([key, date, scenario, 0, train, test, models, None, False, pooled, features])
        for row in values:
            model, rain, p_zero, crps, status = row[4], row[6], row[8], row[9], row[14]
            out.append((key, scenario, date, model, rounds if model != "Sqrt Gaussian GP" else 0,
                        crps, (p_zero - float(rain == 0)) ** 2, status))
    bm.ROUNDS = ROUNDS[0]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path.insert(0, str(root))
    import benchmark as bm
    jobs = [(root, job) for key in PANELS for job in splits_for(root, bm, key)]
    print(len(jobs), "jobs", flush=True)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for index, out in enumerate(pool.map(run, jobs, chunksize=2), start=1):
            rows.extend(out)
            if index % 100 == 0:
                print(index, "done", flush=True)
    frame = pd.DataFrame(rows, columns=["panel", "scenario", "date", "model", "rounds", "crps", "brier", "status"])
    daily = frame.groupby(["panel", "scenario", "model", "rounds", "date"]).agg(
        crps=("crps", "mean"), brier=("brier", "mean"), evaluations=("crps", "size")).reset_index()
    daily.to_csv(root / "results" / "checks" / "radar_rounds.csv", index=False, float_format="%.7g")
    means = daily.groupby(["panel", "scenario", "model", "rounds"])[["crps", "brier"]].mean().unstack(["model", "rounds"])
    print(means.round(4).to_string())
    print(frame.drop_duplicates(["panel", "scenario", "date", "model", "rounds"]).groupby(
        ["model", "rounds", "status"]).size().to_string())


if __name__ == "__main__":
    main()
