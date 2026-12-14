"""Simulation study: when does Tweedie GPBoost beat simpler spatial models for daily rainfall?

Each simulated "day" is a rainfall field on a 100 km x 100 km square observed at randomly placed
gauges. Every model of benchmark.py is fit to the training gauges and scored at 50 held-out
locations, with the same settings, guard and pooled-kernel protocol as the real-data benchmark.

Factors varied (see CELLS below):
- family of the data-generating process: Tweedie (compound Poisson-Gamma with a log link) or
  censored power-transformed Gaussian (the classic meta-Gaussian rainfall model, which a
  square-root Gaussian GP matches when the power is 2). Running both avoids a study that the
  Tweedie model wins by construction.
- dry fraction: the share of exactly-zero gauges.
- skewness of wet amounts: Tweedie power p (the fitted models keep p = 1.5) or transform power k.
- covariate signal: share r of the latent variance explained by covariates rather than the
  spatial field, and whether the covariate effect is linear or nonlinear with an interaction.
- gauge density: number of training gauges in the square.
- covariate scale: the spatial range of the covariate fields, 15 km (smooth, so their effect is
  itself a smooth field that kriging the neighbours can recover) or 3 km (finer than the gauge
  spacing, like terrain indices).

Usage: python simulation/simulate.py --workers 4 [--replicates 40]
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmark as bm  # noqa: E402

FEATURES = ["x_km", "y_km", "c1", "c2", "c3"]  # c3 is an uninformative covariate
SIDE_KM = 100
N_TEST = 50
GP_RANGE_KM = 25       # Matern 3/2 range of the spatial field
COVARIATE_RANGE_KM = 15  # default Gaussian-kernel range of the covariate fields
LATENT_VARIANCE = {"tweedie": 1.0, "censored": 1.0}
NUGGET_SD = 0.5        # independent noise in the censored latent field
WET_MEAN_MM = 8.0      # mean wet-gauge amount the scale parameters are set to target
CALIBRATION_FIELDS = 12
SKEW = {"tweedie": {"low": 1.2, "mid": 1.5, "high": 1.8}, "censored": {"low": 1.0, "mid": 2.0, "high": 3.0}}


def cells():
    """Factor grid: a full dry-fraction x signal map, then density and skewness slices."""
    signals = [(0.0, "none"), (0.25, "linear"), (0.5, "linear"), (0.75, "linear"),
               (0.25, "nonlinear"), (0.5, "nonlinear"), (0.75, "nonlinear")]
    grid = {}
    for family in ("tweedie", "censored"):
        def add(dry, share, shape, n, skew, design, scale=COVARIATE_RANGE_KM):
            key = (family, dry, share, shape, n, skew, scale)
            grid.setdefault(key, set()).add(design)
        for dry in (0.2, 0.4, 0.6, 0.8):
            for share, shape in signals:
                add(dry, share, shape, 100, "mid", "dry_x_signal")
        for dry in (0.4, 0.8):
            for share, shape in ((0.0, "none"), (0.5, "nonlinear")):
                for n in (30, 60, 100, 200):
                    add(dry, share, shape, n, "mid", "density")
                for skew in ("low", "mid", "high"):
                    add(dry, share, shape, 100, skew, "skewness")
            # Covariates that vary on scales finer than the gauge spacing (about 10 km at 100 gauges),
            # like terrain indices, cannot be recovered by kriging the neighbours.
            for share, shape in ((0.5, "linear"), (0.5, "nonlinear"), (0.75, "nonlinear")):
                for scale in (3, COVARIATE_RANGE_KM):
                    add(dry, share, shape, 100, "mid", "covariate_scale", scale)
    rows = [dict(cell=f"c{i:03d}", family=k[0], dry_target=k[1], signal_share=k[2], signal_shape=k[3],
                 n_train=k[4], skew=k[5], covariate_range_km=k[6], designs="+".join(sorted(v))) for i, (k, v) in enumerate(sorted(grid.items()))]
    return pd.DataFrame(rows)


def matern32(d, length):
    scaled = np.sqrt(3) * d / length
    return (1 + scaled) * np.exp(-scaled)


def gaussian_field(rng, xy, kernel):
    cov = kernel(cdist(xy, xy)) + 1e-8 * np.eye(len(xy))
    return np.linalg.cholesky(cov) @ rng.standard_normal(len(xy))


def signal(c1, c2, shape):
    """Covariate effect, standardized to mean 0 and variance 1 for independent N(0, 1) covariates."""
    if shape == "linear":
        return (c1 + c2) / np.sqrt(2)
    if shape == "nonlinear":
        # Threshold, saturation and interaction: easy for trees, poorly captured by a linear trend.
        # Bounded, so that the log-scale signal cannot produce implausible extremes.
        return (nonlinear_raw(c1, c2) - NONLINEAR_MOMENTS[0]) / NONLINEAR_MOMENTS[1]
    return np.zeros_like(c1)


_mc = np.random.default_rng(0).standard_normal((2, 2_000_000))
def nonlinear_raw(c1, c2):
    return np.where(c2 > 0.3, 1.2, -0.6) * np.tanh(2 * c1) + 0.8 * np.minimum(np.maximum(c2, 0), 1.5) ** 2


_raw = nonlinear_raw(_mc[0], _mc[1])
NONLINEAR_MOMENTS = (_raw.mean(), _raw.std())


def parameters(cell):
    """Intercept and scale that give the target dry fraction (after rounding to 0.1 mm) and, for
    the censored family, the target mean wet amount. Monte Carlo with common random numbers."""
    rng = np.random.default_rng(bm.seed(f"parameters|{cell.cell}"))
    c = rng.standard_normal((2, 200_000))
    v = LATENT_VARIANCE[cell.family]
    latent = (np.sqrt(cell.signal_share * v) * signal(c[0], c[1], cell.signal_shape)
              + np.sqrt((1 - cell.signal_share) * v) * rng.standard_normal(c.shape[1]))
    skew = SKEW[cell.family][cell.skew]
    noise = rng.standard_normal(latent.shape)
    if cell.family == "tweedie":
        p = skew
        mu0 = (1 - cell.dry_target) * WET_MEAN_MM
        phi = mu0 ** (2 - p) / (-np.log(cell.dry_target) * (2 - p))

        def rain(b):
            draw = np.random.default_rng(1)
            mu = np.exp(b + latent)
            events = draw.poisson(mu ** (2 - p) / (phi * (2 - p)))
            amount = draw.gamma(np.maximum(events * (2 - p) / (p - 1), 1e-300), phi * (p - 1) * mu ** (p - 1))
            return np.where(events > 0, amount, 0), {}
    else:
        def rain(b):
            z = b + latent + NUGGET_SD * noise
            if not np.any(z > 0):
                return np.zeros_like(z), {"scale": np.nan}
            scale = WET_MEAN_MM / np.mean(z[z > 0] ** skew)
            return scale * np.maximum(z, 0) ** skew, {"scale": scale}
    lo, hi = -15.0, 15.0
    for _ in range(60):
        mid = (lo + hi) / 2
        dry = np.mean(np.round(rain(mid)[0], 1) == 0)
        lo, hi = (mid, hi) if dry > cell.dry_target else (lo, mid)
    intercept = (lo + hi) / 2
    out = dict(intercept=intercept, power=skew, **rain(intercept)[1])
    if cell.family == "tweedie":
        out["phi"] = phi
    return out


def simulate_field(cell, pars, replicate, n_train):
    rng = np.random.default_rng(bm.seed(f"{cell.cell}|{replicate}"))
    n = n_train + N_TEST
    xy = rng.uniform(0, SIDE_KM, size=(n, 2))
    covariates = np.column_stack([
        gaussian_field(rng, xy, lambda d: np.exp(-(d / cell.covariate_range_km) ** 2)) for _ in range(3)])
    spatial = gaussian_field(rng, xy, lambda d: matern32(d, GP_RANGE_KM))
    v = LATENT_VARIANCE[cell.family]
    latent = (pars["intercept"] + np.sqrt(cell.signal_share * v) * signal(covariates[:, 0], covariates[:, 1],
                                                                           cell.signal_shape)
              + np.sqrt((1 - cell.signal_share) * v) * spatial)
    if cell.family == "tweedie":
        mu, phi, p = np.exp(latent), pars["phi"], pars["power"]
        events = rng.poisson(mu ** (2 - p) / (phi * (2 - p)))
        rain = rng.gamma(np.maximum(events * (2 - p) / (p - 1), 1e-300), phi * (p - 1) * mu ** (p - 1))
        rain[events == 0] = 0
    else:
        z = latent + NUGGET_SD * rng.standard_normal(n)
        rain = pars["scale"] * np.maximum(z, 0) ** pars["power"]
    # Gauges report to 0.1 mm, like the real panels.
    rain = np.round(rain, 1)
    frame = pd.DataFrame(np.column_stack((xy, covariates)), columns=FEATURES)
    frame["rain_mm"] = rain
    frame["station"] = [f"s{i:03d}" for i in range(n)]
    frame["elevation_m"] = 0.0
    return frame.iloc[:n_train], frame.iloc[n_train:]


def run_cell(job):
    cell, replicates, models = job
    pars = parameters(cell)
    pooled, failures = {}, []
    frames = [simulate_field(cell, pars, f"calibration{i}", cell.n_train)[0] for i in range(CALIBRATION_FIELDS)]
    for family in bm.FAMILIES:
        if not any(family in bm.POOLED_FAMILIES.get(name, ()) for name in models):
            continue
        try:
            # power None: GPBoost estimates the Tweedie power on the calibration fields.
            result = bm.pooled_kernel(frames, family, None, FEATURES)
        except bm.FIT_ERRORS as error:
            failures.append((cell.cell, "pooled", "pooled", family, str(error)))
            continue
        if result is not None:
            pooled[family] = result[0]
            if result[2] is not None:
                pooled[f"{family}_power"] = result[2]
                pars[f"estimated_power_{family}"] = result[2]
    rows = []
    for replicate in range(replicates):
        train, test = simulate_field(cell, pars, replicate, cell.n_train)
        if np.ptp(train.rain_mm) < 1e-12:
            continue
        values, errors = bm.run_one([cell.cell, replicate, "sim", 0, train, test, models, None,
                                     False, pooled, FEATURES])
        rows.extend(values)
        failures.extend((cell.cell, replicate, e[4], e[5], e[6]) for e in errors)
    return rows, failures, pars


def summarize(pred, cells_table):
    scored = bm.add_scores(pred)
    metrics = ["crps", "abs_error", "sq_error", *bm.PROBABILITY_SCORES]
    fields = scored.groupby(["cell", "replicate", "model"])[metrics].mean().reset_index()
    fields["rmse_field"] = np.sqrt(fields.sq_error)
    summary = fields.groupby(["cell", "model"]).agg(
        replicates=("crps", "size"), crps=("crps", "mean"), mae=("abs_error", "mean"),
        rmse=("rmse_field", "mean"), **{m: (m, "mean") for m in bm.PROBABILITY_SCORES}).reset_index()
    _, calibration = bm.zero_calibration(scored, ["cell", "model"])
    summary = summary.merge(calibration[["cell", "model", "zero_ece"]], on=["cell", "model"])
    dry = scored.drop_duplicates(["cell", "replicate", "station"]).groupby("cell").rain_mm.agg(
        dry_observed=lambda r: r.eq(0).mean(), wet_skewness=lambda r: pd.Series(r[r > 0]).skew())
    # Paired comparisons of Tweedie GPBoost with every other model, bootstrapping replicate fields.
    paired = []
    for cell, frame in fields.groupby("cell"):
        for metric in ("crps", "brier", "brier_10mm"):
            pivot = frame.pivot(index="replicate", columns="model", values=metric)
            focal = pivot.pop("Tweedie GPBoost")
            rng = np.random.default_rng(bm.seed(f"{cell}|{metric}"))
            pick = rng.integers(len(pivot), size=(4000, len(pivot)))
            for model in pivot:
                diff = (focal - pivot[model]).to_numpy()
                boot = diff[pick].mean(axis=1)
                paired.append((cell, metric, model, len(diff), diff.mean(), pivot[model].mean(),
                               *np.quantile(boot, [0.025, 0.975])))
    paired = pd.DataFrame(paired, columns=["cell", "metric", "baseline", "replicates", "difference",
                                           "baseline_mean", "lower_95", "upper_95"])
    paired["relative_difference"] = paired.difference / paired.baseline_mean
    # Best alternative per cell by mean CRPS, and the paired verdict against it.
    crps = summary.pivot(index="cell", columns="model", values="crps")
    others = crps.drop(columns="Tweedie GPBoost")
    verdict = pd.DataFrame({"leader": crps.idxmin(axis=1), "best_alternative": others.idxmin(axis=1),
                            "tweedie_gpboost_crps": crps["Tweedie GPBoost"],
                            "best_alternative_crps": others.min(axis=1)}).reset_index()
    best = paired.query("metric == 'crps'").merge(verdict[["cell", "best_alternative"]], on="cell")
    best = best[best.baseline.eq(best.best_alternative)]
    verdict = verdict.merge(best[["cell", "relative_difference", "lower_95", "upper_95"]], on="cell")
    verdict["outcome"] = np.select([verdict.upper_95 < 0, verdict.lower_95 > 0],
                                   ["Tweedie GPBoost better", "Tweedie GPBoost worse"], "no clear difference")
    verdict = cells_table.merge(dry, left_on="cell", right_index=True).merge(verdict, on="cell")
    return summary, paired, verdict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=40)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "simulation")
    parser.add_argument("--cells", nargs="+", help="run only these cell ids")
    parser.add_argument("--models", nargs="+", choices=bm.ALL_MODELS, default=list(bm.MODELS),
                        help="fit only these models (with Tweedie GPBoost among them); the verdict table "
                             "needs all models")
    args = parser.parse_args()
    models = [name for name in bm.ALL_MODELS if name in args.models]
    table = cells()
    if args.cells:
        table = table[table.cell.isin(args.cells)]
    jobs = [(SimpleNamespace(**cell), args.replicates, models) for cell in table.to_dict("records")]
    # Large cells first, for better load balance.
    jobs.sort(key=lambda job: -job[0].n_train)
    rows, failures, pars = [], [], {}
    with ProcessPoolExecutor(args.workers) as pool:
        for done, (job, (values, errors, p)) in enumerate(zip(jobs, pool.map(run_cell, jobs)), start=1):
            rows.extend(values)
            failures.extend(errors)
            pars[job[0].cell] = p
            print(f"{done}/{len(jobs)} cells", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame(rows, columns=["cell", "replicate", "scenario", "repeat", "model", "station", "rain_mm",
                                       "mean_mm", "p_zero", "crps", "nearest_km", "train_dry_fraction",
                                       "n_train", "seconds", "status",
                                       *(f"p_ge_{t}mm" for t in bm.THRESHOLDS)])
    pred.to_csv(args.output / "predictions.csv.gz", index=False, float_format="%.6g",
                compression={"method": "gzip", "mtime": 0})
    table = table.merge(pd.DataFrame.from_dict(pars, orient="index").rename_axis("cell").reset_index(), on="cell")
    table.to_csv(args.output / "cells.csv", index=False, float_format="%.6g")
    pd.DataFrame(failures, columns=["cell", "replicate", "model", "stage", "error"]).to_csv(
        args.output / "failures.csv", index=False)
    status = pred.drop_duplicates(["cell", "replicate", "model"]).groupby(["model", "status"]).size()
    status.rename("fits").to_csv(args.output / "fit_status.csv")
    summary, paired, verdict = summarize(pred, table)
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.6g")
    paired.to_csv(args.output / "paired.csv", index=False, float_format="%.6g")
    if models == list(bm.MODELS):
        verdict.to_csv(args.output / "verdict.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    main()
