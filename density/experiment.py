"""Speed and accuracy of three Tweedie density evaluations, and of the power p estimated with them.

Part 1 (density): for each power p and dispersion phi (mean mu = 1), the log density at positive draws
of the distribution is computed with the series (as in GPBoost 1.8.0), Fourier inversion and the
saddlepoint approximation, and compared with a 40-digit reference.

Part 2 (estimation): n observations with log mu_i = b_g(i), b_g ~ N(0, 0.5^2) for 50 groups, phi = 1.
(p, phi) are estimated by maximum likelihood with each density, given the true means (so that only the
density differs), and GPBoost (likelihood "tweedie", grouped random effect, intercept) estimates p
from the responses alone (GPBoost 1.8.0 keeps p in [1.01, 1.99]).

Usage: python density/experiment.py --output results/density [--replicates 20] [--workers 4]
"""
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tweedie_density as td  # noqa: E402

DENSITY_POWERS = [1.001, 1.002, 1.005, 1.01, 1.02, 1.05, 1.1, 1.3, 1.5, 1.7, 1.9, 1.95, 1.98, 1.99,
                  1.995, 1.998, 1.999]
DENSITY_PHIS = [0.1, 1.0]
DENSITY_POINTS = 100
EST_POWERS = [1.002, 1.02, 1.05, 1.5, 1.95, 1.98, 1.998]
GROUPS, PER_GROUP, PHI = 50, 10, 1.0
P_BOUNDS = (1.0005, 1.9995)
GRID_POINTS = 60


def density_cell(args):
    p, phi, seed = args
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    y = td.simulate(rng, np.ones(20 * DENSITY_POINTS), phi, p)
    y = y[y > 0][:DENSITY_POINTS]
    mu = np.ones(len(y))
    ref = np.array([td.reference_logpdf(v, 1.0, phi, p) for v in y])
    rows = []
    for name, f in td.METHODS.items():
        f(y[:2], mu[:2], phi, p)  # compile
        reps = 1 if name == "fourier" else 200
        start = time.perf_counter()
        for _ in range(reps):
            val = f(y, mu, phi, p)
        micro = (time.perf_counter() - start) / reps / len(y) * 1e6
        err = np.abs(val - ref)
        rows.append(dict(p=p, phi=phi, method=name, points=len(y), failures=int(np.isnan(val).sum()),
                         median_abs_error=float(np.nanmedian(err)), max_abs_error=float(np.nanmax(err)),
                         microseconds=micro,
                         series_terms=float(td.series_terms(y, mu, phi, p).mean())))
    return rows


def grid_cell(args):
    """Accuracy on an even grid of y between the 0.1 % and 99.9 % quantiles of the positive part, which also
    reaches the troughs between the peaks of the density for p close to 1."""
    p, phi, seed = args
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(seed)
    draws = td.simulate(rng, np.ones(20000), phi, p)
    lo, hi = np.quantile(draws[draws > 0], [0.001, 0.999])
    y = np.linspace(lo, hi, GRID_POINTS)
    mu = np.ones(len(y))
    ref = np.array([td.reference_logpdf(v, 1.0, phi, p) for v in y])
    rows = []
    for name, f in td.METHODS.items():
        val = f(y, mu, phi, p)
        err = np.abs(val - ref)
        rows.append(dict(p=p, phi=phi, method=name, points=len(y), failures=int(np.isnan(val).sum()),
                         median_abs_error=float(np.nanmedian(err)), max_abs_error=float(np.nanmax(err)),
                         min_log_density=float(ref.min())))
    return rows


def simulate_groups(p, seed):
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(GROUPS), PER_GROUP)
    mu = np.exp(rng.normal(0, 0.5, GROUPS))[groups]
    return td.simulate(rng, mu, PHI, p), mu, groups


def fit_oracle(y, mu, method):
    f = td.METHODS[method]
    lo, hi = P_BOUNDS

    def nll(theta):
        p = lo + (hi - lo) / (1 + np.exp(-theta[0]))
        val = f(y, mu, float(np.exp(theta[1])), p)
        s = np.sum(val)
        return 1e10 if not np.isfinite(s) else -s

    start = time.perf_counter()
    best = None
    for p0 in (1.2, 1.5, 1.8):  # three starts guard against the multimodal likelihood near p = 1
        theta0 = [np.log((p0 - lo) / (hi - p0)), 0.0]
        res = minimize(nll, theta0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=1e-7, maxiter=400))
        if best is None or res.fun < best.fun:
            best = res
    seconds = time.perf_counter() - start
    p_hat = lo + (hi - lo) / (1 + np.exp(-best.x[0]))
    return p_hat, float(np.exp(best.x[1])), seconds


def fit_gpboost(y, groups):
    import gpboost as gpb
    start = time.perf_counter()
    model = gpb.GPModel(group_data=groups, likelihood="tweedie", num_parallel_threads=1)
    model.fit(y=y, X=np.ones((len(y), 1)))
    seconds = time.perf_counter() - start
    aux = model.get_aux_pars(format_pandas=False)
    return float(aux[1]), float(aux[0]), seconds


def estimation_cell(args):
    p, rep = args
    warnings.simplefilter("ignore")
    y, mu, groups = simulate_groups(p, 1000 * rep + int(round(p * 1000)))
    rows = []
    for method in td.METHODS:
        try:
            p_hat, phi_hat, sec = fit_oracle(y, mu, method)
        except Exception:  # noqa: BLE001
            p_hat, phi_hat, sec = np.nan, np.nan, np.nan
        rows.append(dict(p=p, replicate=rep, method=method, p_hat=p_hat, phi_hat=phi_hat, seconds=sec))
    try:
        p_hat, phi_hat, sec = fit_gpboost(y, groups)
    except Exception:  # noqa: BLE001
        p_hat, phi_hat, sec = np.nan, np.nan, np.nan
    rows.append(dict(p=p, replicate=rep, method="gpboost", p_hat=p_hat, phi_hat=phi_hat, seconds=sec))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/density")
    parser.add_argument("--replicates", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--part", choices=["all", "density", "grid", "estimation"], default="all")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    cells = [(p, phi, 7 + i) for i, (p, phi) in enumerate((p, phi) for p in DENSITY_POWERS for phi in DENSITY_PHIS)]
    if args.part in ("all", "density"):
        # Timings are taken one cell at a time so that the methods do not compete for cores.
        density = [r for c in cells for r in density_cell(c)]
        pd.DataFrame(density).to_csv(out / "density_accuracy.csv", index=False)
        print("density done", flush=True)
    if args.part in ("all", "grid"):
        with ProcessPoolExecutor(args.workers) as pool:
            grid = [r for rows in pool.map(grid_cell, cells) for r in rows]
        pd.DataFrame(grid).to_csv(out / "density_grid.csv", index=False)
        print("grid done", flush=True)
    if args.part not in ("all", "estimation"):
        return

    jobs = [(p, r) for p in EST_POWERS for r in range(args.replicates)]
    with ProcessPoolExecutor(args.workers) as pool:
        est = [r for rows in pool.map(estimation_cell, jobs) for r in rows]
    est = pd.DataFrame(est)
    est.to_csv(out / "power_estimates.csv", index=False)
    summary = (est.assign(err=est.p_hat - est.p)
               .groupby(["p", "method"])
               .agg(bias=("err", "mean"), rmse=("err", lambda e: float(np.sqrt(np.mean(e ** 2)))),
                    median_p_hat=("p_hat", "median"), seconds=("seconds", "median"),
                    failures=("p_hat", lambda v: int(v.isna().sum())))
               .reset_index())
    summary.to_csv(out / "power_summary.csv", index=False)
    print(summary.to_string())


if __name__ == "__main__":
    main()
