"""Accuracy, failures, cost and derivatives of the Tweedie log density for small dispersions, with three versions of
GPBoost's series (1.8.0, PR #188, commit f5fccf9), the saddlepoint approximation and Fourier inversion.

For each power p and dispersion phi (mean mu = 1), the log density and its derivatives wrt log(phi) and p are
evaluated at 100 positive draws of the distribution and at 60 evenly spaced values of y between the 0.1 % and
99.9 % quantiles of its positive part, and compared with the reference of tweedie_versions.reference (192-bit
interval arithmetic). Times are per evaluation on one core, for the value alone and with the two derivatives,
measured one cell at a time. The derivatives of Fourier inversion are central differences.

Usage: python density/small_dispersion.py --output results/density_small_phi [--workers 4]
"""
import argparse
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tweedie_density as td  # noqa: E402
import tweedie_versions as tv  # noqa: E402

POWERS = [1.001, 1.002, 1.005, 1.01, 1.02, 1.05, 1.1, 1.3, 1.5, 1.7, 1.9, 1.95, 1.98, 1.99, 1.995, 1.998, 1.999]
PHIS = [1.0, 0.1, 0.01, 1e-3, 1e-4, 1e-5]
DRAWS, GRID_POINTS = 100, 60
MIN_SECONDS = 0.2  # each timing is repeated until it takes at least this long


def points(p, phi, seed):
    rng = np.random.default_rng(seed)
    draws = np.empty(0)
    while draws.size < 20000:
        y = td.simulate(rng, np.ones(20000), phi, p)
        draws = np.concatenate([draws, y[y > 0]])
    lo, hi = np.quantile(draws, [0.001, 0.999])
    return {"draws": draws[:DRAWS], "grid": np.linspace(lo, hi, GRID_POINTS)}


def reference_cell(args):
    p, phi, seed = args
    warnings.simplefilter("ignore")
    rows = []
    for kind, y in points(p, phi, seed).items():
        for i, v in enumerate(y):
            logf, d_rho, d_p = tv.reference(v, 1.0, phi, p)
            rows.append(dict(p=p, phi=phi, kind=kind, i=i, y=v, logf=logf, d_rho=d_rho, d_p=d_p))
    return rows


def timed(method, y, mu, phi, p, derivs):
    if method == "fourier":
        return tv.evaluate(method, y, mu, phi, p, derivs)
    out = tv.evaluate(method, y, mu, phi, p, derivs, reps=1)
    reps = max(1, int(MIN_SECONDS / max(out["seconds"] * len(y), 1e-9)))
    out = tv.evaluate(method, y, mu, phi, p, derivs, reps=min(reps, 100000))
    return out


def evaluate_cell(ref):
    """ref: reference rows of one (p, phi). Returns per-point rows and the timings."""
    p, phi = ref.p.iloc[0], ref.phi.iloc[0]
    rows, times = [], []
    for kind, r in ref.groupby("kind", sort=False):
        y = r.y.to_numpy()
        mu = np.ones(len(y))
        for method in tv.METHODS:
            val = timed(method, y, mu, phi, p, derivs=False) if kind == "draws" else None
            der = timed(method, y, mu, phi, p, derivs=True) if kind == "draws" else tv.evaluate(method, y, mu, phi, p)
            if kind == "draws":
                times.append(dict(p=p, phi=phi, method=method, us_value=val["seconds"] * 1e6,
                                  us_derivs=der["seconds"] * 1e6 if method != "fourier" else 5 * val["seconds"] * 1e6,
                                  terms=float(np.mean(der["terms"]))))
            for k in range(len(y)):
                rows.append(dict(p=p, phi=phi, kind=kind, i=int(r.i.iloc[k]), method=method,
                                 logf=der["logf"][k], d_rho=der["d_rho"][k], d_p=der["d_p"][k],
                                 terms=int(der["terms"][k])))
    return rows, times


def summarise(points_df, ref):
    m = points_df.merge(ref, on=["p", "phi", "kind", "i"], suffixes=("", "_ref"))
    for q in ("logf", "d_rho", "d_p"):
        m[f"err_{q}"] = (m[q] - m[f"{q}_ref"]).abs()
        m[f"rel_{q}"] = m[f"err_{q}"] / np.maximum(1.0, m[f"{q}_ref"].abs())
    m["fail"] = ~np.isfinite(m.logf)
    m["fail_deriv"] = ~(np.isfinite(m.d_rho) & np.isfinite(m.d_p))
    agg = dict(points=("fail", "size"), failures=("fail", "sum"), deriv_failures=("fail_deriv", "sum"))
    for q in ("logf", "d_rho", "d_p"):
        agg[f"max_err_{q}"] = (f"err_{q}", "max")
        agg[f"median_err_{q}"] = (f"err_{q}", "median")
        agg[f"max_rel_{q}"] = (f"rel_{q}", "max")
    agg["max_abs_d_p_ref"] = ("d_p_ref", lambda v: float(np.max(np.abs(v))))
    agg["max_abs_d_rho_ref"] = ("d_rho_ref", lambda v: float(np.max(np.abs(v))))
    return m.groupby(["kind", "p", "phi", "method"]).agg(**agg).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/density_small_phi")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    cells = [(p, phi, 11 + i) for i, (p, phi) in enumerate((p, phi) for phi in PHIS for p in POWERS)]
    ref_file = out / "reference.csv"
    if ref_file.exists():
        ref = pd.read_csv(ref_file)
    else:
        start = time.perf_counter()
        # the most expensive cells (p close to 2, small phi) first
        order = sorted(cells, key=lambda c: -(c[0] - 1) / ((2 - c[0]) * c[1]))
        with ProcessPoolExecutor(args.workers) as pool:
            ref = pd.DataFrame([r for rows in pool.map(reference_cell, order) for r in rows])
        ref.to_csv(ref_file, index=False)
        print(f"reference done in {time.perf_counter() - start:.0f} s", flush=True)
    warnings.simplefilter("ignore")
    all_rows, all_times = [], []
    # Timings are taken one cell at a time so that the methods do not compete for cores
    for (p, phi), r in ref.groupby(["p", "phi"], sort=False):
        rows, times = evaluate_cell(r)
        all_rows += rows
        all_times += times
        print(f"p={p} phi={phi} done", flush=True)
    pts = pd.DataFrame(all_rows)
    pts.to_csv(out / "points.csv.gz", index=False)
    pd.DataFrame(all_times).to_csv(out / "timings.csv", index=False)
    summary = summarise(pts, ref)
    summary.to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
