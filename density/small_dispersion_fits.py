"""GPBoost fits of a Tweedie model with a grouped random effect for small dispersions, to compare two GPBoost
versions (run once in an environment with each version; the version is taken from gpboost.__version__ or --label).

n = 500 observations in 50 groups of 10, log mu_i = b_g(i), b_g ~ N(0, 0.5^2), true phi in {1e-2, ..., 1e-5} and
p in {1.5, 1.9, 1.98}. GPBoost estimates (phi, p), the variance of the random effect and an intercept.

Usage: python density/small_dispersion_fits.py --output results/density_small_phi/fits_<label>.csv --label <label>
       [--init 1 1.5]   (common initial values instead of GPBoost's own)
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

PHIS = [1e-2, 1e-3, 1e-4, 1e-5]
POWERS = [1.5, 1.9, 1.98]
GROUPS, PER_GROUP = 50, 10


def fit_one(args):
    p, phi, rep, init = args
    import gpboost as gpb
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(100000 * rep + int(round(p * 1000)) + int(round(-np.log10(phi))))
    groups = np.repeat(np.arange(GROUPS), PER_GROUP)
    mu = np.exp(rng.normal(0, 0.5, GROUPS))[groups]
    y = td.simulate(rng, mu, phi, p)
    row = dict(p=p, phi=phi, replicate=rep, error="")
    start = time.perf_counter()
    try:
        # One thread per fit, since --workers fits run in parallel processes
        model = gpb.GPModel(group_data=groups, likelihood="tweedie", num_parallel_threads=1)
        model.fit(y=y, X=np.ones((len(y), 1)), params={} if init is None else {"init_aux_pars": init})
        aux = model.get_aux_pars(format_pandas=False)
        row.update(phi_hat=float(aux[0]), p_hat=float(aux[1]),
                   sigma2_hat=float(model.get_cov_pars(format_pandas=False)[0]),
                   nll=float(model.get_current_neg_log_likelihood()))
    except Exception as e:  # noqa: BLE001
        row.update(phi_hat=np.nan, p_hat=np.nan, sigma2_hat=np.nan, nll=np.nan, error=str(e)[:200])
    row["seconds"] = time.perf_counter() - start
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--label", default=None)
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--init", type=float, nargs=2, default=None, metavar=("PHI", "P"),
                        help="initial (phi, p); by default GPBoost chooses them")
    args = parser.parse_args()
    import gpboost as gpb
    jobs = [(p, phi, r, args.init) for phi in PHIS for p in POWERS for r in range(args.replicates)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(fit_one, jobs))
    df = pd.DataFrame(rows)
    df["version"] = args.label or gpb.__version__
    df["init"] = "default" if args.init is None else f"{args.init[0]:g},{args.init[1]:g}"
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(df.groupby(["phi", "p"]).agg(phi_ratio=("phi_hat", lambda v: float(np.nanmedian(v))),
                                       p_hat=("p_hat", "median"), fails=("p_hat", lambda v: int(v.isna().sum())),
                                       sec=("seconds", "median")).to_string())


if __name__ == "__main__":
    main()
