"""Reproduce the two earlier rainfall interpolation protocols from matched inputs."""

import argparse
from pathlib import Path

import gpboost as gpb
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from sklearn.linear_model import TweedieRegressor
from sklearn.preprocessing import SplineTransformer

ROOT = Path(__file__).resolve().parent
POWER = 1.5
FLOORS = (0, .001, .01, .05)
SWISS_MODELS = ("idw", "gam", "trees", "spatial_gam", "gpboost")
SENSOR_MODELS = ("radar", "ked", "multiplicative", "trees", "spatial_gam", "gpboost")


def spatial_inputs(rows, swiss, prediction=False):
    suffix = "_pred" if prediction else ""
    args = {f"gp_coords{suffix}": rows[["east_km", "north_km"]].to_numpy()}
    if swiss:
        args[f"cluster_ids{suffix}"] = rows.day.to_numpy(dtype="int32")
    return args


def spline_inputs(x, test_x, swiss):
    splines = SplineTransformer(n_knots=3 if swiss else 4, degree=2, include_bias=False)
    a = splines.fit_transform(x)
    b = splines.transform(test_x)
    return a, b


def add_interpolator(rows, known):
    networks = dict(tuple(known.groupby("day")))
    output = []
    for day, subset in rows.groupby("day"):
        network = networks[day]
        part = subset.copy()
        dist = cdist(part[["east_km", "north_km"]], network[["east_km", "north_km"]])
        same_gauge = part.station.to_numpy()[:, None] == network.station.to_numpy()
        dist[same_gauge] = np.inf
        weights = 1 / dist**2
        part["idw"] = (weights @ network.mm.to_numpy()) / weights.sum(axis=1)
        part["log_idw"] = np.log1p(part.idw)
        part["distance_km"] = dist.min(axis=1)
        output.append(part)
    return pd.concat(output)


def fit_fold(train, test, swiss):
    if swiss:
        train, output = add_interpolator(train, train), add_interpolator(test, train)
        cols = ["log_idw", "elevation_m", "east_km", "north_km"]
        x, test_x = train[cols].to_numpy(), output[cols].to_numpy()
    else:
        output = test.copy()
        cols = ["radar", "attenuation", "attenuation_peak"]
        x, test_x = np.log1p(train[cols].to_numpy()), np.log1p(output[cols].to_numpy())
    y = train.mm.to_numpy()
    a, b = spline_inputs(x, test_x, swiss)
    if swiss:
        gam = TweedieRegressor(power=POWER, alpha=0, max_iter=500, tol=1e-7)
        output["gam"] = gam.fit(a, y).predict(b)

    design = np.column_stack((np.ones(len(a)), a))
    test_design = np.column_stack((np.ones(len(b)), b))
    if not swiss:
        _, upper, pivots = qr(design, pivoting=True, mode="economic")
        keep = np.sort(pivots[np.abs(np.diag(upper)) > 1e-8])
        design, test_design = design[:, keep], test_design[:, keep]

    options = dict(num_threads=1, seed=42, verbose=-1, num_leaves=8, learning_rate=.05,
                   min_data_in_leaf=25 if swiss else 35, max_bin=63 if swiss else 127)
    rounds = 80 if swiss else 100
    for method in ("trees", "spatial_gam", "gpboost"):
        if method == "trees":
            params = dict(options, objective="tweedie", tweedie_variance_power=POWER)
            tree = gpb.train(params, gpb.Dataset(x, label=y), num_boost_round=rounds)
            forecast = tree.predict(test_x)
        else:
            gp = gpb.GPModel(**spatial_inputs(train, swiss), cov_function="exponential",
                             likelihood="tweedie_fixed_p", likelihood_additional_param=POWER,
                             num_parallel_threads=1, seed=42)
            gp.set_optim_params({"max_num_restarts_lbfgs": 1})
            new_coords = spatial_inputs(output, swiss, prediction=True)
            if method == "spatial_gam":
                gp.fit(y=y, X=design)
                forecast = gp.predict(**new_coords, X_pred=test_design, predict_response=True)["mu"]
            else:
                model = gpb.train(options, gpb.Dataset(x, label=y), num_boost_round=rounds, gp_model=gp)
                forecast = model.predict(test_x, **new_coords)["response_mean"]
        if not np.isfinite(forecast).all() or (forecast <= 0).any():
            raise ValueError(f"{method} returned an invalid predictive mean")
        output[method] = forecast
    return output


def swiss_folds():
    inputs = ROOT / "swiss_manual"
    stations = pd.read_csv(inputs / "stations.csv")
    stations.columns = ["station", "east_km", "north_km", "elevation_m"]
    stations[["east_km", "north_km"]] /= 1000
    stations["fold"] = np.arange(len(stations)) % 5
    observations = pd.read_csv(inputs / "rain.csv").merge(stations, validate="many_to_one")
    observations["day"] = pd.factorize(observations.date, sort=True)[0]
    for fold in range(5):
        yield fold, observations[observations.fold.ne(fold)], observations[observations.fold.eq(fold)]


def gothenburg_folds():
    panel = pd.read_csv(ROOT / "gothenburg/panel.csv.gz", parse_dates=["time"])
    station = panel.drop_duplicates("station").set_index("station")
    xy = station[["east_km", "north_km"]]
    _, sites = connected_components(cdist(xy, xy) < 1, directed=False)
    panel["fold"] = panel.station.map(dict(zip(station.index, sites)))
    historical = panel.time.le(pd.Timestamp("2015-08-01"))
    for fold in sorted(panel.fold.unique()):
        held_out = panel.fold.eq(fold)
        yield fold, panel[historical & ~held_out], panel[~historical & held_out]


def deviance(y, mu, floor=0.0):
    y, mu = np.asarray(y), np.maximum(np.asarray(mu), floor)
    wet_mean = mu > 0
    values = np.zeros(len(y))
    values[~wet_mean & (y > 0)] = np.inf
    root = np.sqrt(mu[wet_mean])
    values[wet_mean] = 4 * (root + y[wet_mean] / root - 2 * np.sqrt(y[wet_mean]))
    return values


def score_rows(subsets, models):
    entries = []
    for label, rows in subsets:
        for name in models:
            errors = rows[name] - rows.mm
            entries.append((label, name, len(rows), rows.station.nunique(), errors.abs().mean(),
                            np.sqrt(np.mean(errors ** 2)), errors.mean(),
                            deviance(rows.mm, rows[name]).mean(), rows.mm.sum(), rows[name].sum()))
    # Tweedie deviance is reported as issued, without a prediction floor. It is infinite when a
    # model issues exactly zero at a wet gauge; floored variants are only in sensitivity.csv.
    return pd.DataFrame(entries, columns=["subset", "model", "n", "stations", "mae", "rmse",
                                         "bias", "deviance", "observed_sum", "predicted_sum"])


def paired(rows, models, swiss):
    day = rows.date if swiss else (rows.time - pd.Timedelta(seconds=1)).dt.date
    counts = rows.groupby(day).size().to_numpy()
    rng = np.random.default_rng(42)
    block = 1 if swiss else 3
    n = len(counts)
    starts = rng.integers(n, size=(5000, int(np.ceil(n / block))))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(5000, -1)[:, :n]
    # MAE is the primary paired score in both studies: it needs no prediction floor.
    losses = {m: (rows[m] - rows.mm).abs().to_numpy() for m in models}
    entries = []
    for model in models:
        if model == "gpboost":
            continue
        delta = losses[model] - losses["gpboost"]
        daily = pd.Series(delta, index=rows.index).groupby(day).sum().to_numpy()
        draws = daily[indices].sum(axis=1) / counts[indices].sum(axis=1)
        entries.append((model, delta.mean(), *np.quantile(draws, [.025, .975])))
    return pd.DataFrame(entries, columns=["comparator", "comparator_minus_gpboost", "lower_95", "upper_95"])


def swiss_sensitivity(rows):
    subsets = [("all", rows), ("nearest_under_50km", rows[rows.distance_km.lt(50)])]
    entries = [
        (label, len(part), floor, model, deviance(part.mm, part[model], floor).mean())
        for label, part in subsets
        for floor in FLOORS
        for model in SWISS_MODELS
    ]
    return pd.DataFrame(entries, columns=["subset", "n", "floor_mm", "model", "deviance"])


def run(study):
    swiss = study == "swiss_manual"
    splits = swiss_folds() if swiss else gothenburg_folds()
    models = SWISS_MODELS if swiss else SENSOR_MODELS
    pieces = []
    for fold, train, test in splits:
        if not set(train.station).isdisjoint(test.station):
            raise ValueError("Held-out gauge appeared in training")
        if not swiss and not train.time.max() < test.time.min():
            raise ValueError("Radar and link study requires an out-of-time test")
        pieces.append(fit_fold(train, test, swiss))
        print(f"{study}: finished fold {fold}", flush=True)
    key = "date" if swiss else "time"
    rows = pd.concat(pieces).sort_values([key, "station"])
    if rows.duplicated([key, "station"]).any():
        raise ValueError("Gauge appeared twice in test predictions")
    subsets = [("all", rows)]
    if swiss:
        bands = pd.cut(rows.distance_km, [0, 10, 25, 50, np.inf], right=False)
        subsets.extend((str(band), part) for band, part in rows.groupby(bands, observed=True))
    else:
        subsets.extend((("heavy_5mm", rows[rows.mm.ge(5)]), ("dry", rows[rows.mm.eq(0)])))
    output = ROOT / study
    score_rows(subsets, models).to_csv(output / "scores.csv", index=False)
    paired(rows, models, swiss).to_csv(output / "paired.csv", index=False)
    if swiss:
        swiss_sensitivity(rows).to_csv(output / "sensitivity.csv", index=False)
    details = ["distance_km"] if swiss else ["radar", "attenuation", "attenuation_peak"]
    columns = list(dict.fromkeys([key, "station", "fold", "mm", *details, *models]))
    rows[columns].to_csv(output / "predictions.csv.gz", index=False,
                         compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("study", choices=["swiss_manual", "gothenburg"])
    run(parser.parse_args().study)
