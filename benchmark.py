"""Evaluate fixed models on paired same-day station holdouts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import hashlib
import time

import gpboost as gpb
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.optimize import minimize_scalar
from scipy.special import expit, gammaln, logsumexp, ndtr, ndtri

ROOT = Path(__file__).resolve().parent
FEATURES = ["x_km", "y_km", "elevation_m"]
MODELS = (
    "IDW", "Gaussian GP", "Sqrt Gaussian GP", "Gaussian GPBoost",
    "Tweedie trees", "Tweedie GP", "Tweedie GPBoost", "Hurdle trees", "Hurdle spatial GP",
)
# The GP fitted with a censored likelihood was added after the main runs; it is run with --models.
ALL_MODELS = MODELS + ("Censored GP",)
CENSORED = "zero_censored_power_transformed_normal"
POWER = 1.5
DRAWS = 1024
TREE = dict(verbosity=-1, num_threads=1, learning_rate=0.07, max_depth=3, num_leaves=7,
            min_data_in_leaf=8, min_data_in_bin=2, feature_pre_filter=False, seed=135)
ROUNDS = 40
THRESHOLDS = (1, 5, 10, 20)
FOLDS = 5


def fit_gp(train_x, y, test_x, likelihood, boosted, trend=False, power=POWER, stabilized=False,
           cov_pars=None, sample_seed=None, fix_aux=False):
    """Fit a GPBoost model (gpb.train with a GPModel, or a GPModel alone) and predict the latent.

    Returns the latent posterior mean and variance at the test sites, the likelihood's auxiliary
    parameters and, with sample_seed, DRAWS latent posterior samples drawn by GPBoost itself.

    likelihood "censored" is GPBoost's zero-censored power-transformed normal, Y = max(0, X)^lambda
    with X ~ N(latent, sigma^2), whose auxiliary parameters sigma and lambda are always estimated.
    With pooled cov_pars (marginal variance, range, sigma, lambda) only the range is fixed, as for
    the Gaussian GPs: the variances on the transformed scale change with each day's wetness. With
    fix_aux, all four are fixed and only the coefficients of the mean are estimated.
    """
    censored = likelihood == "censored"
    if censored:
        likelihood = CENSORED
    spatial = train_x[:, :2] / 100
    new_spatial = test_x[:, :2] / 100
    options = {"likelihood_additional_param": power} if likelihood == "tweedie_fixed_p" else {}
    # likelihood "tweedie" lets GPBoost estimate the power p jointly with the dispersion.
    gp = gpb.GPModel(gp_coords=spatial, cov_function="matern", cov_fct_shape=1.5,
                     likelihood=likelihood, num_parallel_threads=1, seed=sample_seed or 0, **options)
    sampling = dict(sample_posterior=True, num_post_samples=DRAWS) if sample_seed is not None else {}
    optimization = {"maxit": 150}
    if cov_pars is not None and not stabilized:
        # Kernel parameters pooled over the training gauges of the other dates. Log- and logit-scale
        # variances are comparable across days, so they are fixed with the range. Gaussian variances
        # are in squared millimetres and change with each day's wetness, so only the range is fixed.
        if likelihood == "gaussian":
            spread = max(float(np.var(y)), 0.01)
            optimization.update(init_cov_pars=[spread / 2, spread / 2, cov_pars[-1]],
                                estimate_cov_par_index=[1, 1, 0])
        elif censored:
            optimization.update(init_cov_pars=list(cov_pars[:2]), estimate_cov_par_index=[0 if fix_aux else 1, 0],
                                init_aux_pars=list(cov_pars[2:]), estimate_aux_pars=not fix_aux)
        else:
            optimization.update(init_cov_pars=list(cov_pars), estimate_cov_par_index=[0] * len(cov_pars))
    elif stabilized:
        # Fix the kernel using training coordinates and responses only.
        distances = pdist(spatial)
        spatial_range = max(float(np.median(distances)) / 2, 0.01)
        if likelihood == "gaussian":
            spread = max(float(np.var(y)), 0.01)
            optimization.update(init_cov_pars=[spread / 2, spread / 2, spatial_range],
                                estimate_cov_par_index=[0, 0, 0])
        elif censored:
            # Square-root scale as a start: half of the variance of sqrt(y) each for the field and
            # the noise. sigma and lambda are still estimated.
            spread = max(float(np.var(np.sqrt(y))), 0.01)
            optimization.update(init_cov_pars=[spread / 2, spatial_range], estimate_cov_par_index=[0, 0],
                                init_aux_pars=[np.sqrt(spread / 2), 2.0])
        else:
            optimization.update(init_cov_pars=[1.0, spatial_range], estimate_cov_par_index=[0, 0])
    gp.set_optim_params(optimization)
    if boosted:
        booster = gpb.train(TREE, gpb.Dataset(train_x, label=y), gp_model=gp, num_boost_round=ROUNDS)
        lat = booster.predict(test_x, gp_coords_pred=new_spatial, pred_latent=True, predict_var=True, **sampling)
        center = lat["fixed_effect"] + lat["random_effect_mean"]
        variance = lat["random_effect_cov"]
    else:
        fixed = np.ones((len(train_x), 1))
        new_fixed = np.ones((len(test_x), 1))
        if trend:
            # Linear trend in every non-coordinate covariate (elevation, terrain, reanalysis).
            covariates = train_x[:, 2:]
            center_cov = covariates.mean(axis=0)
            scale_cov = np.maximum(covariates.std(axis=0), 1e-6)
            keep = covariates.std(axis=0) > 1e-9
            fixed = np.column_stack((fixed, ((covariates - center_cov) / scale_cov)[:, keep]))
            new_fixed = np.column_stack((new_fixed, ((test_x[:, 2:] - center_cov) / scale_cov)[:, keep]))
        gp.fit(y=y, X=fixed)
        lat = gp.predict(gp_coords_pred=new_spatial, X_pred=new_fixed, predict_var=True, predict_response=False,
                         **sampling)
        center, variance = lat["mu"], lat["var"]
    variance = np.maximum(variance, 0)
    draws = None
    if sample_seed is not None:
        draws = np.asarray(lat["posterior_samples"], dtype=float).reshape(len(test_x), DRAWS).T
    if likelihood == "gaussian":
        noise = gp.get_cov_pars(format_pandas=False)[0]
        return center, variance + noise, noise, draws
    aux = gp.get_aux_pars(format_pandas=False)
    if censored:
        return center, variance, (float(aux[0]), float(aux[1])), draws
    if likelihood == "tweedie":
        return center, variance, (float(aux[0]), float(aux[1])), draws
    if likelihood == "tweedie_fixed_p":
        return center, variance, (float(aux[0]), power), draws
    return center, variance, None if aux is None else float(aux[0]), draws


def fit_trees(x, y, new_x, objective, predict_train=False, power=POWER):
    """Fit boosted trees. With predict_train, also return cross-fitted training predictions.

    In-sample predictions of a boosted ensemble are overfit, so dispersion estimated from them
    is biased low and the predictive distribution too narrow. Each training gauge's prediction
    instead comes from a model fit without the fold that contains it.
    """
    opts = {"tweedie_variance_power": power} if objective == "tweedie" else {}
    params = dict(TREE, objective=objective, **opts)
    model = gpb.train(params, gpb.Dataset(x, label=y), num_boost_round=ROUNDS)
    pred = model.predict(new_x, num_threads=1)
    if not predict_train:
        return pred
    folds = np.arange(len(y)) % FOLDS
    np.random.default_rng(len(y)).shuffle(folds)
    held_out = np.empty(len(y))
    for fold in range(FOLDS):
        out = folds == fold
        if objective == "tweedie" and not np.any(y[~out] > 0):
            # Boosting cannot fit an all-zero Tweedie fold. Use the day's mean, a constant model.
            held_out[out] = y.mean()
            continue
        fold_model = gpb.train(params, gpb.Dataset(x[~out], label=y[~out]), num_boost_round=ROUNDS)
        held_out[out] = fold_model.predict(x[out], num_threads=1)
    return pred, held_out


def tweedie_log_density(y, mu, phi, power):
    """Tweedie log density by summing the compound Poisson-Gamma series (Dunn and Smyth, 2005)."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    rate = mu ** (2 - power) / (phi * (2 - power))
    out = -rate
    wet = y > 0
    if wet.any():
        alpha = (2 - power) / (power - 1)
        scale = phi * (power - 1) * mu[wet] ** (power - 1)
        top = float(rate[wet].max())
        events = np.arange(1, int(max(60, top + 12 * np.sqrt(top) + 20)))[:, None]
        terms = (events * np.log(rate[wet]) - gammaln(events + 1) - gammaln(events * alpha)
                 + (events * alpha - 1) * np.log(y[wet]) - events * alpha * np.log(scale) - y[wet] / scale)
        out[wet] = -rate[wet] + logsumexp(terms, axis=0)
    return out


def tweedie_dispersion(y, mu, power):
    """Maximum likelihood dispersion for fixed means, which also fits the probability of zero."""
    mu = np.maximum(mu, 1e-6)
    result = minimize_scalar(lambda log_phi: -tweedie_log_density(y, mu, np.exp(log_phi), power).sum(),
                             bounds=(np.log(1e-3), np.log(1e3)), method="bounded")
    return float(np.exp(result.x))


def tweedie_distribution(rng, eta, var, disp, power=POWER, eta_draws=None):
    """Predictive draws: latent draws (from GPBoost when given), then compound Poisson-Gamma noise."""
    if eta_draws is None:
        eta_draws = rng.normal(eta, np.sqrt(var), size=(DRAWS, len(eta)))
    with np.errstate(over="raise"):
        mean_draws = np.exp(eta_draws)
    if not np.all(np.isfinite(mean_draws)) or not np.isfinite(disp) or disp <= 0:
        raise ValueError("invalid Tweedie parameters")
    rate = mean_draws ** (2 - power) / (disp * (2 - power))
    events = rng.poisson(rate)
    shape = events * (2 - power) / (power - 1)
    scale = disp * (power - 1) * mean_draws ** (power - 1)
    expected = np.exp(eta + var / 2)
    return expected, rng.gamma(shape, scale), np.exp(-rate).mean(axis=0)


def predict(name, x, y, test, rng, power, stabilized=False, pooled=None):
    pooled = pooled or {}
    wet = y > 0
    if np.ptp(y) < 1e-12:
        return (np.full(len(test), y[0]), np.full((DRAWS, len(test)), y[0]),
                np.full(len(test), float(not wet[0])))
    if name == "IDW":
        distance = cdist(test[:, :2], x[:, :2])
        close = np.argsort(distance, axis=1)[:, :min(12, len(y))]
        values = y[close]
        weights = np.maximum(np.take_along_axis(distance, close, axis=1), 0.01) ** -2
        weights /= weights.sum(axis=1, keepdims=True)
        u = rng.random((DRAWS, len(test), 1))
        indices = np.minimum((u > weights.cumsum(axis=1)).sum(axis=2), close.shape[1] - 1)
        return (np.sum(weights * values, axis=1), values[np.arange(len(test)), indices],
                np.clip(np.sum(weights * (values == 0), axis=1), 0, 1))
    if name in {"Gaussian GP", "Sqrt Gaussian GP", "Gaussian GPBoost"}:
        sqrt = name == "Sqrt Gaussian GP"
        eta, var, noise, latent = fit_gp(
            x, np.sqrt(y) if sqrt else y, test, "gaussian", boosted=name == "Gaussian GPBoost",
            trend=name != "Gaussian GPBoost", stabilized=stabilized, sample_seed=int(rng.integers(1, 2 ** 31)),
            cov_pars=pooled.get("sqrt_gaussian" if sqrt else
                                "gaussian_boosted" if name == "Gaussian GPBoost" else "gaussian"))
        std = np.sqrt(np.maximum(var, 1e-12))
        z = eta / std
        probability_positive = ndtr(z)
        density = np.exp(-z ** 2 / 2) / np.sqrt(2 * np.pi)
        # GPBoost's latent posterior samples plus the estimated Gaussian noise, censored at zero.
        draws = np.maximum(latent + rng.normal(0, np.sqrt(noise), size=latent.shape), 0)
        if sqrt:
            expected = (eta ** 2 + var) * probability_positive + eta * std * density
            return expected, draws ** 2, 1 - probability_positive
        expected = eta * probability_positive + std * density
        return expected, draws, 1 - probability_positive
    if name == "Tweedie trees":
        # A tree baseline, not a boosted GP: it keeps the fixed power (1.5 unless --power is given).
        tree_power = POWER if power is None else power
        test_mean, train_mean = fit_trees(x, y, test, "tweedie", predict_train=True, power=tree_power)
        phi = tweedie_dispersion(y, train_mean, tree_power)
        return tweedie_distribution(rng, np.log(test_mean), np.zeros(len(test)), phi, tree_power)
    if name == "Hurdle trees":
        if min(wet.sum(), (~wet).sum()) < 8:
            p_wet = np.full(len(test), wet.mean())
        else:
            p_wet = fit_trees(x, wet.astype(int), test, "binary")
        amounts = y[wet]
        if len(amounts) < 16:
            wet_test = np.full(len(test), amounts.mean())
            wet_train = np.full(len(amounts), amounts.mean())
        else:
            wet_test, wet_train = fit_trees(x[wet], amounts, test, "gamma", predict_train=True)
        # Pearson estimate from cross-fitted means (see fit_trees).
        phi = max(np.mean(((amounts - wet_train) / wet_train) ** 2), 1e-4)
        samples = rng.gamma(1 / phi, phi * wet_test, size=(DRAWS, len(test)))
        samples *= rng.uniform(size=samples.shape) < p_wet
        return p_wet * wet_test, samples, 1 - p_wet
    if name == "Hurdle spatial GP":
        shape = (DRAWS, len(test))
        if min(wet.sum(), (~wet).sum()) < 8:
            p_wet = np.full(len(test), wet.mean())
        else:
            eta, var, _, _ = fit_gp(x, wet.astype(float), test, "bernoulli_logit",
                                 boosted=False, trend=True, stabilized=stabilized,
                                 cov_pars=pooled.get("bernoulli"))
            p_wet = expit(rng.normal(eta, np.sqrt(var), size=shape)).mean(axis=0)
        amounts = y[wet]
        if len(amounts) < 16 or np.ptp(amounts) < 1e-12:
            mean_wet = np.full(len(test), amounts.mean())
            shape_param = 1 / max(np.mean((amounts / amounts.mean() - 1) ** 2), 1e-4)
            draws_wet_mean = mean_wet
        else:
            eta, var, shape_param, _ = fit_gp(x[wet], amounts, test, "gamma", boosted=False,
                                           trend=True, stabilized=stabilized, cov_pars=pooled.get("gamma"))
            with np.errstate(over="raise"):
                mean_wet = np.exp(eta + var / 2)
                draws_wet_mean = np.exp(rng.normal(eta, np.sqrt(var), size=shape))
        wet_samples = rng.gamma(shape_param, draws_wet_mean / shape_param, size=shape)
        wet_samples *= rng.random(shape) < p_wet
        return p_wet * mean_wet, wet_samples, 1 - p_wet
    if name == "Censored GP":
        # Fitted with the censored likelihood, so dry gauges enter as X <= 0 rather than as observed
        # zeros (Sigrist, Kuensch and Stahel, 2012). Linear trend in the covariates, like the other GPs.
        kernel = pooled.get("censored")
        if wet.all():
            # Without a dry training gauge nothing is censored, and the likelihood is that of a
            # Gaussian GP for y^(1 / lambda). GPBoost's censored likelihood needs a zero, so that
            # Gaussian GP is fitted with lambda fixed at its pooled value (2 without one).
            exponent = 2.0 if kernel is None or stabilized else kernel[3]
            eta, var, noise, latent = fit_gp(
                x, y ** (1 / exponent), test, "gaussian", boosted=False, trend=True, stabilized=stabilized,
                cov_pars=None if kernel is None else kernel[1:2], sample_seed=int(rng.integers(1, 2 ** 31)))
            var, sigma = var - noise, np.sqrt(noise)
        else:
            # sigma and lambda describe the wet amounts and are not identified from a handful of wet
            # gauges, so below the threshold of the hurdle models they keep their pooled values.
            eta, var, (sigma, exponent), latent = fit_gp(
                x, y, test, "censored", boosted=False, trend=True, stabilized=stabilized,
                cov_pars=kernel, sample_seed=int(rng.integers(1, 2 ** 31)), fix_aux=wet.sum() < 16)
        draws = np.maximum(latent + rng.normal(0, sigma, size=latent.shape), 0) ** exponent
        scale = np.sqrt(var + sigma ** 2)
        # Mean of max(0, X)^lambda, X ~ N(eta, scale^2), on a fixed grid of normal quantiles.
        grid = ndtri((np.arange(4000) + 0.5) / 4000)[:, None]
        expected = np.mean(np.maximum(eta + scale * grid, 0) ** exponent, axis=0)
        return expected, draws, ndtr(-eta / scale)
    if name in {"Tweedie GP", "Tweedie GPBoost"}:
        family = "tweedie_boosted" if name == "Tweedie GPBoost" else "tweedie"
        if power is None:
            # GPBoost estimates p: on the other dates' training gauges when kernels are pooled (then
            # fixed here, with the dispersion still estimated), otherwise on this day's gauges.
            pooled_power = pooled.get(f"{family}_power") if not stabilized else None
            likelihood, fit_power = ("tweedie_fixed_p", pooled_power) if pooled_power else ("tweedie", None)
        else:
            likelihood, fit_power = "tweedie_fixed_p", power
        eta, var, (phi, p), latent = fit_gp(
            x, y, test, likelihood, boosted=name == "Tweedie GPBoost", trend=name == "Tweedie GP",
            power=fit_power, stabilized=stabilized, cov_pars=pooled.get(family),
            sample_seed=int(rng.integers(1, 2 ** 31)))
        return tweedie_distribution(rng, eta, var, phi, p, eta_draws=latent)
    raise ValueError(f"Unknown model {name}")


def seed(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")


def split_day(key, day):
    if "sic_split" in day:
        mask = day.sic_split.eq("train").to_numpy()
        yield "original", 0, day[mask], day[~mask]
        return
    if len(day) < 30:
        return
    day = day.sort_values("station").reset_index(drop=True)
    xy = day[FEATURES[:2]].to_numpy()
    n_test = round(0.25 * len(day))
    for scenario in ("scattered", "spatial_gap"):
        for repeat in range(3):
            selected = np.random.default_rng(seed(f"{key}|{scenario}|{repeat}"))
            # Keys include station IDs rather than observed precipitation or missingness.
            priority = np.array([seed(f"{st}|{repeat}") for st in day.station])
            if scenario == "scattered":
                test_order = np.argsort(priority)
            else:
                anchor = xy[np.argmin(priority)]
                test_order = np.argsort(np.sum((xy - anchor) ** 2, axis=1))
            test = test_order[:n_test]
            train = test_order[n_test:]
            for density in ("standard", "sparse"):
                train_subset = train if density == "standard" else np.sort(
                    selected.choice(train, size=max(15, len(train) // 2), replace=False))
                yield f"{scenario}_{density}", repeat, day.iloc[train_subset], day.iloc[test]


def check_prediction(mean, samples, p_zero, limit):
    if not all(np.all(np.isfinite(a)) for a in (mean, samples, p_zero)):
        raise ValueError("nonfinite predictive output")
    if np.any(mean < -1e-9) or np.any(p_zero < 0) or np.any(p_zero > 1):
        raise ValueError("invalid predictive output")
    if np.any(mean > limit) or np.any(np.mean(samples > 4 * limit, axis=0) > 0.01):
        raise ValueError("excessive predictive mean or upper tail")


FIT_ERRORS = (gpb.basic.GPBoostError, ValueError, FloatingPointError, RuntimeError)


# Kernel families shared by models when hyperparameters are pooled across dates.
POOLED_FAMILIES = {
    "Gaussian GP": ("gaussian",), "Gaussian GPBoost": ("gaussian_boosted",), "Sqrt Gaussian GP": ("sqrt_gaussian",),
    "Tweedie GP": ("tweedie",), "Tweedie GPBoost": ("tweedie_boosted",), "Hurdle spatial GP": ("bernoulli", "gamma"),
    "Censored GP": ("censored",),
}
FAMILIES = ("gaussian", "sqrt_gaussian", "tweedie", "bernoulli", "gamma", "gaussian_boosted", "tweedie_boosted",
            "censored")


def pooled_kernel(frames, family, power, features=FEATURES, notes=None):
    """Fit one kernel to independent same-day fields with day-specific intercepts and covariate slopes.

    For the boosted families ("*_boosted") the kernel is estimated jointly with a tree ensemble on the
    same features the GPBoost model uses, plus each day's mean training response as a day-level feature
    so the trees can absorb day-to-day level changes. A GPBoost model then gets a kernel that matches
    its own tree mean, rather than one that also had to absorb what a linear trend misses.

    A covariate that is constant on a date gets no slope for that date, which leaves an all-zero
    column in the design. Gaussian fits tolerate it, but it can make a non-Gaussian fit fail at its
    starting values. A failed fit is therefore refitted without such columns (the same model), and
    the error of the first attempt is appended to notes. Fits that succeed are unchanged.
    """
    boosted = family.endswith("_boosted")
    family = family.removesuffix("_boosted")
    rows = []
    for frame in frames:
        y = frame.rain_mm.to_numpy()
        wet = y > 0
        if family == "bernoulli":
            if min(wet.sum(), (~wet).sum()) < 8:
                continue
            rows.append((frame, wet.astype(float)))
        elif family == "gamma":
            if wet.sum() >= 16 and np.ptp(y[wet]) > 1e-12:
                rows.append((frame[wet], y[wet]))
        elif family in ("tweedie", "censored"):
            if wet.sum() >= 3:
                rows.append((frame, y))
        elif np.ptp(y) > 1e-12:
            rows.append((frame, np.sqrt(y) if family == "sqrt_gaussian" else y))
    if len(rows) < 5:
        return None
    count = len(rows)
    extra = list(features[2:])
    blocks, labels, coords, clusters = [], [], [], []
    for index, (frame, response) in enumerate(rows):
        covariates = frame[extra].to_numpy(dtype=float)
        block = np.zeros((len(frame), (1 + len(extra)) * count))
        block[:, 0] = 1
        if index:
            block[:, index] = 1
        spread = covariates.std(axis=0)
        for column in range(len(extra)):
            if spread[column] > 1e-9:
                block[:, count * (1 + column) + index] = (
                    covariates[:, column] - covariates[:, column].mean()) / spread[column]
        blocks.append(block)
        labels.append(response)
        coords.append(frame[FEATURES[:2]].to_numpy() / 100)
        clusters.append(np.full(len(frame), index))
    likelihood = {"gaussian": "gaussian", "sqrt_gaussian": "gaussian",
                  "tweedie": "tweedie" if power is None else "tweedie_fixed_p",
                  "bernoulli": "bernoulli_logit", "gamma": "gamma", "censored": CENSORED}[family]
    options = {"likelihood_additional_param": power} if likelihood == "tweedie_fixed_p" else {}

    def new_model():
        model = gpb.GPModel(gp_coords=np.vstack(coords), cluster_ids=np.concatenate(clusters),
                            cov_function="matern", cov_fct_shape=1.5, likelihood=likelihood,
                            num_parallel_threads=1, **options)
        model.set_optim_params({"maxit": 150})
        return model

    gp = new_model()
    if boosted:
        # Day-specific levels enter as a fixed offset (log mean for Tweedie), so the trees and the
        # kernel only describe within-day variation, as in a single-day GPBoost fit.
        levels = np.concatenate([np.full(len(r), np.log(max(r.mean(), 1e-3)) if family == "tweedie"
                                         else r.mean()) for _, r in rows])
        tree_x = np.vstack([frame[features].to_numpy(dtype=float) for frame, _ in rows])
        data = gpb.Dataset(tree_x, label=np.concatenate(labels), init_score=levels)
        gpb.train(dict(TREE, boost_from_average=False), data, gp_model=gp, num_boost_round=ROUNDS)
    else:
        design = np.vstack(blocks)
        try:
            gp.fit(y=np.concatenate(labels), X=design)
        except FIT_ERRORS as error:
            used = design.any(axis=0)
            if used.all():
                raise
            if notes is not None:
                notes.append(f"refitted without {int(np.sum(~used))} all-zero slope columns after: {error}")
            gp = new_model()
            gp.fit(y=np.concatenate(labels), X=design[:, used])
    pars = np.asarray(gp.get_cov_pars(format_pandas=False), dtype=float)
    if not np.all(np.isfinite(pars)) or np.any(pars <= 0):
        raise ValueError("invalid pooled kernel parameters")
    estimated_power = float(gp.get_aux_pars(format_pandas=False)[1]) if likelihood == "tweedie" else None
    if family == "censored":
        # sigma and lambda follow the kernel, so that fit_gp can start from them.
        aux = np.asarray(gp.get_aux_pars(format_pandas=False), dtype=float)
        if not np.all(np.isfinite(aux)) or np.any(aux <= 0):
            raise ValueError("invalid pooled censored parameters")
        pars = np.concatenate((pars, aux))
    return pars.tolist(), count, estimated_power


def run_pooled(job):
    """Kernel parameters for one date from the training gauges of every other date."""
    key, date, scenario, repeat, frames, power, features, families = job
    pooled, rows, failures = {}, [], []
    for family in families:
        notes = []
        try:
            result = pooled_kernel(frames, family, power, features, notes)
        except FIT_ERRORS as error:
            failures.append((key, date, scenario, repeat, f"pooled {family}", "pooled", str(error)))
            continue
        # A first attempt that failed before a successful refit (see pooled_kernel).
        failures.extend((key, date, scenario, repeat, f"pooled {family}", "pooled_initial", note)
                        for note in notes)
        if result is None:
            continue
        pooled[family], count, estimated_power = result
        if estimated_power is not None:
            pooled[f"{family}_power"] = estimated_power
        # Variance and range; the censored kernel also carries sigma and lambda (see pooled_kernel).
        kernel = pooled[family]
        variance_range, aux = (kernel[:2], kernel[2:]) if family == "censored" else (kernel[-2:], [None, None])
        rows.append((key, date, scenario, repeat, family, count, *variance_range, estimated_power, *aux))
    return (key, date, scenario, repeat), pooled, rows, failures


def run_one(job):
    key, date, scenario, repeat, train, test, models, power, unguarded, pooled, features = job
    x, z = train[features].to_numpy(dtype=float), test[features].to_numpy(dtype=float)
    y, observed = train.rain_mm.to_numpy(), test.rain_mm.to_numpy()
    nearest = cdist(z[:, :2], x[:, :2]).min(axis=1)
    dry = float(np.mean(y == 0))
    values, failures = [], []
    weights = 2 * np.arange(1, DRAWS + 1) - DRAWS - 1
    for name in models:
        start = time.perf_counter()
        rng_seed = seed(f"{key}|{date}|{scenario}|{repeat}|{name}")
        limit = np.inf if unguarded else max(250, 3 * y.max())
        status = "pooled" if any(f in pooled for f in POOLED_FAMILIES.get(name, ())) else "direct"
        try:
            mean, samples, p_zero = predict(name, x, y, z, np.random.default_rng(rng_seed), power,
                                            pooled=pooled)
            check_prediction(mean, samples, p_zero, limit)
        except FIT_ERRORS as error:
            failures.append((key, date, scenario, repeat, name, "initial", str(error)))
            if unguarded:
                continue
            try:
                if "GP" not in name:
                    raise ValueError("no fixed-kernel refit for this model")
                status = "fixed_kernel"
                mean, samples, p_zero = predict(name, x, y, z, np.random.default_rng(rng_seed), power,
                                                stabilized=True)
                check_prediction(mean, samples, p_zero, limit)
            except FIT_ERRORS as retry_error:
                failures.append((key, date, scenario, repeat, name, "refit", str(retry_error)))
                status = "IDW_fallback"
                mean, samples, p_zero = predict("IDW", x, y, z, np.random.default_rng(rng_seed), power)
        crps = np.abs(samples - observed).mean(axis=0) - weights @ np.sort(samples, axis=0) / DRAWS ** 2
        exceed = np.stack([np.mean(samples >= t, axis=0) for t in THRESHOLDS], axis=1)
        elapsed = time.perf_counter() - start
        for row in zip(test.station, observed, mean, p_zero, crps, nearest, exceed):
            station, actual, forecast, p, score, km, probabilities = row
            values.append((key, date, scenario, repeat, name, station, actual, forecast, p, score,
                           km, dry, len(train), elapsed, status, *probabilities))
    return values, failures


PROBABILITY_SCORES = ["brier"] + [f"brier_{t}mm" for t in THRESHOLDS]


def add_scores(frame):
    """Per-evaluation scores. Brier scores: P(exactly 0 mm) and P(at least t mm) for each threshold."""
    frame = frame.copy()
    frame["abs_error"] = (frame.mean_mm - frame.rain_mm).abs()
    frame["sq_error"] = frame.abs_error ** 2
    frame["brier"] = (frame.p_zero - frame.rain_mm.eq(0)) ** 2
    for t in THRESHOLDS:
        frame[f"brier_{t}mm"] = (frame[f"p_ge_{t}mm"] - frame.rain_mm.ge(t)) ** 2
    obs = frame.rain_mm.to_numpy()
    mean = frame.mean_mm.clip(lower=1e-6).to_numpy()
    frame["tweedie_deviance"] = 2 * (obs ** (2 - POWER) / ((1 - POWER) * (2 - POWER))
        - obs * mean ** (1 - POWER) / (1 - POWER) + mean ** (2 - POWER) / (2 - POWER))
    frame["wet_mae"] = frame.abs_error.where(frame.rain_mm.gt(0))
    frame["heavy_mae"] = frame.abs_error.where(frame.rain_mm.ge(10))
    return frame


def zero_calibration(frame, groups, bins=10):
    """Reliability of the predicted probability of zero rain, pooled over evaluations.

    Returns a reliability table (equal-width probability bins) and, per group, the expected
    calibration error (count-weighted mean |forecast - observed frequency|) and the Murphy
    decomposition of the zero-rain Brier score into reliability, resolution and uncertainty.
    """
    frame = frame.assign(dry=frame.rain_mm.eq(0).astype(float),
                         bin=np.minimum((frame.p_zero * bins).astype(int), bins - 1))
    table = frame.groupby(groups + ["bin"]).agg(
        forecast=("p_zero", "mean"), observed=("dry", "mean"), n=("dry", "size")).reset_index()
    rows = []
    for key, part in table.groupby(groups):
        total = part.n.sum()
        base = np.average(part.observed, weights=part.n)
        rows.append((*key, total, np.average((part.forecast - part.observed).abs(), weights=part.n),
                     np.average((part.forecast - part.observed) ** 2, weights=part.n),
                     np.average((part.observed - base) ** 2, weights=part.n), base * (1 - base)))
    summary = pd.DataFrame(rows, columns=groups + ["evaluations", "zero_ece", "zero_reliability",
                                                   "zero_resolution", "zero_uncertainty"])
    return table, summary


def summarize(pred, models=MODELS):
    index = ["dataset", "date", "scenario", "repeat", "station"]
    sizes = pred.groupby(index).model.transform("nunique")
    complete = add_scores(pred[sizes.eq(len(models))])
    extra = {metric: (metric, "mean") for metric in PROBABILITY_SCORES[1:]}
    by_day = complete.groupby(["dataset", "scenario", "model", "date"]).agg(
        mae=("abs_error", "mean"), mse=("sq_error", "mean"), crps=("crps", "mean"),
        brier=("brier", "mean"), deviance=("tweedie_deviance", "mean"),
        wet_mae=("wet_mae", "mean"), heavy_mae=("heavy_mae", "mean"), n=("station", "size"),
        median_nearest_km=("nearest_km", "median"), **extra,
    ).reset_index()
    groups = ["dataset", "scenario", "model"]
    out = by_day.groupby(groups).agg(
        days=("date", "size"), evaluations=("n", "sum"), mae=("mae", "mean"), mse=("mse", "mean"),
        crps=("crps", "mean"), brier=("brier", "mean"), deviance=("deviance", "mean"),
        wet_mae=("wet_mae", "mean"), heavy_mae=("heavy_mae", "mean"),
        median_nearest_km=("median_nearest_km", "median"), **extra,
    ).reset_index()
    out["rmse"] = np.sqrt(out.pop("mse"))
    reliability, calibration = zero_calibration(complete, groups)
    out = out.merge(calibration.drop(columns="evaluations"), on=groups)
    comparisons = []
    for (dataset, scenario), frame in by_day.groupby(groups[:2]):
        for metric in ("crps", "mae", "mse", *PROBABILITY_SCORES):
            pivot = frame.pivot(index="date", columns="model", values=metric)
            if "Tweedie GPBoost" not in pivot:
                continue
            focal = pivot["Tweedie GPBoost"]
            for model in pivot.drop(columns="Tweedie GPBoost"):
                diff = (focal - pivot[model]).dropna().to_numpy()
                lower = upper = np.nan
                if len(diff) > 1:
                    rng = np.random.default_rng(seed(f"{dataset}|{scenario}|{metric}|{model}"))
                    average = rng.choice(diff, size=(4000, len(diff)), replace=True).mean(axis=1)
                    lower, upper = np.quantile(average, [0.025, 0.975])
                comparisons.append((dataset, scenario, metric, model, len(diff), diff.mean(), lower, upper))
    comparisons = pd.DataFrame(comparisons, columns=["dataset", "scenario", "metric", "baseline", "days",
                                                     "difference", "lower_95", "upper_95"])
    complete["weather"] = np.select(
        [complete.train_dry_fraction.ge(.75), complete.train_dry_fraction.lt(.25)],
        ["mostly dry", "mostly wet"], default="mixed")
    regime_daily = complete.groupby(groups + ["weather", "date"]).agg(
        crps=("crps", "mean"), brier=("brier", "mean"), mae=("abs_error", "mean"),
        evaluations=("station", "size"))
    regime = regime_daily.groupby(groups + ["weather"]).agg(
        days=("crps", "size"), crps=("crps", "mean"), brier=("brier", "mean"),
        mae=("mae", "mean"), evaluations=("evaluations", "sum")).reset_index()
    return out, by_day, comparisons, regime, reliability


# Covariate sets built by data/collect/covariates.py. Terrain is static per gauge, ERA5 is per gauge and date.
# The radar sets are built by data/collect/collect_radar.py for the panels in data/radar_panels: log(1 + radar
# 24-hour rainfall) over the window that matches each gauge's reading, and the radar quality index.
COVARIATES = {
    "terrain": ["slope_deg", "northness", "eastness", "tpi_2km", "tpi_10km", "relief_10km"],
    "era5": ["era5_mm_prev", "era5_mm_next"],
    "radar": ["radar_log_prev"],
    "radar_quality": ["radar_quality_prev"],
}
# Covariate sets stored in another set's table.
COVARIATE_TABLES = {"radar_quality": "radar"}


def add_covariates(data, key, names, folder):
    for name in names:
        table = pd.read_csv(folder / f"{COVARIATE_TABLES.get(name, name)}.csv").query("dataset == @key")
        table = table[[c for c in table if c in ("station", "date") or c in COVARIATES[name]]]
        on = ["station", "date"] if "date" in table else ["station"]
        merged = data.merge(table, on=on, how="left", validate="many_to_one")
        if merged[COVARIATES[name]].isna().any().any():
            raise ValueError(f"missing {name} covariates for {key}")
        data = merged
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--scenario", nargs="+")
    parser.add_argument("--power", type=float, default=None,
                        help="fix the Tweedie power of the Tweedie GP models; by default GPBoost estimates it")
    parser.add_argument("--unguarded", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--data", type=Path, default=ROOT / "data",
                        help="folder of panel CSVs, with covariate tables in its covariates/ subfolder")
    parser.add_argument("--pooled", action="store_true",
                        help="fix GP kernel parameters at values pooled over the other dates' training gauges")
    parser.add_argument("--covariates", nargs="+", choices=sorted(COVARIATES), default=[],
                        help="add covariate sets from data/covariates to every model that uses covariates")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=list(MODELS),
                        help="fit only these models (each model draws from its own random stream, so the "
                             "results of a model do not depend on which others are run)")
    args = parser.parse_args()
    models = [name for name in ALL_MODELS if name in args.models]
    features = FEATURES + [column for name in args.covariates for column in COVARIATES[name]]
    jobs = []
    for path in sorted(args.data.glob("*.csv")):
        key = path.stem
        if args.only and key not in args.only:
            continue
        data = pd.read_csv(path)
        if args.covariates:
            if key == "swiss_sic97":
                continue  # SIC97 has no georeferenced coordinates for covariate extraction.
            data = add_covariates(data, key, args.covariates, args.data / "covariates")
        for date, day in data.groupby("date", sort=True):
            for scenario, repeat, train, test in split_day(key, day):
                if not args.scenario or scenario in args.scenario:
                    jobs.append([key, date, scenario, repeat, train, test, models, args.power,
                                 args.unguarded, {}, features])
    if not jobs:
        parser.error("No data tables match the requested input")
    predictions, errors, kernels = [], [], []
    if args.pooled:
        trains = {}
        for key, date, scenario, repeat, train, *_ in jobs:
            trains.setdefault((key, scenario, repeat), {})[date] = train
        families = [family for family in FAMILIES
                    if any(family in POOLED_FAMILIES.get(name, ()) for name in models)]
        pooled_jobs = [(key, date, scenario, repeat,
                        [frame for other, frame in trains[key, scenario, repeat].items() if other != date],
                        args.power, features, families) for key, date, scenario, repeat, *_ in jobs]
        print(f"{len(pooled_jobs)} pooled kernel jobs", flush=True)
        with ProcessPoolExecutor(args.workers) as pool:
            pooled = {}
            for job_key, kernel, rows, failures in pool.map(run_pooled, pooled_jobs, chunksize=4):
                pooled[job_key] = kernel
                kernels.extend(rows)
                errors.extend(failures)
        for job in jobs:
            job[-2] = pooled[tuple(job[:4])]
    print(f"{len(jobs)} split-day jobs", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for index, (rows, failures) in enumerate(pool.map(run_one, jobs), start=1):
            predictions.extend(rows)
            errors.extend(failures)
            if index % 60 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} split-day jobs, {len(errors)} model failures", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pred = pd.DataFrame(predictions, columns=["dataset", "date", "scenario", "repeat", "model", "station",
                                              "rain_mm", "mean_mm", "p_zero", "crps", "nearest_km",
                                              "train_dry_fraction", "n_train", "seconds", "status",
                                              *(f"p_ge_{t}mm" for t in THRESHOLDS)])
    error = pd.DataFrame(errors, columns=["dataset", "date", "scenario", "repeat", "model", "stage", "error"])
    pred.to_csv(args.output / "predictions.csv.gz", index=False, float_format="%.8g",
                compression={"method": "gzip", "mtime": 0})
    error.to_csv(args.output / "failures.csv", index=False)
    if args.pooled:
        pd.DataFrame(kernels, columns=["dataset", "date", "scenario", "repeat", "family", "pooled_days",
                                       "variance", "range_100km", "tweedie_power",
                                       "censored_sigma", "censored_lambda"]).to_csv(
            args.output / "pooled_kernels.csv", index=False, float_format="%.7g")
    fit_status = pred.drop_duplicates(["dataset", "date", "scenario", "repeat", "model"])
    fit_status.groupby(["dataset", "scenario", "model", "status"]).size().rename("fits").to_csv(
        args.output / "fit_status.csv")
    summary, days, paired, regime, reliability = summarize(pred, models)
    reliability.to_csv(args.output / "zero_reliability.csv", index=False, float_format="%.7g")
    regime.to_csv(args.output / "weather_regimes.csv", index=False, float_format="%.7g")
    summary.to_csv(args.output / "summary.csv", index=False, float_format="%.7g")
    days.to_csv(args.output / "daily_scores.csv", index=False, float_format="%.7g")
    paired.to_csv(args.output / "paired_differences.csv", index=False, float_format="%.7g")


if __name__ == "__main__":
    main()
