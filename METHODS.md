# Benchmark protocol

## Question

When does jointly fitting a tree ensemble and a latent spatial GP with a
Tweedie likelihood improve same-day interpolation at ungauged sites?
A model receives observed gauge totals at the other stations that day.
This is a spatial reconstruction task, with one independent model fit
per day and split. Dates supply replicate weather situations.

For Tweedie GPBoost the conditional mean is
`exp(tree(x, y, elevation) + spatial_GP(x, y))`.
The conditional variance is `phi * mean**p`. For `1 < p < 2` the
compound Poisson–Gamma distribution has a point mass at zero and a
continuous positive component. GPBoost estimates both the dispersion
and the power p (its `tweedie` likelihood). A Matérn 3/2 GP captures
residual spatial correlation. Its covariance uses horizontal coordinates.

**GPBoost only.** Every GP and boosted-GP model is fit by Fabio Sigrist's
GPBoost library: `gpb.train` with a `gpb.GPModel` for the boosted models,
`gpb.GPModel.fit` for the others, including the pooled kernel fits. The
latent posterior mean, variance and the 1,024 latent posterior samples
used for the predictive draws come from GPBoost's `predict`
(`sample_posterior=True`). The only computation outside GPBoost is turning
those latent samples into rainfall draws for CRPS and the Brier scores:
compound Poisson–Gamma draws with GPBoost's estimated dispersion and p, or
GPBoost's Gaussian noise variance followed by censoring at zero. The
predictive means are GPBoost's response means (`exp(mu + var / 2)` for the
log link). The tree baselines without a GP use GPBoost's tree booster.

**Tweedie power.** With pooled kernels (`--pooled`), p is estimated by
GPBoost on the same pooled fit as the kernel (the other dates' training
gauges, with GPBoost's own trees for Tweedie GPBoost), then fixed in the
same-day fit, whose dispersion is still estimated. With per-day kernels,
GPBoost estimates p and dispersion from each day's gauges; on mostly dry
days the estimate often sits at GPBoost's lower bound of 1.01. Pooled
estimates range from 1.18 (Pacific NW) to 1.50 (Florida, boosted);
`pooled_kernels.csv` lists them. `--power` fixes p instead, for the 1.3
and 1.7 sensitivity runs. Tweedie trees, which have no GP, keep p = 1.5.
Earlier versions fixed p = 1.5 for all models;
`results/estimated_power/` compares the two.

## Holdouts

| Setup | Test stations | Available training stations |
| --- | --- | --- |
| Scattered, standard | 25% of the day’s available gauges chosen by deterministic random station scores | Remaining gauges |
| Scattered, sparse | Same test stations as the standard split | Half of the remaining gauges, with a floor of 15 |
| Spatial gap, standard | Closest 25% to a deterministic randomly scored anchor gauge | Remaining gauges |
| Spatial gap, sparse | Same gap as the standard split | Half of the remaining gauges, with a floor of 15 |

There are three paired masks per date and setup. Station selection uses
coordinates and IDs alone. Changes in available gauges can change a mask
between dates. Days with fewer than 30 available observations would be
skipped. SIC97 uses its original fixed split. The three multi-day panels
all use the same 36 calendar dates, so we report regions separately.

## Models

| Model | Specification |
| --- | --- |
| IDW | 12 nearest available gauges, inverse-square distance weights. The same weights on observed values define its empirical predictive distribution. |
| Gaussian GP | Linear elevation trend and Matérn residuals, with the predictive distribution censored at zero. |
| Sqrt Gaussian GP | Same as Gaussian GP on square-root rainfall, censored at zero before squaring simulated draws and analytically back-transforming the mean. |
| Gaussian GPBoost | Tree mean with a Gaussian Matérn residual and censoring at zero. |
| Tweedie trees | Tweedie boosting with coordinates and elevation, without spatial random effects. Dispersion is the maximum-likelihood value given 5-fold cross-fitted training means (see below). |
| Tweedie GP | Tweedie likelihood (p estimated by GPBoost) with an intercept, linear elevation and a Matérn GP. |
| Tweedie GPBoost | Tweedie likelihood (p estimated by GPBoost) with tree mean and a Matérn GP, fit jointly with GPBoost. |
| Hurdle trees | Separate boosted Bernoulli wet-day and Gamma wet-amount models, with Pearson-based Gamma dispersion from 5-fold cross-fitted wet means. |
| Hurdle spatial GP | Separate Bernoulli and Gamma Matérn GPs, each with linear elevation. The product of the marginal wet probability and wet mean gives the overall predictive mean. |

The two hurdle models use the observed training wet fraction when either
class has fewer than eight observations and a constant positive mean
when fewer than sixteen wet gauges are available. The spatial Gamma model
also uses the constant route for equal wet values. All methods predict
a point mass when every available gauge has an identical total.
Models use fixed settings, no per-model test-set tuning. All tree
models have 40 rounds, learning rate 0.07, maximum depth 3, maximum
7 leaves, and minimum 8 samples per leaf. Boosting uses coordinates and
elevation as covariates in addition to any GP component.

**Covariates (`--covariates`).** `covariates.py` adds two optional sets,
used by every model that takes covariates: the trees in all boosted
models, and the linear trend of every GP model, which then has one
standardized slope per covariate. IDW ignores them.

- `terrain`: from the terrarium DEM tiles on AWS open data (zoom 10,
  about 100 m pixels). Slope and the aspect components northness and
  eastness, each scaled by sin(slope), come from a least-squares plane
  over a 1 km radius. Topographic position is the site elevation minus
  the mean within 2 km and 10 km, and relief is the standard deviation
  within 10 km. The DEM elevation at the gauges matches station
  metadata to a median of 4–5 m.
- `era5`: ERA5 hourly total precipitation (ARCO ERA5 Zarr, 0.25°),
  interpolated bilinearly to each gauge and summed over the 24 hours
  ending at the provider's reading time on the date (06 UTC MeteoSwiss,
  07 local NOAA) and over the following 24 hours. Both windows are given
  because reading times vary between gauges. ERA5 precipitation is a
  model forecast field, so it does not use these gauge readings.

SIC97 has no georeferenced coordinates, so covariate runs omit it.

**Dispersion of the tree baselines.** A boosted ensemble's in-sample
predictions are overfit, so dispersion estimated from in-sample residuals
is too small and its predictive distribution too narrow, with too little
mass at zero. Each training gauge's mean is therefore predicted by a
model fit without its fold (5 folds). Tweedie trees then take the
maximum-likelihood dispersion for those means, using the series form of
the compound Poisson–Gamma density (Dunn and Smyth, 2005). This also
fits the probability of zero, which Pearson moments ignore. A fold with
no wet training gauge uses the day's mean as its prediction. Hurdle
trees keep their Pearson Gamma dispersion, now from cross-fitted wet means.

## Pooled kernel parameters (`--pooled`)

Per-day fits estimate the GP kernel from about 50 gauges, sometimes with
only a handful of wet ones. On such days the log-scale GP variance can be
badly overestimated, and the lognormal mean `exp(eta + var / 2)` then
produces large expected amounts at dry gauges. The `--pooled` option
replaces each day's kernel estimate by one learned from the other dates.

For each dataset, setup, repeat and target date, a single GPBoost model is
fit to the *training* gauges of all other dates of that panel. Each date is
an independent Matérn 3/2 field (`cluster_ids`), with its own intercept and
elevation slope; the kernel parameters are shared. Test gauges and the
target date never enter this fit. The families are Gaussian (raw and
square-root), Tweedie (at the run's power), Bernoulli-logit and Gamma.
Days enter a family's pooled fit under the same minimum counts the
per-day models use (at least three wet gauges for Tweedie, eight of each
class for Bernoulli, sixteen wet gauges for Gamma). At least five
qualifying dates are required, otherwise the day keeps its own estimate.

The same-day model is then fit with these parameters fixed. Log- and
logit-scale variances are comparable across days, so the Tweedie,
Bernoulli and Gamma fits fix both the variance and the range. Gaussian
variances are in squared millimetres and change with each day's wetness,
so the Gaussian fits fix only the range and still estimate their error
and spatial variances. Tweedie dispersion and Gamma shape are still
estimated per day.

Boosted models get their own pooled kernel (families `gaussian_boosted`
and `tweedie_boosted`). A kernel pooled under a linear trend also has to
absorb whatever that trend misses, so its variance is too large for a
model whose trees capture a nonlinear covariate effect. Giving GPBoost
that kernel made it worse than either its tree part or the Tweedie GP in
the first simulation pass. The boosted pooled fit therefore trains the
same tree ensemble jointly with the clustered GP on the other dates, with
each day's level as a fixed offset (log of its mean for Tweedie) so that
trees and kernel only describe within-day variation.
The guard and fixed-kernel fallback are unchanged. SIC97 has a single
date and keeps the per-day fit. Pooled parameters are written to
`pooled_kernels.csv`, and fits with pooled parameters have status
`pooled` in `fit_status.csv`.

## Numerical diagnostic

Some unconstrained GP fits in the pilot produced explosive predictive
means. The primary comparison applies a common training-only check:
nonfinite or invalid output, an expected amount exceeding
`max(250 mm, 3 × maximum observed training amount)`, or more than 1%
of a site's draws above four times that limit. GP models that fail the
check are refit with fixed kernel parameters from training geometry
and amounts. The range is half the median pairwise distance (minimum
1 km). For Gaussian fits the error and spatial variances each take half
the empirical variance (with a floor on total variance). For
non-Gaussian fits the log-scale spatial variance is fixed at one.
Dispersion or Gamma shape can still be estimated. Any second failure
uses the IDW forecast, and all retries are recorded. We also report an
unguarded run. Its aggregation excludes split observations from *all*
models if any of the nine could not return a valid finite prediction.
Finite extreme predictions remain in the unguarded results. Optimization
warnings that still produce valid predictions can remain in either run.

## Scores and uncertainty

- **CRPS** (mm) is the primary predictive-distribution score. Gaussian
  posterior noise and GP predictive uncertainty are propagated.
  Tweedie draws start from GPBoost's latent posterior samples (its
  Laplace approximation) and add compound Poisson–Gamma noise. CRPS
  uses 1,024 seeded draws per prediction and is approximate, especially
  for very heavy-tailed unguarded fits.
- **RMSE and MAE** (mm) score the predictive mean. RMSE is the square root
  of the mean of daily MSEs. Report both because a few very large errors
  can dominate RMSE. **Tweedie deviance** uses a common power of 1.5;
  predicted means are floored at 10⁻⁶ mm for this score.
- **Brier score** measures the probability of exactly zero recorded
  precipitation. **Threshold Brier scores** (`brier_1mm` … `brier_20mm`)
  score the predicted probability of at least 1, 5, 10 and 20 mm, taken
  from the same 1,024 predictive draws as CRPS. Wet-day MAE and
  heavy-day MAE (≥10 mm) describe the errors among observed wet and
  heavy cases.
- **Calibration of the zero-rain probability.** `zero_reliability.csv`
  bins every evaluation's predicted P(0 mm) into ten equal-width bins and
  gives the mean forecast and observed dry frequency per bin. The
  summary adds the expected calibration error `zero_ece` (count-weighted
  mean absolute gap) and the Murphy decomposition of the zero-rain Brier
  score (`zero_reliability`, lower is better; `zero_resolution`, higher is
  better; `zero_uncertainty`). These pool evaluations rather than days.
- Scores average across the station/mask evaluations within each date,
  then weight dates equally. Weather summaries use the training zero
  fraction (mostly dry ≥75%, mostly wet <25%, mixed otherwise).
  Reported weather subgroup splits and thresholds are exploratory.
- Pairwise uncertainty uses 4,000 bootstrap resamples of date-level
  score differences, treating the repeats and stations within dates
  as dependent. Reported 95% intervals are pointwise and exploratory
  across the many comparisons. SIC97 has one event and receives no
  date-level interval.

These experiments cover gauge-only interpolation with three warm-season
regional panels and one historical benchmark. Differences in measurement
windows and missingness, fixed tree settings, the coarse (0.25°) ERA5
covariate, and the pilot-developed numerical rule limit generalization.
Verification on held-out years and weather systems would be needed for a
broader performance claim. The analysis does not benchmark extreme-tail
calibration or the experimental Tweedie normalizer patches.

## References

- Fabio Sigrist (2022), [Gaussian Process Boosting](https://jmlr.org/papers/v23/20-322.html).
- Peter K. Dunn (2004), [Occurrence and quantity of precipitation can be modelled simultaneously](https://doi.org/10.1002/joc.1063).
- Peter K. Dunn and Gordon K. Smyth (2005), [Series evaluation of Tweedie exponential dispersion model densities](https://doi.org/10.1007/s11222-005-4070-y).
- Hans Hersbach et al. (2020), [The ERA5 global reanalysis](https://doi.org/10.1002/qj.3803); accessed through the [ARCO ERA5](https://github.com/google-research/arco-era5) Zarr store.
- Tilezen/Mapzen [terrain tiles](https://registry.opendata.aws/terrain-tiles/) on AWS open data.
- [GPBoost 1.8.0 documentation](https://gpboost.readthedocs.io/en/stable/pythonapi/gpboost.GPModel.html).
