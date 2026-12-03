# Simulation study: when does Tweedie GPBoost win?

`simulate.py` generates daily rainfall fields with known structure, fits every
model of the real-data benchmark with the same fixed settings, guard and
pooled-kernel protocol, and scores them at 50 held-out locations per field.
`report.py` draws the figures and `verdict_table.md`.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python simulation/simulate.py --workers 4 --replicates 40   # about 30 minutes on 4 cores
python simulation/report.py
```

## Design

Each field covers 100 km × 100 km. Gauges are uniform random locations.
Three covariate fields (two informative, one pure noise) are Gaussian
processes with a Gaussian kernel. The latent field is

`eta = intercept + sqrt(r) * g(c1, c2) + sqrt(1 - r) * u(x, y)`,

where `u` is a Matérn 3/2 field with a 25 km range and `g` is the covariate
effect, standardized to unit variance. Rainfall is rounded to 0.1 mm, like the
gauge panels.

| Factor | Levels |
| --- | --- |
| Data-generating family | **Tweedie**: compound Poisson–Gamma with log mean `eta`. **Censored**: `scale * max(eta + noise, 0) ** k`, the classic meta-Gaussian rainfall model that the square-root Gaussian GP matches when k = 2 |
| Share of dry gauges | 20%, 40%, 60%, 80% (intercept found by Monte Carlo) |
| Covariate share r of latent variance | 0, 25%, 50%, 75% |
| Covariate effect g | linear `(c1 + c2) / √2`, or nonlinear: a threshold in c2 times a saturating `tanh(2 c1)`, plus a bounded quadratic in c2 |
| Covariate field range | 15 km (smooth) or 3 km (finer than gauge spacing, like terrain indices) |
| Training gauges | 30, 60, 100, 200 |
| Skewness of wet amounts | Tweedie p = 1.2 / 1.5 / 1.8, or censored k = 1 / 2 / 3. GPBoost estimates p for the Tweedie GP models |

The full dry-share × signal grid uses 100 gauges, moderate skew and 15 km
covariates. Gauge density, skewness and covariate range are varied in slices
at 40% and 80% dry, with no signal or a 50% nonlinear signal (and a 50% linear
signal for the range slice). There are 108 cells and 40 fields per cell.
Kernel parameters for each cell are pooled from 12 independent calibration
fields of the same cell, as the real-data `--pooled` protocol pools other dates.
Each model family, including GPBoost with its own trees, gets its own pooled
kernel (see [METHODS.md](../METHODS.md#pooled-kernel-parameters---pooled)).

## Results

Outcome against the best alternative in each cell (lowest mean CRPS among the
other eight models), with a 95% bootstrap interval over the 40 fields:

| Condition | Better | No clear difference | Worse |
| --- | ---: | ---: | ---: |
| Linear covariate effect (dry × signal grid) | 1 | 12 | 11 |
| Nonlinear covariate effect (dry × signal grid) | 7 | 16 | 1 |
| No covariate signal (dry × signal grid) | 1 | 5 | 2 |
| 20% dry (dry × signal grid) | 2 | 3 | 9 |
| 60–80% dry (dry × signal grid) | 4 | 24 | 0 |
| Nonlinear effect, 3 km covariates | 4 | 3 | 1 |
| Nonlinear effect, 15 km covariates | 2 | 6 | 0 |
| 200 training gauges | 1 | 4 | 3 |

Picking the best alternative after seeing the scores favours the
alternatives, so these counts are conservative for Tweedie GPBoost.

![Dry share × covariate signal](fig_dry_x_signal.png)

What the map says:

1. **Trees need something nonlinear to learn.** With a linear covariate
   effect, the Tweedie GP or square-root Gaussian GP with a linear trend
   captures it, and Tweedie GPBoost rarely wins (1 of 24 cells better, 11 worse). With a
   nonlinear effect it is better in 7 and worse in 1. The gain is largest
   when the covariates vary on scales finer than the gauge spacing (3 km):
   then kriging the neighbours cannot recover the covariate effect, and the
   trees supply information the GP cannot (up to 9% lower CRPS than Tweedie
   trees and 20% lower than the GPs in censored data at 40% dry).
2. **Many dry gauges favour it; few dry gauges do not.** At 20% dry the
   best alternative usually wins (9 of 14 cells worse), because there is
   little point mass to model and a transformed Gaussian or the Tweedie GP is
   enough. At 60–80% dry Tweedie GPBoost is never worse, and with no covariate
   signal at 80% dry it beats the square-root Gaussian GP by about 10% even
   when the data come from the censored model that the square-root GP
   matches.
3. **Sparse to moderate networks.** Its leads are clearest at 30–100
   gauges. At 200 gauges the GPs catch up (3 of 8 cells worse).
4. **Skewness matters less than the dry share.** The skewness slice is
   mixed, with no consistent direction.
5. **Probabilities are where Tweedie models clearly win.** For the
   probability of zero rain, Tweedie GPBoost has a lower Brier score than the
   square-root Gaussian GP in 103 of 108 cells (interval excludes zero) and
   is worse in 1. Its zero-rain calibration error (median 0.05) is close to
   the Tweedie GP and hurdle GP (0.04), against 0.28 for the square-root GP,
   whose censored latent cannot place a point mass at zero correctly.
   For P(≥ 10 mm) it beats the square-root GP in 35 cells and loses in 15.
   The unboosted Tweedie GP remains as good or better on these
   probabilities in most cells.

Further figures: [gauge density](fig_density.png),
[skewness](fig_skewness.png), [covariate range](fig_covariate_scale.png).

## Estimated Tweedie power

The Tweedie GP and Tweedie GPBoost use GPBoost's `tweedie` likelihood, which
estimates the power p. Each cell's p is estimated once by GPBoost on the
pooled calibration fields, together with the kernel, and then fixed in the
per-field fits (the dispersion is still estimated per field). Tweedie GPBoost
recovers the true power of Tweedie data well: on average 1.19, 1.47 and 1.69
for true p = 1.2, 1.5 and 1.8. The unboosted Tweedie GP underestimates high p
(1.31 for p = 1.8) when it misses a nonlinear signal. Compared with fixing p
at 1.5, the verdicts barely change: 27 cells better (was 23), 25 worse (was
26). `cells.csv` lists the estimates.

## Files

- `cells.csv`: every cell's factors, the Monte Carlo intercept and scale or dispersion.
- `summary.csv`: per cell and model, CRPS, MAE, RMSE, the zero and threshold Brier scores and zero-rain calibration error.
- `paired.csv`: Tweedie GPBoost minus each model for CRPS, zero-rain Brier and 10 mm Brier, with bootstrap intervals over fields.
- `verdict.csv`, `verdict_table.md`: the best alternative and outcome per cell.
- `fit_status.csv`, `failures.csv`: fixed-kernel refits and IDW fallbacks.
  Tweedie GPBoost needed 16 fixed-kernel refits in 4,316 fits; the Tweedie GP 405 refits and 31 IDW fallbacks.

## Limits

The study uses one kernel shape, one domain size, isotropic fields and the
benchmark's fixed tree settings (40 rounds, learning rate 0.07). Tuning the
trees could help the boosted models in the nonlinear cells. Tweedie trees keep
p = 1.5, so for them the skewness slice also tests a misspecified power.
