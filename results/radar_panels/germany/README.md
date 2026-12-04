# Southern Germany panel with a RADOLAN radar covariate

The second radar panel, after [Arizona](../README.md). It has 85 manual DWD
gauges that report daily totals only, in southern Germany, on 60 warm-season
dates (59% of readings are zero, median 35 km to the nearest gauge), with DWD
RADOLAN SF 24-hour rainfall as the covariate. See
[data/radar_panels](../../../data/radar_panels/README.md#southern-germany-panel)
for the data.

RADOLAN in DWD's public archive is adjusted to the hourly gauges. None of the
panel's gauges is one of them (no hourly record and no hourly gauge within
2 km), so no scored gauge enters the adjustment. The field is still partly
gauge-based, and it is a much stronger covariate than the Arizona radar-only
field: within-day Spearman correlation 0.87 against 0.63.

The protocol is unchanged: the nine models, the four holdout settings with
three repeats, GPBoost alone for every GP and boosted-GP model, and the
Tweedie power estimated by GPBoost. Kernels are pooled over the other dates
(`--pooled`) unless noted otherwise.

```bash
python collect_radar.py --panels dwd_germany   # optional: rebuilds the panel from opendata.dwd.de
python benchmark.py --workers 4 --pooled --data data/radar_panels --only dwd_germany --output results/radar_panels/germany/base
python benchmark.py --workers 4 --pooled --data data/radar_panels --only dwd_germany --covariates radar --output results/radar_panels/germany/radar
python benchmark.py --workers 4 --data data/radar_panels --only dwd_germany --covariates radar --output results/radar_panels/germany/radar_per_day
python compare_radar.py
```

## CRPS in mm (lower is better)

"Zero ECE" is the calibration error of the predicted probability of zero rain,
Tweedie GPBoost / square-root Gaussian GP.

| Covariates | Holdout | Leader | Tweedie GPBoost | Rank of 9 | Sqrt Gaussian GP | Tweedie trees | Best zero-rain Brier | Best 1 mm Brier | Zero ECE |
|---|---|---|---:|---:|---:|---:|---|---|---|
| none | scattered, sparse | IDW 1.344 | 1.386 | 2 | 1.616 | 1.455 | Tweedie GPBoost | Tweedie GPBoost | 0.030 / 0.276 |
| none | scattered, standard | IDW 1.222 | 1.351 | 5 | 1.283 | 1.322 | Tweedie GPBoost | Tweedie GPBoost | 0.033 / 0.292 |
| none | gap, sparse | Sqrt Gaussian GP 1.431 | 1.444 | 2 | 1.431 | 1.557 | IDW | Tweedie GPBoost | 0.066 / 0.287 |
| none | gap, standard | Sqrt Gaussian GP 1.304 | 1.490 | 5 | 1.304 | 1.516 | Tweedie GP | Tweedie GP | 0.064 / 0.316 |
| radar | scattered, sparse | Sqrt Gaussian GP 0.792 | 1.106 | 6 | 0.792 | 0.933 | Tweedie GP | Sqrt Gaussian GP | 0.051 / 0.257 |
| radar | scattered, standard | Sqrt Gaussian GP 0.713 | 0.910 | 5 | 0.713 | 0.767 | Hurdle trees | Sqrt Gaussian GP | 0.051 / 0.277 |
| radar | gap, sparse | Sqrt Gaussian GP 0.783 | 1.190 | 6 | 0.783 | 0.977 | Tweedie GP | Sqrt Gaussian GP | 0.089 / 0.258 |
| radar | gap, standard | Tweedie GP 0.664 | 1.035 | 7 | 0.713 | 0.831 | Hurdle trees | Sqrt Gaussian GP | 0.083 / 0.290 |
| radar, per-day kernels | scattered, sparse | Sqrt Gaussian GP 0.804 | 1.087 | 6 | 0.804 | 0.933 | Tweedie GP | Sqrt Gaussian GP | 0.049 / 0.256 |
| radar, per-day kernels | scattered, standard | Sqrt Gaussian GP 0.713 | 1.011 | 7 | 0.713 | 0.767 | Hurdle trees | Sqrt Gaussian GP | 0.052 / 0.276 |
| radar, per-day kernels | gap, sparse | Sqrt Gaussian GP 0.780 | 1.191 | 6 | 0.780 | 0.977 | Tweedie GP | Sqrt Gaussian GP | 0.092 / 0.261 |
| radar, per-day kernels | gap, standard | Hurdle spatial GP 0.653 | 1.164 | 7 | 0.718 | 0.831 | Hurdle trees | Sqrt Gaussian GP | 0.093 / 0.293 |

## What it shows

- **Without covariates, Tweedie GPBoost is competitive but does not lead.**
  It is second in both sparse settings (3.1% behind IDW scattered, 0.9%
  behind the square-root Gaussian GP in the gap; both intervals include
  zero) and fifth in both standard settings. It beats the square-root
  Gaussian GP clearly only in the scattered sparse setting
  (`base/paired_differences.csv`). Unlike Arizona, it leads no setting.
- **With radar, Tweedie GPBoost falls far behind.** Radar lowers every
  covariate-using model's CRPS (`comparison_gains.csv`): by 46% for the
  square-root Gaussian GP, 40% for Tweedie trees and the Tweedie GP, and 25%
  for Tweedie GPBoost. Tweedie GPBoost ranks 5–7 and is 28–56% behind the
  leader; the paired intervals against the leader, the square-root Gaussian
  GP and Tweedie trees exclude zero in all four settings
  (`comparison_settings.csv`, `radar/paired_differences.csv`). Per-day
  kernels give the same picture, so pooling is not the cause.
- **Zero-rain probabilities stay a Tweedie strength; 1 mm does not.** The
  square-root Gaussian GP's zero-rain calibration error is 0.26–0.32 in
  every run, against 0.03–0.09 for Tweedie GPBoost, and a Tweedie or hurdle
  model has the best zero-rain Brier score in all 12 settings. With radar,
  however, the square-root Gaussian GP has the best 1 mm Brier score in all
  eight radar settings: once the radar says where it rained, its
  continuous predictive distribution places the 1 mm threshold well.
- **Reading.** The pattern of Arizona repeats more strongly. A strong,
  nearly linear covariate (log radar; the radar sum is within 2% of the
  gauge sum) suits the linear trend of the GP models, and the
  square-root transform handles the skewness well enough for CRPS. It is
  not the nonlinear covariate signal for which the simulation predicts a
  GPBoost gain. Tweedie GPBoost again gains much less from radar than
  Tweedie trees with the same tree settings (25% against 40%) and ends
  behind them; on this panel it is also behind the unboosted Tweedie GP.
  That gap was already open after Arizona and is larger here; the boosting
  was not tuned for either panel.

## Fit status

- With pooled kernels and radar, the pooled kernel of the unboosted Tweedie
  GP could not be estimated for 538 of 720 date–holdout combinations
  (GPBoost returned NaN in the initial marginal likelihood), so in those
  the Tweedie GP estimated its kernel on the day itself, as in the per-day
  run (`radar/failures.csv`, `radar/pooled_kernels.csv`). Its pooled
  Tweedie power, where estimated, was 1.25 (median).
- The Tweedie GP needed fixed-kernel refits or IDW fallbacks in 83–92 of
  720 fits with radar and 58 without (`fit_status.csv` in each run).
- Tweedie GPBoost needed 7 fixed-kernel refits without covariates, none
  with radar and pooled kernels, and 28 with per-day kernels. Its pooled
  Tweedie power was 1.37 without and 1.27 with radar (medians).
