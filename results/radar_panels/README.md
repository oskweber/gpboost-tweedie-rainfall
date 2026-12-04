# Arizona monsoon panel with a radar covariate

This panel tests the conditions under which the simulation favours Tweedie
GPBoost: a sparse network (median 32 km to the nearest gauge), many dry gauges
(80% of readings are zero) and a covariate that is informative but is not
the rainfall itself. The covariate is NOAA MRMS radar-only rainfall. See
[data/radar_panels](../../data/radar_panels/README.md) for the data.

All runs use the unchanged protocol: the nine models, the four holdout
settings with three repeats, and GPBoost alone for every GP and boosted-GP
model, with the Tweedie power estimated by GPBoost. Kernels are pooled over
the other dates (`--pooled`) unless noted otherwise.

```bash
python collect_radar.py --panels noaa_arizona   # optional: rebuilds the panel from NOAA's AWS buckets
python benchmark.py --workers 4 --pooled --data data/radar_panels --only noaa_arizona --output results/radar_panels/base
python benchmark.py --workers 4 --pooled --data data/radar_panels --only noaa_arizona --covariates radar --output results/radar_panels/radar
python benchmark.py --workers 4 --pooled --data data/radar_panels --only noaa_arizona --covariates radar radar_quality --output results/radar_panels/radar_radar_quality
python benchmark.py --workers 4 --data data/radar_panels --only noaa_arizona --covariates radar --output results/radar_panels/radar_per_day
python compare_radar.py
```

## CRPS in mm (lower is better)

"Zero ECE" is the calibration error of the predicted probability of zero rain,
Tweedie GPBoost / square-root Gaussian GP.

| Covariates | Holdout | Leader | Tweedie GPBoost | Rank of 9 | Sqrt Gaussian GP | Tweedie trees | Best zero-rain Brier | Zero ECE |
|---|---|---|---:|---:|---:|---:|---|---|
| none | scattered, sparse | Tweedie GPBoost 1.045 | 1.045 | 1 | 1.115 | 1.107 | IDW | 0.037 / 0.311 |
| none | scattered, standard | Tweedie GP 1.003 | 1.006 | 2 | 1.024 | 1.018 | Tweedie GP | 0.025 / 0.338 |
| none | gap, sparse | Tweedie GPBoost 1.174 | 1.174 | 1 | 1.361 | 1.195 | IDW | 0.036 / 0.312 |
| none | gap, standard | Hurdle trees 1.138 | 1.162 | 2 | 1.255 | 1.185 | IDW | 0.037 / 0.329 |
| radar | scattered, sparse | Sqrt Gaussian GP 0.835 | 0.936 | 3 | 0.835 | 0.866 | Tweedie GP | 0.049 / 0.288 |
| radar | scattered, standard | Sqrt Gaussian GP 0.759 | 0.859 | 4 | 0.759 | 0.808 | Tweedie GP | 0.039 / 0.321 |
| radar | gap, sparse | Sqrt Gaussian GP 0.950 | 1.069 | 3 | 0.950 | 0.988 | Tweedie GP | 0.045 / 0.285 |
| radar | gap, standard | Sqrt Gaussian GP 0.901 | 1.011 | 5 | 0.901 | 0.949 | Tweedie GP | 0.053 / 0.302 |
| radar + quality | scattered, sparse | Sqrt Gaussian GP 0.847 | 0.934 | 3 | 0.847 | 0.875 | Tweedie GP | 0.049 / 0.288 |
| radar + quality | scattered, standard | Sqrt Gaussian GP 0.767 | 0.865 | 4 | 0.767 | 0.813 | Tweedie GP | 0.041 / 0.321 |
| radar + quality | gap, sparse | Sqrt Gaussian GP 0.978 | 1.073 | 3 | 0.978 | 0.995 | Tweedie GP | 0.046 / 0.281 |
| radar + quality | gap, standard | Sqrt Gaussian GP 0.917 | 1.010 | 4 | 0.917 | 0.958 | Tweedie GP | 0.054 / 0.302 |
| radar, per-day kernels | scattered, sparse | Tweedie trees 0.866 | 0.971 | 4 | 0.867 | 0.866 | Tweedie GP | 0.043 / 0.286 |
| radar, per-day kernels | scattered, standard | Sqrt Gaussian GP 0.767 | 0.864 | 5 | 0.767 | 0.808 | Tweedie GP | 0.046 / 0.319 |
| radar, per-day kernels | gap, sparse | Sqrt Gaussian GP 0.976 | 1.088 | 4 | 0.976 | 0.988 | Tweedie GP | 0.040 / 0.290 |
| radar, per-day kernels | gap, standard | Sqrt Gaussian GP 0.927 | 1.006 | 5 | 0.927 | 0.949 | Tweedie GP | 0.059 / 0.306 |

## What it shows

- **Without covariates, Tweedie GPBoost is at or near the top.** It leads
  2 of 4 settings and is second in the other two. Its CRPS is lower than the
  square-root Gaussian GP's in all four, with 95% intervals that exclude zero
  in three (`base/paired_differences.csv`). This is the first real panel
  where it beats the square-root Gaussian GP consistently.
- **With radar, the square-root Gaussian GP wins clearly.** Radar lowers
  every model's CRPS (`comparison_gains.csv`): by 27% for the square-root
  Gaussian GP, 20% for Tweedie trees and 12% for Tweedie GPBoost. Tweedie
  GPBoost falls to rank 3–5 and is 12–13% behind the leader. The paired
  intervals against the square-root Gaussian GP and Tweedie trees exclude
  zero in 3 and 4 of 4 settings (`comparison_settings.csv`,
  `radar/paired_differences.csv`). The radar quality index changes little.
  Per-day kernels give the same picture, so pooling is not the cause.
- **The probability of zero rain stays a Tweedie strength.** The
  square-root Gaussian GP's zero-rain calibration error is 0.28–0.34 in every
  run, against 0.03–0.06 for Tweedie GPBoost, and the unboosted Tweedie GP
  has the best zero-rain Brier score in every radar setting.
- **Reading.** After the log transform, radar acts as a strong, roughly
  linear predictor, which suits the linear trend of the GP models. It is
  not the nonlinear covariate signal for which the simulation predicts a
  GPBoost gain. Tweedie GPBoost also gains less from radar than Tweedie trees
  with the same tree settings. That gap is an open question; this run did
  not tune the boosting.

The Tweedie GP needed fixed-kernel refits or IDW fallbacks in 93–128 of 684
fits (`fit_status.csv` in each run). Tweedie GPBoost needed none with pooled
kernels and 27 fixed-kernel refits with per-day kernels.
