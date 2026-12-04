# When does Tweedie GPBoost help interpolate rainfall?

A reproducible semester-paper benchmark for estimating rainfall at ungauged
locations. Four panels compare daily interpolation across scattered missing
gauges and contiguous gaps. Two additional panels reproduce earlier
manual-gauge interpolation and radar–microwave reconstruction studies.

**[Read the project page](https://oskweber.github.io/gpboost-tweedie-rainfall/)** ·
[Methods](METHODS.md) · [Data and provenance](data/README.md) ·
[Main results](results/summary.csv) · [Paired intervals](results/paired_differences.csv)

## Findings

**When it wins (simulation).** A [simulation study](simulation/README.md)
of 108 settings maps where Tweedie GPBoost beats the best of eight
alternatives on CRPS. It needs a nonlinear covariate signal (better in 7
of 24 grid cells, worse in 1; with a linear signal better in 1, worse in 11), and it
gains most when covariates vary on scales finer than the gauge spacing,
which kriging cannot recover. It is never worse at 60–80% dry gauges but
usually worse at 20%, and its leads fade at 200 gauges. For the
probability of zero rain it beats the square-root Gaussian GP in 103 of
108 settings.

**Tweedie power estimated by GPBoost.** All GP and boosted-GP models are
fit with GPBoost alone, and GPBoost now estimates the Tweedie power p
instead of a fixed 1.5 (pooled across dates, like the kernels). The
estimates are 1.18–1.50, lower than 1.5 in every panel. In the simulation
GPBoost recovers the true p well (1.19, 1.47, 1.69 for 1.2, 1.5, 1.8). On
the gauge panels the estimated p gave slightly worse CRPS for Tweedie
GPBoost (+1.9% on average with pooled kernels) and slightly better
zero-rain Brier scores. See [results/estimated_power](results/estimated_power/).

**Gauge benchmark.** With GP kernels pooled across dates (`--pooled`) and
estimated p, Tweedie GPBoost led on average CRPS in 1 of 13
dataset–holdout settings (Florida gap/sparse, by 1.9%), and with per-day
kernels also 1 of 13. With p fixed at 1.5 it had led 3 (pooled) and 2
(per-day). The square-root
Gaussian GP led all four MeteoSwiss scenarios, and the unboosted Tweedie
GP led on SIC97. Earlier versions reported a 7.4% (Florida) and 4.7%
(Pacific NW) gain over Tweedie trees; those came from a tree baseline
whose in-sample dispersion was too small. With cross-fitted
maximum-likelihood dispersion the two are within 0.4%.

**Right metrics.** The square-root Gaussian GP wins CRPS on MeteoSwiss
but its probability of zero rain is badly calibrated (calibration error
0.21–0.35 across settings against 0.02–0.07 for the Tweedie GP models),
and its zero-rain Brier score is clearly higher. The Tweedie GP or Tweedie
GPBoost has the best 1 mm Brier score in 6 of 12 settings. See `zero_reliability.csv` and the
`brier_*mm` columns.

**Covariates.** Adding [terrain indices and ERA5 reanalysis rainfall](METHODS.md#models)
gave the trees something to learn, but changed little. ERA5 lowered
Tweedie trees' CRPS by about 4% in MeteoSwiss and the Pacific Northwest;
Tweedie GPBoost gained at most 0.6%. Terrain did not help, and its six
extra linear terms made the Tweedie GP unstable (IDW fallbacks in 13% of
fits). Taking every model at its best covariate set, Tweedie GPBoost leads
1 of 12 settings (Florida gap/sparse, by 0.7%)
([comparison](results/covariates/comparison_best_set.csv)).

**Radar covariate (Arizona monsoon).** A [fifth panel](results/radar_panels/README.md)
has 83 sparse GHCN-Daily gauges in Arizona on 57 monsoon dates (80% of
readings dry) and NOAA's radar-only MRMS rainfall as the covariate
(within-day Spearman 0.63 with the gauges, against 0.27–0.39 for ERA5).
Without covariates, Tweedie GPBoost leads 2 of 4 settings and beats the
square-root Gaussian GP in all four. With radar, every model improves, but
the square-root Gaussian GP improves most (27% against 12%) and leads all
four settings; Tweedie GPBoost drops to rank 3–5. The Tweedie models keep
far better calibrated zero-rain probabilities.

**Radar covariate (southern Germany).** A [sixth panel](results/radar_panels/germany/README.md)
has 85 manual DWD gauges that report daily totals only, on 60 warm-season
dates (59% dry), with DWD RADOLAN rainfall as the covariate. RADOLAN is
adjusted to DWD's hourly gauges, so the panel keeps only gauges that are not
among them; the field is still partly gauge-based (within-day Spearman 0.87).
Without covariates, Tweedie GPBoost is second in both sparse settings but
leads none (IDW and the square-root Gaussian GP lead). With radar it falls to
rank 5–7, 28–56% behind the leader (square-root Gaussian GP in 3 of 4
settings); it gains 25% from radar, against 40% for Tweedie trees and 46% for
the square-root Gaussian GP. Tweedie and hurdle models keep the best
zero-rain Brier scores, but with radar the square-root Gaussian GP has the
best 1 mm Brier score.

The pooled Tweedie GPBoost results include 7 fixed-kernel refits out of
1,297 fits (43 with per-day kernels). Unguarded fits sometimes produced
extreme predicted means. The sensitivity results and the refit counts are
part of the benchmark.

## Reproduce

Use Python 3.12 on a platform supported by the GPBoost wheel. The
committed gauge snapshots suffice for reproduction.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(cd data && sha256sum -c SHA256SUMS)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python benchmark.py --workers 4
python benchmark.py --workers 4 --unguarded --output results/unguarded
python benchmark.py --workers 4 --power 1.3 --scenario scattered_standard --output results/power_1_3
python benchmark.py --workers 4 --power 1.7 --scenario scattered_standard --output results/power_1_7
# Kernel parameters pooled over the other dates (results/pooled/README.md):
python benchmark.py --workers 4 --pooled --output results/pooled/main
python benchmark.py --workers 4 --pooled --unguarded --output results/pooled/unguarded
python benchmark.py --workers 4 --pooled --power 1.3 --scenario scattered_standard --output results/pooled/power_1_3
python benchmark.py --workers 4 --pooled --power 1.7 --scenario scattered_standard --output results/pooled/power_1_7
# Covariates (covariates.py rebuilds data/covariates from the DEM tiles and ERA5) and their comparison:
python benchmark.py --workers 4 --pooled --covariates terrain --output results/covariates/terrain
python benchmark.py --workers 4 --pooled --covariates era5 --output results/covariates/era5
python benchmark.py --workers 4 --pooled --covariates terrain era5 --output results/covariates/terrain_era5
python compare_covariates.py
# Arizona panel with a radar covariate (results/radar_panels/README.md):
python benchmark.py --workers 4 --pooled --data data/radar_panels --only noaa_arizona --covariates radar --output results/radar_panels/radar
# Southern Germany panel with RADOLAN (results/radar_panels/germany/README.md):
python benchmark.py --workers 4 --pooled --data data/radar_panels --only dwd_germany --covariates radar --output results/radar_panels/germany/radar
# Simulation study:
python simulation/simulate.py --workers 4 --replicates 40
python simulation/report.py
python compare_pooled.py
# After the two earlier studies have been run as described below:
python build_page.py
```

`collect.py` refreshes the source data. The provider archives can change,
so use the committed CSVs to reproduce this version of the benchmark.
The output tables include scores, per-day scores, paired differences,
weather regimes, and recorded fit status. Running the scripts also
produces station-level draws-based scores and predictions in a
compressed CSV.

## Two earlier rainfall studies

The [manual-gauge Swiss study and Gothenburg OpenMRG](studies/README.md)
were reproduced from their matched inputs. They have different predictor
availability and primary scores from the four-panel benchmark above.

- With other gauges reporting that day, adding the GP to the Swiss
  Tweedie trees reduced MAE by 9.9% (7.3% with p fixed at 1.5). MAE is
  the primary score, with no prediction floor. GPBoost also had the lowest
  deviance as issued; against the spatial GAM the paired MAE interval
  still includes zero.
- In Gothenburg, a persistent GP added to radar-and-link trees increased
  MAE by 10.0% (33.1% with p fixed at 1.5). The published external-drift
  kriging product had the lowest MAE on the common August test set.
