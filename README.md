# When does Tweedie GPBoost help interpolate rainfall?

Code, data and results for the semester paper in [`paper/`](paper/)
([PDF](paper/thesis.pdf)). The paper compares Tweedie GPBoost (a boosted
Gaussian process with a Tweedie likelihood) with eight alternatives for
interpolating daily rainfall at ungauged locations, in a simulation study and
on six gauge panels (MeteoSwiss, SIC97, Florida, Pacific Northwest, Arizona
with MRMS radar, southern Germany with DWD RADOLAN). Its lead result is that
the Tweedie models give far better calibrated probabilities of zero rain than
a square-root Gaussian GP, even where the latter wins on CRPS.

Everything the paper reports is computed from the files in this repository.

## Layout

| Path | What it is |
| --- | --- |
| `benchmark.py` | All nine models, the holdout scenarios, scores and bootstrap intervals for the gauge panels; a tenth, the censored GP, is run with `--models`. |
| `simulation/simulate.py` | Simulation study (108 settings); reuses the models of `benchmark.py`. |
| `density/` | Speed and accuracy of the Tweedie density (GPBoost's series, Fourier inversion, saddlepoint) and of the power estimated with each, for $p$ close to 1 and 2 (paper appendix). |
| `compare_pooled.py`, `compare_power.py`, `compare_covariates.py`, `compare_radar.py`, `compare_censored.py` | Small scripts that combine benchmark runs into comparison tables. |
| `paper/make_figures.py` | Builds every figure (`paper/figures`) and table (`paper/tables`) of the paper from `results/`. |
| `data/` | Committed gauge, covariate and radar snapshots with SHA-256 checksums ([provenance](data/README.md)). |
| `data/collect/` | Optional scripts that rebuilt those snapshots from the providers. Not needed to reproduce the paper. |
| `results/` | Committed outputs of every run the paper uses (see below). |
| `studies/` | The two earlier studies of the appendix (Swiss manual gauges, Gothenburg OpenMRG), with their own inputs and environment ([README](studies/README.md)). |

## Reproduce the paper

Use Python 3.12 on a platform supported by the GPBoost wheel.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
(cd data && sha256sum -c SHA256SUMS) && (cd data/radar_panels && sha256sum -c SHA256SUMS)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

**1. Gauge benchmark** (first four panels; results in `results/...`):

```bash
python benchmark.py --workers 4                                   # per-day kernels -> results/
python benchmark.py --workers 4 --unguarded --output results/unguarded
python benchmark.py --workers 4 --pooled --output results/pooled/main   # main results
python benchmark.py --workers 4 --pooled --unguarded --output results/pooled/unguarded
python benchmark.py --workers 4 --pooled --power 1.3 --scenario scattered_standard --output results/pooled/power_1_3
python benchmark.py --workers 4 --pooled --power 1.7 --scenario scattered_standard --output results/pooled/power_1_7
python benchmark.py --workers 4 --pooled --covariates terrain --output results/covariates/terrain
python benchmark.py --workers 4 --pooled --covariates era5 --output results/covariates/era5
python benchmark.py --workers 4 --pooled --covariates terrain era5 --output results/covariates/terrain_era5
```

**2. Radar panels** (Arizona and southern Germany):

```bash
R="--data data/radar_panels"
python benchmark.py --workers 4 --pooled $R --only noaa_arizona --output results/radar_panels/base
python benchmark.py --workers 4 --pooled $R --only noaa_arizona --covariates radar --output results/radar_panels/radar
python benchmark.py --workers 4 --pooled $R --only noaa_arizona --covariates radar radar_quality --output results/radar_panels/radar_radar_quality
python benchmark.py --workers 4          $R --only noaa_arizona --covariates radar --output results/radar_panels/radar_per_day
python benchmark.py --workers 4 --pooled $R --only dwd_germany --output results/radar_panels/germany/base
python benchmark.py --workers 4 --pooled $R --only dwd_germany --covariates radar --output results/radar_panels/germany/radar
python benchmark.py --workers 4          $R --only dwd_germany --covariates radar --output results/radar_panels/germany/radar_per_day
```

**3. Simulation study** (about 30 minutes on 4 cores; results in `results/simulation`):

```bash
python simulation/simulate.py --workers 4 --replicates 40
```

**4. Tweedie density methods** (about 10 minutes on 4 cores; results in `results/density`):

```bash
python density/experiment.py --output results/density --replicates 20 --workers 4
```

**4b. Censored GP** (GPBoost's `zero_censored_power_transformed_normal` likelihood; results in
`results/censored`, with the same folders as the main runs). Each model draws from its own random
stream, so the square-root Gaussian GP, the Tweedie GP and Tweedie GPBoost, rerun alongside it, match
the main results exactly; `compare_censored.py` checks this.

```bash
M=(--models "Sqrt Gaussian GP" "Censored GP")
R="--data data/radar_panels"
python benchmark.py --workers 4 --pooled "${M[@]}" --output results/censored/pooled/main
python benchmark.py --workers 4 --pooled $R --only noaa_arizona "${M[@]}" --output results/censored/radar_panels/base
python benchmark.py --workers 4 --pooled $R --only noaa_arizona --covariates radar "${M[@]}" --output results/censored/radar_panels/radar
python benchmark.py --workers 4 --pooled $R --only dwd_germany "${M[@]}" --output results/censored/radar_panels/germany/base
python benchmark.py --workers 4 --pooled $R --only dwd_germany --covariates radar "${M[@]}" --output results/censored/radar_panels/germany/radar
python simulation/simulate.py --workers 4 --replicates 40 --output results/censored/simulation \
    --models "Sqrt Gaussian GP" "Censored GP" "Tweedie GP" "Tweedie GPBoost"
```

**5. Comparison tables, then the paper's figures and tables:**

```bash
python compare_pooled.py        # results/pooled/comparison_*.csv (fit status table)
python compare_covariates.py    # results/covariates/comparison_*.csv
python compare_radar.py         # results/radar_panels/**/comparison_*.csv (radar gains)
python compare_censored.py      # results/censored/comparison_*.csv (censored GP)
git worktree add ../fixed-power d5b9b78
python compare_power.py ../fixed-power   # results/estimated_power (fixed vs estimated Tweedie power)
cd paper && python make_figures.py .. . && make
```

The fixed-power ($p = 1.5$) results the paper compares with come from commit
`d5b9b78`, which is why `compare_power.py` and `make_figures.py` read that
commit with git; run them on a git checkout. Each benchmark run also writes
station-level predictions to `predictions.csv.gz`, which is not committed.

**5. The two earlier studies** (appendix): see [studies/README.md](studies/README.md);
they use their own environment (`studies/requirements.txt`).

## Where each result comes from

| Paper | Source |
| --- | --- |
| Simulation figures and tables (Figs. on zero-rain calibration and dry fraction × signal, appendix cell table) | `results/simulation` |
| Benchmark CRPS, zero-rain calibration and Brier tables, gap and reliability figures | `results/pooled/main`, `results/radar_panels/{base,radar}`, `results/radar_panels/germany/{base,radar}` |
| Radar table and radar gains | the radar runs above and `compare_radar.py` |
| Fixed vs estimated power, leads per run | `results/pooled/power_1_*`, `results/estimated_power` |
| Covariates (ERA5, terrain) | `results/covariates` |
| Fit status and the guard (unguarded runs, per-day vs pooled kernels) | `results/`, `results/unguarded`, `results/pooled/{main,unguarded}`, `results/pooled/comparison_fit_status.csv` |
| Sensitivity checks (test gauges in the pooled fits, recorded zeros, calibration intervals, boosting rounds with radar) | `results/checks`, scripts in [checks/](checks/README.md) |
| Censored GP (results section, appendix table, rows and curves in the calibration table and figures) | `results/censored` |
| Sensitivity checks (appendix), including the boosting hyperparameters | `checks/`, `results/checks` |
| Earlier studies | `studies/swiss_manual`, `studies/gothenburg` |
