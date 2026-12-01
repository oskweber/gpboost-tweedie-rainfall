# When does Tweedie GPBoost help interpolate rainfall?

A reproducible semester-paper benchmark for estimating same-day daily
precipitation at ungauged locations using nearby gauge observations.
It compares Tweedie GPBoost with eight alternatives across four
data panels, with separate results for scattered missing gauges and
contiguous spatial gaps.

**[Read the project page](https://oskweber.github.io/gpboost-tweedie-rainfall/)** ·
[Methods](METHODS.md) · [Data and provenance](data/README.md) ·
[Main results](results/summary.csv) · [Paired intervals](results/paired_differences.csv)

## Findings

Tweedie GPBoost led on average CRPS in 3 of 13 dataset–holdout settings.
The lead ranged from 0.03% to 1.03% over the strongest alternative, and
all three exploratory paired intervals included zero. At standard density
with scattered holdouts it reduced CRPS versus Tweedie trees by 7.4% in
Florida and 4.7% in the Pacific Northwest. The square-root Gaussian GP
led all four MeteoSwiss daily scenarios. The unboosted Tweedie GP led
on the original SIC97 split.

The main Tweedie GPBoost results include 33 fixed-kernel refits out
of 1,297 fits. Unguarded fits sometimes produced extreme predicted means.
The sensitivity results and the refit counts are part of the benchmark.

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
python build_page.py
```

`collect.py` refreshes the source data. The provider archives can change,
so use the committed CSVs to reproduce this version of the benchmark.
The output tables include scores, per-day scores, paired differences,
weather regimes, and recorded fit status. Running the scripts also
produces station-level draws-based scores and predictions in a
compressed CSV.
