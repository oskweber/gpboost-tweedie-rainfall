# When does Tweedie GPBoost help interpolate rainfall?

A reproducible semester-paper benchmark for estimating rainfall at ungauged
locations. Four panels compare daily interpolation across scattered missing
gauges and contiguous gaps. Two additional panels reproduce earlier
manual-gauge interpolation and radar–microwave reconstruction studies.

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

Pooling the GP kernel parameters over the other dates cuts Tweedie
GPBoost's refits to 9 and removes its extreme unguarded predictions.
It still leads 3 of 13 settings, and the square-root Gaussian GP still
leads all four MeteoSwiss settings. See [the pooled comparison](results/pooled/README.md).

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
  Tweedie trees improved floored Tweedie deviance by 13.0%. The spatial
  GAM narrowly led when scores used the predictions as issued.
- In Gothenburg, a persistent GP added to radar-and-link trees increased
  MAE by 33.1%. The published external-drift kriging product had the
  lowest MAE on the common August test set.
