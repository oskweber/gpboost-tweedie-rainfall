# Earlier rainfall studies

These two studies ask different interpolation questions. The Swiss study uses
actual observations from other gauges on the target day. The Gothenburg
study uses contemporary radar and microwave links and a spatial effect
learned from past gauge observations. Both target a precipitation total at
an unobserved location. Scores should be compared within each study.

## Reproduce both analyses

The inputs in these directories are the frozen matched tables used in the
earlier evaluations. Reproduction starts from those tables. Use Python 3.12
and the study-specific package versions.

```bash
python -m venv .venv-studies
source .venv-studies/bin/activate
python -m pip install -r studies/requirements.txt
(cd studies && sha256sum -c SHA256SUMS)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python studies/run.py swiss_manual
python studies/run.py gothenburg
```

`scores.csv` includes MAE, RMSE, signed bias, mean Tweedie deviance
at power 1.5 as issued (no prediction floor; infinite if a model issues
exactly zero at a wet gauge), and the observed and predicted sums. In
`paired.csv`, positive comparator-minus-GPBoost differences favor GPBoost.
The primary paired metric is MAE in both studies, because it does not
depend on a prediction floor. Earlier versions used deviance with a
0.01 mm floor for the Swiss study; `sensitivity.csv` keeps that variant.
The scripts also write the full
out-of-fold prediction tables locally.

## MeteoSwiss 2024 manual gauges

**Source: MeteoSwiss.** This is a panel of 2,880 daily station totals in
millimetres, drawn from 60 manual gauges on the 1st, 8th, 15th, and 22nd
of each month of 2024. The station table has identifiers, LV95 eastings
and northings, and elevation in metres. Station row order is preserved
because row index modulo five defines the holdout.

Each fold withholds 12 stations on all 48 dates. The other 48 supply
same-day readings to an inverse-distance-squared interpolator. The
regression models use its log-transformed output, elevation, and
coordinates. At a training station its own reading is removed from the
interpolated feature. Test stations are omitted entirely from feature
construction for training and from fitting. The dependence between
training features constructed from the same network limits inference on
covariance parameters. Evaluation uses out-of-fold predictions.

The baseline models are IDW, Tweedie GAM, Tweedie trees, and a spatial
Tweedie GAM. The additive models use quadratic splines with three knots
per input. The tree models use 80 rounds, 8 leaves and learning rate 0.05.
The two spatial methods use independent exponential Gaussian fields by
date with covariance parameters shared across dates. The power is fixed
at 1.5. The paired bootstrap uses 5,000 date resamples for this station
network. Distance strata are descriptive.

`sensitivity.csv` shows what changes at common prediction floors from
zero to 0.05 mm, including with the one station at least 50 km from its
closest observing gauge removed. An issued zero at a wet target gives
infinite unfloored Tweedie deviance. A zero at a dry target contributes zero.

[Manual precipitation station source](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a5-manual-precipitation-stations) ·
[Alpine gauge interpolation reference, Frei and Isotta (2019)](https://doi.org/10.1029/2018JD030004)

## Gothenburg OpenMRG

The matched input has 24,052 gauge-hours from 11 gauges in June–August
2015. The target `mm` is hourly accumulation ending at `time` (UTC).
Inputs include raw radar accumulation, two local microwave-link
attenuation summaries, and station coordinates in UTM 32N kilometres.
The panel also includes nearest-cell samples from the published
external-drift and multiplicative line-support kriging products.

The matched panel uses complete gauge hours. Radar scans are converted
from reflectivity with the Marshall–Palmer relation and nearest-grid
values are averaged by hour. The local microwave features summarize
mean and 90th-percentile excess attenuation over a preceding background
level, normalized by link length and aggregated over nearby link paths.
These features and the archived kriging outputs share the sensor
sources and differ in their processing and calibration. The comparison
with standalone Tweedie trees isolates the incremental spatial effect
under the same supervised model settings.

Holdout groups join instruments under 1 km apart by connected components.
A held-out group is excluded throughout fitting. Models learn from
other gauge groups through 00:00 UTC on August 1 and are tested on
strictly later observations of that group. The 8,173 matched evaluation
rows span 743 distinct target hours. All comparisons score identical
cases. The models use log(1 + radar and attenuation summaries). Tweedie
power is 1.5. Boosting uses 100 rounds, eight leaves, and learning rate
0.05. The spatial additive model uses four-knot quadratic splines with
linear dependencies removed. GPBoost and the spatial GAM use a
persistent exponential spatial GP across historical locations. August
gauge totals are used for scoring only. The paired bootstrap uses
5,000 circular three-day block resamples. The heavy-rain subgroup
(≥5 mm) has 35 observations and is descriptive.

### Credits and reuse

The Gothenburg derived panel is shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
It combines the OpenMRG observations by Jafet C. M. Andersson, Jonas
Olsson, C. Z. van de Beek, Jonas Hansryd, Håkan Andersson and Jonas
Persson, and the merged rainfall fields by Erlend Øydvin, Elia Covi,
Maximilian Graf and Christian Chwala. Changes include hourly aggregation,
nearest-cell extraction, background-adjusted signal summaries, and
matching observations for evaluation. The input snapshot is processed
data. The provider archives contain the originating measurements and
published gridded fields.

[OpenMRG observations v1.1](https://doi.org/10.5281/zenodo.7107689) ·
[Archived rainfall fields v1.0.0](https://doi.org/10.5281/zenodo.23367571) ·
[Published method comparison](https://doi.org/10.5194/hess-30-7007-2026)
