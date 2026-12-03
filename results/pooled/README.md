# Pooled kernel parameters: before and after

> **Updated.** The tables in this folder were regenerated after two later
> changes: Tweedie trees now use cross-fitted maximum-likelihood dispersion,
> and Tweedie and Gaussian GPBoost get a kernel pooled jointly with their own
> trees. The prose numbers below describe the first pooled run and are kept
> for the record; the CSVs are current. With the changes, Tweedie GPBoost
> still leads 3 of 13 settings (Florida gap/sparse, Pacific NW
> scattered/standard and gap/sparse) and needs 8 fixed-kernel refits.

These runs repeat the main, unguarded and power-sensitivity benchmarks with
`benchmark.py --pooled`. Each date's GP kernel is fixed at values learned
from the training gauges of the *other* dates (see
[METHODS.md](../../METHODS.md#pooled-kernel-parameters---pooled)). The
per-day results in `results/` are unchanged and remain the reference.
`compare_pooled.py` writes the comparison tables in this folder.

## Why

On nearly dry days a per-day Tweedie GP can estimate a very large
log-scale variance. Example: NOAA Pacific NW, 2022-09-22, scattered
standard, repeat 0 has 52 training gauges, 4 of them wet, maximum 4.6 mm.
Tweedie GPBoost estimated a latent variance of 26.5 at a test gauge and
predicted a mean of 89.9 mm there. The gauge was dry. The 250 mm guard
did not catch it.

## Main run (CRPS in mm, per day → pooled)

| Dataset | Setup | Leader | Tweedie GPBoost | Tweedie GP | GPBoost rank of 9 | Worst daily MSE ratio, GPBoost / sqrt GP |
|---|---|---|---:|---:|---:|---:|
| MeteoSwiss | scattered, sparse | Sqrt Gaussian GP → Sqrt Gaussian GP | 1.723 → 1.615 | 1.425 → 1.461 | 9 → 8 | 50.2 → 6.4 |
| MeteoSwiss | scattered, standard | Sqrt Gaussian GP → Sqrt Gaussian GP | 1.429 → 1.426 | 1.212 → 1.248 | 7 → 7 | 8.7 → 18.3 |
| MeteoSwiss | gap, sparse | Sqrt Gaussian GP → Sqrt Gaussian GP | 2.067 → 1.885 | 1.671 → 1.742 | 8 → 7 | 250.1 → 12.4 |
| MeteoSwiss | gap, standard | Sqrt Gaussian GP → Sqrt Gaussian GP | 1.922 → 1.795 | 1.647 → 1.662 | 7 → 5 | 34.9 → 20.4 |
| Florida | scattered, sparse | Hurdle trees → Hurdle trees | 3.849 → 3.766 | 3.970 → 3.934 | 3 → 2 | 12.8 → 1.7 |
| Florida | scattered, standard | Tweedie GPBoost → Hurdle spatial GP | 3.731 → 3.741 | 3.835 → 3.756 | 1 → 2 | 3.5 → 4.3 |
| Florida | gap, sparse | Tweedie GPBoost → Tweedie GPBoost | 4.194 → 4.145 | 4.220 → 4.212 | 1 → 1 | 3.6 → 2.3 |
| Florida | gap, standard | Hurdle spatial GP → Hurdle spatial GP | 4.049 → 4.082 | 4.060 → 4.065 | 2 → 3 | 12.4 → 3.2 |
| Pacific NW | scattered, sparse | Sqrt Gaussian GP → Sqrt Gaussian GP | 0.839 → 0.833 | 0.850 → 0.853 | 2 → 2 | 31.6 → 2.5 |
| Pacific NW | scattered, standard | Tweedie GPBoost → Tweedie GPBoost | 0.762 → 0.745 | 0.770 → 0.763 | 1 → 1 | 2849.1 → 5.1 |
| Pacific NW | gap, sparse | IDW → Tweedie GPBoost | 0.914 → 0.889 | 0.937 → 0.891 | 5 → 1 | 3.7 → 4.8 |
| Pacific NW | gap, standard | Tweedie GP → Sqrt Gaussian GP | 0.883 → 0.895 | 0.851 → 0.880 | 5 → 6 | 15049.1 → 3.7 |
| SIC97 | original | Tweedie GP (single date, not pooled) | 4.639 | 3.114 | 7 | 1.7 |

## What changed

- **Stability.** Tweedie GPBoost needed 33 fixed-kernel refits before and 9
  after. In the unguarded run its worst setting CRPS fell from 110.7 to
  4.64 mm. Unguarded and guarded Tweedie GPBoost results now nearly agree,
  so the guard no longer drives its scores. The unguarded Tweedie GP can
  still explode on a few Pacific NW sparse days.
- **Ranking.** Tweedie GPBoost still leads 3 of 13 settings, now Florida
  gap/sparse and Pacific NW scattered/standard and gap/sparse. Across all
  CRPS paired comparisons, intervals favouring it rose from 28 to 37 and
  those against it fell from 18 to 13 (`paired_differences.csv`).
- **MeteoSwiss is unchanged in substance.** The square-root Gaussian GP
  still leads all four settings, and Tweedie GPBoost still trails the
  Tweedie GP. The mean gap roughly halves (for example 0.396 → 0.143 mm
  in gap/sparse) while the daily median gap stays near zero.
- **Costs.** Fixing the range also makes the Gaussian GPs slightly
  worse (MeteoSwiss scattered/standard square-root GP 1.185 → 1.205).
  Tweedie GPBoost RMSE rises in Florida scattered/standard (10.74 →
  12.21 mm) even though its CRPS barely moves.

## Files

- `main/`, `unguarded/`, `power_1_3/`, `power_1_7/`: the same tables as
  the per-day runs, plus `pooled_kernels.csv` with the pooled variance
  and range for every dataset, setup, repeat, date and family.
- `comparison_scores.csv`: CRPS, RMSE and Brier score, per day and pooled, for every run.
- `comparison_settings.csv`: leader, Tweedie GPBoost rank, mean and median
  daily CRPS gap to the Tweedie GP, worst daily MSE ratio and paired
  interval counts for the main run.
- `comparison_fit_status.csv`: fit status counts per model.
