# Sensitivity checks

Checks added after review, reported in Appendix B.3 of the paper.

- `test_gauges_in_pooling.py <repo>`: share of test gauge-dates whose gauge is a training gauge on another date of the same holdout setting (and so can enter the pooled kernel fit).
- `pooling_and_recorded_zero.py <repo> <panel> <setting> <repeat> <cut_mm>`: for the square-root Gaussian GP, the Tweedie GP and Tweedie GPBoost, refits the pooled kernels without the target date's test gauges, and scores the forecast of a recorded zero, P(Y < cut), against P(Y = 0). `run_panels.sh` runs repeat 0 of every setting of the five multi-day panels (cut 0.05 mm for MeteoSwiss and DWD, 0.127 mm, half of 0.01 inch, for the NOAA panels).
- `recorded_zero_simulation.py <repo> <fields> <output.csv>`: the same recorded-zero comparison on the first fields of every simulation cell (cut 0.05 mm, the rounding of the simulator).
- `calibration_intervals.py <repo>`: reruns repeat 0 of every setting of the five multi-day panels, without covariates and (Arizona, southern Germany) with radar, for the square-root Gaussian GP, the Tweedie GP and Tweedie GPBoost, and gives 95 % date-level bootstrap intervals for the difference in the calibration error of P(Y = 0). Writes `calibration_daily_bins.csv` (forecasts per date and probability bin) and `calibration_intervals.csv`.
- `radar_rounds.py <repo>`: reruns repeat 0 of every radar setting for Tweedie trees and Tweedie GPBoost with 40 (main) and 200 boosting rounds, and the square-root Gaussian GP as the reference. Writes `radar_rounds.csv`.
- `boosting_sensitivity.py <repo>`: reruns repeat 0 of every multi-day setting of the original panels (no covariates) and of the radar panels (with radar), on every second date, for Tweedie trees and Tweedie GPBoost under ten boosting settings (rounds, learning rate, tree depth and leaves, gauges per leaf), with IDW and the square-root Gaussian GP as references. Writes `boosting_sensitivity.csv` (per date: CRPS, zero-rain Brier score and calibration bins).

Outputs are in `results/checks/`.
