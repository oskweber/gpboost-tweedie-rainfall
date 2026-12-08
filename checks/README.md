# Sensitivity checks

Checks added after review, reported in Appendix B.3 of the paper.

- `test_gauges_in_pooling.py <repo>`: share of test gauge-dates whose gauge is a training gauge on another date of the same holdout setting (and so can enter the pooled kernel fit).
- `pooling_and_recorded_zero.py <repo> <panel> <setting> <repeat> <cut_mm>`: for the square-root Gaussian GP, the Tweedie GP and Tweedie GPBoost, refits the pooled kernels without the target date's test gauges, and scores the forecast of a recorded zero, P(Y < cut), against P(Y = 0). `run_panels.sh` runs repeat 0 of every setting of the five multi-day panels (cut 0.05 mm for MeteoSwiss and DWD, 0.127 mm, half of 0.01 inch, for the NOAA panels).
- `recorded_zero_simulation.py <repo> <fields> <output.csv>`: the same recorded-zero comparison on the first fields of every simulation cell (cut 0.05 mm, the rounding of the simulator).

Outputs are in `results/checks/`.
