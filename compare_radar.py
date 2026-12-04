"""Compare the radar panels (data/radar_panels) with and without the radar covariates.

Writes the same tables as compare_covariates.py to results/radar_panels.
"""
from compare_covariates import ROOT, main

RUNS = {"coordinates + elevation": "results/radar_panels/base", "+ radar": "results/radar_panels/radar",
        "+ radar + quality": "results/radar_panels/radar_radar_quality"}

if __name__ == "__main__":
    main(RUNS, ROOT / "results" / "radar_panels")
