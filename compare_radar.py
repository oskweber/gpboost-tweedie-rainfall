"""Compare the radar panels (data/radar_panels) with and without the radar covariates.

Writes the same tables as compare_covariates.py: the Arizona panel to results/radar_panels and the
southern Germany panel to results/radar_panels/germany.
"""
from compare_covariates import ROOT, main

RUNS = {"coordinates + elevation": "results/radar_panels/base", "+ radar": "results/radar_panels/radar",
        "+ radar + quality": "results/radar_panels/radar_radar_quality"}
GERMANY_RUNS = {"coordinates + elevation": "results/radar_panels/germany/base",
                "+ radar": "results/radar_panels/germany/radar"}

if __name__ == "__main__":
    main(RUNS, ROOT / "results" / "radar_panels")
    main(GERMANY_RUNS, ROOT / "results" / "radar_panels" / "germany")
