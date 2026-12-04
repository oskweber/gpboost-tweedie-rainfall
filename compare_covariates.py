"""Compare the pooled benchmark with and without the terrain and ERA5 covariates."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RUNS = {"coordinates + elevation": "results/pooled/main", "+ terrain": "results/covariates/terrain",
        "+ ERA5": "results/covariates/era5", "+ terrain + ERA5": "results/covariates/terrain_era5"}
FOCAL = "Tweedie GPBoost"
METRICS = ["crps", "brier", "brier_1mm", "brier_10mm", "zero_ece", "mae", "rmse"]


def main(runs=RUNS, out=ROOT / "results" / "covariates"):
    frames = []
    for label, folder in runs.items():
        summary = pd.read_csv(ROOT / folder / "summary.csv").query("dataset != 'swiss_sic97'")
        frames.append(summary.assign(covariates=label)[["covariates", "dataset", "scenario", "model", *METRICS]])
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(out / "comparison_scores.csv", index=False, float_format="%.6g")
    rows = []
    for (label, dataset, scenario), frame in scores.groupby(["covariates", "dataset", "scenario"], sort=False):
        frame = frame.sort_values("crps").reset_index(drop=True)
        focal = frame[frame.model.eq(FOCAL)].iloc[0]
        best_other = frame[~frame.model.eq(FOCAL)].iloc[0]
        paired = pd.read_csv(ROOT / runs[label] / "paired_differences.csv").query(
            "dataset == @dataset and scenario == @scenario and metric == 'crps' and baseline == @best_other.model")
        rows.append((label, dataset, scenario, frame.model.iloc[0], int(frame.index[frame.model.eq(FOCAL)][0]) + 1,
                     focal.crps, best_other.model, best_other.crps, focal.crps / best_other.crps - 1,
                     paired.lower_95.iloc[0], paired.upper_95.iloc[0]))
    settings = pd.DataFrame(rows, columns=["covariates", "dataset", "scenario", "leader", "focal_rank", "focal_crps",
                                           "best_alternative", "best_alternative_crps", "relative_difference",
                                           "lower_95", "upper_95"])
    settings.to_csv(out / "comparison_settings.csv", index=False, float_format="%.6g")
    # Each model at its best covariate set. This selection uses test scores, so it is optimistic,
    # but equally for every model. It answers whether GPBoost's leads come from covariates helping
    # it or from covariates hurting the linear-trend models.
    best = scores.loc[scores.groupby(["dataset", "scenario", "model"]).crps.idxmin()]
    envelope = []
    for (dataset, scenario), frame in best.groupby(["dataset", "scenario"]):
        frame = frame.sort_values("crps").reset_index(drop=True)
        focal = frame[frame.model.eq(FOCAL)].iloc[0]
        other = frame[~frame.model.eq(FOCAL)].iloc[0]
        envelope.append((dataset, scenario, frame.model.iloc[0], frame.covariates.iloc[0],
                         int(frame.index[frame.model.eq(FOCAL)][0]) + 1, focal.crps, focal.covariates,
                         other.model, other.covariates, other.crps, focal.crps / other.crps - 1))
    pd.DataFrame(envelope, columns=["dataset", "scenario", "leader", "leader_covariates", "focal_rank", "focal_crps",
                                    "focal_covariates", "best_alternative", "alternative_covariates",
                                    "best_alternative_crps", "relative_difference"]).to_csv(
        out / "comparison_best_set.csv", index=False, float_format="%.6g")
    # How much each model gains from the covariates, relative to its own coordinates-only CRPS.
    base = scores[scores.covariates.eq("coordinates + elevation")].set_index(["dataset", "scenario", "model"]).crps
    gains = scores.assign(change=scores.set_index(["dataset", "scenario", "model"]).crps.to_numpy()
                          / base.reindex(pd.MultiIndex.from_frame(scores[["dataset", "scenario", "model"]])).to_numpy() - 1)
    gains.pivot_table(index=["dataset", "model"], columns="covariates", values="change", aggfunc="mean").to_csv(
        out / "comparison_gains.csv", float_format="%.4f")


if __name__ == "__main__":
    main()
