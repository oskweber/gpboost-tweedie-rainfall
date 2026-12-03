"""Figures and tables for the simulation study (reads results/simulation, writes figures there)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "simulation"
FOCAL = "Tweedie GPBoost"
BASELINES = ["Sqrt Gaussian GP", "Tweedie GP", "Tweedie trees", "Hurdle spatial GP"]
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
DIVERGING = LinearSegmentedColormap.from_list("bluegrayred", ["#1757ac", "#84b9f3", "#efefef", "#f3a0a0", "#c42a2b"])
FAMILY = {"tweedie": "Tweedie data", "censored": "Censored power-Gaussian data"}
TEXT, MUTED = "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def load():
    verdict = pd.read_csv(OUT / "verdict.csv")
    paired = pd.read_csv(OUT / "paired.csv").merge(verdict.drop(columns=["relative_difference", "lower_95",
                                                                          "upper_95"]), on="cell")
    return verdict, paired


def heatmap(verdict):
    grid = verdict[verdict.designs.str.contains("dry_x_signal") & verdict.covariate_range_km.eq(15)]
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.6), constrained_layout=True)
    norm = TwoSlopeNorm(vcenter=0, vmin=-0.15, vmax=0.15)
    for row, family in enumerate(FAMILY):
        for col, shape in enumerate(("linear", "nonlinear")):
            ax = axes[row, col]
            part = grid[grid.family.eq(family) & grid.signal_shape.isin([shape, "none"])]
            table = part.pivot(index="signal_share", columns="dry_target", values="relative_difference")
            image = ax.imshow(table.to_numpy(), cmap=DIVERGING, norm=norm, origin="lower", aspect="auto")
            for (i, share), (j, dry) in ((a, b) for a in enumerate(table.index) for b in enumerate(table.columns)):
                cell = part[part.signal_share.eq(share) & part.dry_target.eq(dry)].iloc[0]
                mark = {"Tweedie GPBoost better": " ▼", "Tweedie GPBoost worse": " ▲"}.get(cell.outcome, "")
                ax.text(j, i - 0.12, f"{100 * cell.relative_difference:+.0f}%{mark}", ha="center", va="center",
                        fontsize=8.5, color=TEXT)
                ax.text(j, i + 0.22, short(cell.best_alternative), ha="center", va="center", fontsize=6.5,
                        color=MUTED)
            ax.set_xticks(range(len(table.columns)), [f"{d:.0%}" for d in table.columns])
            ax.set_yticks(range(len(table.index)), [f"{s:.0%}" for s in table.index])
            ax.set_xlabel("Share of dry gauges")
            ax.set_ylabel("Covariate share of latent variance")
            ax.set_title(f"{FAMILY[family].split()[0]} data, {shape} effect", fontsize=9, color=TEXT, loc="left")
    bar = fig.colorbar(image, ax=axes, shrink=0.6, label="CRPS of Tweedie GPBoost vs best alternative")
    bar.ax.yaxis.set_major_formatter(lambda v, _: f"{100 * v:+.0f}%")
    fig.suptitle("Where Tweedie GPBoost wins: blue is better, red worse. ▼/▲: 95% interval excludes 0.\n"
                 "Small text names the best alternative. 100 training gauges, 40 fields per cell.",
                 fontsize=9, color=TEXT, x=0.02, ha="left")
    fig.savefig(OUT / "fig_dry_x_signal.png", dpi=200)
    plt.close(fig)


def short(name):
    return {"Sqrt Gaussian GP": "sqrt GP", "Hurdle spatial GP": "hurdle GP", "Tweedie trees": "Tw trees",
            "Tweedie GP": "Tw GP", "Hurdle trees": "hurdle trees", "Gaussian GPBoost": "Gauss GPBoost",
            "Gaussian GP": "Gauss GP", "IDW": "IDW"}.get(name, name)


def slices(paired, design, column, label, ticks, panels=None):
    data = paired[paired.designs.str.contains(design) & paired.metric.eq("crps") & paired.baseline.isin(BASELINES)]
    if design != "density":
        data = data[data.n_train.eq(100)]
    if design != "skewness":
        data = data[data["skew"].eq("mid")]
    if design != "covariate_scale":
        data = data[data.covariate_range_km.eq(15)]
    panels = panels or [(f, d, 0.5 if s == "nonlinear" else 0.0, s) for f in FAMILY for s in ("none", "nonlinear")
                        for d in (0.4, 0.8)]
    fig, axes = plt.subplots(2, len(panels) // 2, figsize=(2.5 * len(panels) // 2, 5), sharey=True,
                             constrained_layout=True)
    for ax, (family, dry, share, shape) in zip(axes.flat, panels):
        part = data[data.family.eq(family) & data.dry_target.eq(dry) & data.signal_shape.eq(shape)
                    & data.signal_share.eq(share)]
        ax.axhline(0, color=MUTED, lw=0.8)
        for color, baseline in zip(COLORS, BASELINES):
            line = part[part.baseline.eq(baseline)].sort_values(column, key=ticks)
            x = np.arange(len(line))
            ax.plot(x, 100 * line.relative_difference, color=color, lw=2, marker="o", ms=4, label=baseline)
            ax.fill_between(x, 100 * line.lower_95 / line.baseline_mean, 100 * line.upper_95 / line.baseline_mean,
                            color=color, alpha=0.12, lw=0)
            ax.set_xticks(x, line[column].astype(str))
        signal = "no covariate signal" if shape == "none" else f"{share:.0%} {shape} signal"
        ax.set_title(f"{FAMILY[family].split()[0]} data, {dry:.0%} dry,\n{signal}", fontsize=8.5, loc="left",
                     color=TEXT)
        ax.set_xlabel(label)
    for ax in axes[:, 0]:
        ax.set_ylabel("CRPS difference, Tweedie GPBoost\nminus baseline (% of baseline)")
    axes[0, 0].legend(fontsize=7.5, frameon=False, loc="best")
    fig.savefig(OUT / f"fig_{design}.png", dpi=200)
    plt.close(fig)


def markdown(verdict, paired):
    lines = ["| Cell | Data | Dry (target / seen) | Signal | Covariate range | Gauges | Skew | Leader | "
             "vs best alternative | Outcome |", "|---|---|---|---|---:|---:|---|---|---|---|"]
    for row in verdict.sort_values(["family", "designs", "signal_shape", "signal_share", "dry_target",
                                    "n_train"]).itertuples():
        lines.append(f"| {row.cell} | {row.family} | {row.dry_target:.0%} / {row.dry_observed:.0%} | "
                     f"{row.signal_share:.0%} {row.signal_shape} | {row.covariate_range_km} km | {row.n_train} | {row.skew} | {row.leader} | "
                     f"{100 * row.relative_difference:+.1f}% vs {row.best_alternative} "
                     f"[{100 * row.lower_95 / row.best_alternative_crps:+.1f}, "
                     f"{100 * row.upper_95 / row.best_alternative_crps:+.1f}] | {row.outcome} |")
    (OUT / "verdict_table.md").write_text("\n".join(lines) + "\n")


def main():
    verdict, paired = load()
    heatmap(verdict)
    slices(paired, "density", "n_train", "Training gauges in 100 km × 100 km", lambda s: s)
    order = {"low": 0, "mid": 1, "high": 2}
    slices(paired, "skewness", "skew", "Skewness of wet amounts", lambda s: s.map(order))
    panels = [(f, d, share, shape) for f in FAMILY for d in (0.4, 0.8)
              for share, shape in ((0.5, "linear"), (0.75, "nonlinear"))]
    slices(paired, "covariate_scale", "covariate_range_km", "Covariate field range, km", lambda s: s, panels)
    markdown(verdict, paired)


if __name__ == "__main__":
    main()
