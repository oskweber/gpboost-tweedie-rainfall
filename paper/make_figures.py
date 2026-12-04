"""Figures and LaTeX tables for the semester paper, generated from the
committed results of oskweber/gpboost-tweedie-rainfall (main branch).

Usage: python make_figures.py <repo_dir> <paper_dir>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(exist_ok=True, parents=True)
TAB.mkdir(exist_ok=True, parents=True)

# Palette (validated reference palette, light mode): fixed slots per model.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e4e4e4"
MODEL_COLOR = {"Tweedie GPBoost": BLUE, "Sqrt Gaussian GP": ORANGE, "Tweedie GP": AQUA}
DIVERGING = LinearSegmentedColormap.from_list(
    "bluered", ["#1757ac", "#6aabf1", "#efefef", "#f39a9a", "#c42f30"])

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Pagella", "Palatino", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "lines.linewidth": 2,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

DATASETS = {"meteoswiss_daily": "MeteoSwiss", "noaa_florida": "Florida",
            "noaa_pacific_nw": "Pacific NW", "swiss_sic97": "SIC97"}
SCEN = {"scattered_standard": "scattered, standard", "scattered_sparse": "scattered, sparse",
        "spatial_gap_standard": "gap, standard", "spatial_gap_sparse": "gap, sparse",
        "original": "original split"}
SCEN_ORDER = list(SCEN)
MODELS = ["IDW", "Gaussian GP", "Sqrt Gaussian GP", "Gaussian GPBoost", "Tweedie trees",
          "Tweedie GP", "Tweedie GPBoost", "Hurdle trees", "Hurdle spatial GP"]
SHORT = {"IDW": "IDW", "Gaussian GP": "GGP", "Sqrt Gaussian GP": "$\\sqrt{}$GGP",
         "Gaussian GPBoost": "GGPB", "Tweedie trees": "TwT", "Tweedie GP": "TwGP",
         "Tweedie GPBoost": "TwGPB", "Hurdle trees": "HuT", "Hurdle spatial GP": "HuGP"}


def setting_label(d, s):
    return f"{DATASETS[d]}, {SCEN[s]}"


def order_settings(df):
    df = df.copy()
    df["_d"] = df.dataset.map(list(DATASETS).index)
    df["_s"] = df.scenario.map(SCEN_ORDER.index)
    return df.sort_values(["_d", "_s"]).drop(columns=["_d", "_s"])


def write(name, text):
    (TAB / name).write_text(text)


# ---------------------------------------------------------------- simulation
cells = pd.read_csv(REPO / "results/simulation/verdict.csv")
sim_summary = pd.read_csv(REPO / "results/simulation/summary.csv")
sim_paired = pd.read_csv(REPO / "results/simulation/paired.csv")

# Figure: dry share x signal grid
grid = cells[cells.designs.str.contains("dry_x_signal")].copy()
grid["sig"] = np.where(grid.signal_shape == "none", "none",
                       (grid.signal_share * 100).astype(int).astype(str) + "% " + grid.signal_shape)
rows = ["none", "25% linear", "50% linear", "75% linear",
        "25% nonlinear", "50% nonlinear", "75% nonlinear"]
cols = [0.2, 0.4, 0.6, 0.8]
fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.0), sharey=True)
lim = 100 * grid.relative_difference.abs().max()
norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
for ax, fam, title in zip(axes, ["tweedie", "censored"],
                          ["Tweedie-generated data", "Censored power-Gaussian data"]):
    sub = grid[grid.family == fam]
    M = np.full((len(rows), len(cols)), np.nan)
    O = np.empty((len(rows), len(cols)), dtype=object)
    for _, r in sub.iterrows():
        i, j = rows.index(r.sig), cols.index(r.dry_target)
        M[i, j] = 100 * r.relative_difference
        O[i, j] = r.outcome
    ax.imshow(M, cmap=DIVERGING, norm=norm, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            if np.isnan(M[i, j]):
                continue
            sig = O[i, j] != "no clear difference"
            ax.text(j, i, f"{M[i, j]:+.1f}" + ("*" if sig else ""), ha="center", va="center",
                    fontsize=7.5, color="white" if abs(M[i, j]) > 10 else TEXT,
                    fontweight="bold" if sig else "normal")
    ax.set_xticks(range(len(cols)), [f"{int(c*100)}%" for c in cols])
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("share of dry gauges")
    ax.set_title(title)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel("covariate signal")
fig.savefig(FIG / "sim_dry_signal.pdf")
plt.close(fig)

# Figure: gauge density slice
dens = cells[cells.designs.str.contains("density")].copy()
fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.5), sharey=True)
series = [(0.4, "none", BLUE, "40% dry, no signal"), (0.8, "none", ORANGE, "80% dry, no signal"),
          (0.4, "nonlinear", AQUA, "40% dry, nonlinear"), (0.8, "nonlinear", YELLOW, "80% dry, nonlinear")]
for ax, fam, title in zip(axes, ["tweedie", "censored"],
                          ["Tweedie-generated data", "Censored power-Gaussian data"]):
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for dry, shape, col, lab in series:
        s = dens[(dens.family == fam) & (dens.dry_target == dry) & (dens.signal_shape == shape)].sort_values("n_train")
        y = 100 * s.relative_difference
        ax.plot(s.n_train, y, color=col, marker="o", ms=4, label=lab)
        sig = s.outcome != "no clear difference"
        ax.scatter(s.n_train[sig], y[sig], s=46, facecolors="none", edgecolors=col, lw=1.2)
    ax.set_xscale("log")
    ax.set_xticks([30, 60, 100, 200], ["30", "60", "100", "200"])
    ax.minorticks_off()
    ax.set_xlabel("training gauges")
    ax.set_title(title)
axes[0].set_ylabel("CRPS vs best alternative (%)")
axes[1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.savefig(FIG / "sim_density.pdf")
plt.close(fig)

# Figure: zero-rain calibration error across 108 cells, by model
fig, ax = plt.subplots(figsize=(6.2, 2.6))
order = sim_summary.groupby("model").zero_ece.median().sort_values().index.tolist()
for k, m in enumerate(order):
    x = sim_summary[sim_summary.model == m].zero_ece.values
    col = MODEL_COLOR.get(m, GRAY)
    jitter = (np.random.default_rng(k).random(len(x)) - 0.5) * 0.45
    ax.scatter(x, k + jitter, s=7, color=col, alpha=0.55, lw=0)
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    ax.plot([q1, q3], [k, k], color=TEXT, lw=2, solid_capstyle="round")
    ax.plot([med], [k], marker="|", ms=12, mew=2, color=TEXT)
ax.set_yticks(range(len(order)), order)
ax.invert_yaxis()
ax.set_xlabel("expected calibration error of P(no rain), one point per simulation cell")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
fig.savefig(FIG / "sim_zero_ece.pdf")
plt.close(fig)

# Table: verdict counts (recomputed from verdict.csv)
def counts(mask):
    s = cells[mask].outcome.value_counts()
    return (s.get("Tweedie GPBoost better", 0), s.get("no clear difference", 0),
            s.get("Tweedie GPBoost worse", 0))

g = cells.designs.str.contains("dry_x_signal")
cs = cells.designs.str.contains("covariate_scale")
de = cells.designs.str.contains("density")
rows_t = [
    ("Linear covariate effect (grid)", g & (cells.signal_shape == "linear")),
    ("Nonlinear covariate effect (grid)", g & (cells.signal_shape == "nonlinear")),
    ("No covariate signal (grid)", g & (cells.signal_shape == "none")),
    ("20\\,\\% dry (grid)", g & (cells.dry_target == 0.2)),
    ("40\\,\\% dry (grid)", g & (cells.dry_target == 0.4)),
    ("60--80\\,\\% dry (grid)", g & (cells.dry_target >= 0.6)),
    ("Nonlinear effect, 3\\,km covariates", cs & (cells.covariate_range_km == 3) & (cells.signal_shape == "nonlinear")),
    ("Nonlinear effect, 15\\,km covariates", cs & (cells.covariate_range_km == 15) & (cells.signal_shape == "nonlinear")),
    ("30--100 training gauges (density slice)", de & (cells.n_train <= 100)),
    ("200 training gauges (density slice)", de & (cells.n_train == 200)),
    ("All 108 cells", cells.cell.notna()),
]
lines = ["\\begin{tabular}{lrrr}", "\\toprule",
         "Condition & Better & No clear difference & Worse \\\\", "\\midrule"]
for lab, m in rows_t:
    b, n, w = counts(m)
    if lab.startswith("All"):
        lines.append("\\midrule")
    lines.append(f"{lab} & {b} & {n} & {w} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("sim_counts.tex", "\n".join(lines) + "\n")

# Table: paired comparisons in simulation (CRPS and Brier vs three baselines)
lines = ["\\begin{tabular}{llrr}", "\\toprule",
         "Score & Tweedie GPBoost vs & Better & Worse \\\\", "\\midrule"]
names = {"crps": "CRPS", "brier": "Brier, $P(Y=0)$", "brier_10mm": "Brier, $P(Y\\ge 10)$"}
for met in ["crps", "brier", "brier_10mm"]:
    for b in ["Sqrt Gaussian GP", "Tweedie GP", "Tweedie trees"]:
        q = sim_paired[(sim_paired.metric == met) & (sim_paired.baseline == b)]
        lines.append(f"{names[met]} & {b} & {(q.upper_95 < 0).sum()} & {(q.lower_95 > 0).sum()} \\\\")
    if met != "brier_10mm":
        lines.append("\\addlinespace")
lines += ["\\bottomrule", "\\end{tabular}"]
write("sim_paired.tex", "\n".join(lines) + "\n")

# Appendix longtable of all 108 cells
fam = {"tweedie": "Tw", "censored": "Cen"}
outc = {"Tweedie GPBoost better": "better", "Tweedie GPBoost worse": "worse",
        "no clear difference": "--"}
lines = []
for _, r in cells.sort_values("cell").iterrows():
    sig = "none" if r.signal_shape == "none" else f"{int(r.signal_share*100)}\\,\\% {r.signal_shape[:3]}."
    lines.append(
        f"{r.cell} & {fam[r.family]} & {int(r.dry_target*100)} / {r.dry_observed*100:.0f} & {sig} & "
        f"{int(r.covariate_range_km)} & {int(r.n_train)} & {r["skew"]} & {SHORT[r.best_alternative]} & "
        f"{100*r.relative_difference:+.1f} & {outc[r.outcome]} \\\\")
write("sim_cells_rows.tex", "\n".join(lines) + "\n")

# ---------------------------------------------------------------- gauge benchmark
summ = pd.read_csv(REPO / "results/pooled/main/summary.csv")
paired = pd.read_csv(REPO / "results/pooled/main/paired_differences.csv")

# Data panel table
lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Panel & Dates & Stations & Gauges/day & Dry share & Mean (mm) & Elevation (m) \\\\", "\\midrule"]
for key in DATASETS:
    d = pd.read_csv(REPO / f"data/{key}.csv")
    lines.append(f"{DATASETS[key]} & {d.date.nunique()} & {d.station.nunique()} & "
                 f"{d.groupby('date').size().median():.0f} & {(d.rain_mm == 0).mean()*100:.0f}\\,\\% & "
                 f"{d.rain_mm.mean():.1f} & {d.elevation_m.min():.0f}--{d.elevation_m.max():.0f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("data_panels.tex", "\n".join(lines) + "\n")

# Main CRPS table
tab = summ.pivot_table(index=["dataset", "scenario"], columns="model", values="crps").reset_index()
tab = order_settings(tab)
lines = ["\\begin{tabular}{l" + "r" * len(MODELS) + "}", "\\toprule",
         "Setting & " + " & ".join(SHORT[m] for m in MODELS) + " \\\\", "\\midrule"]
prev = None
for _, r in tab.iterrows():
    if prev is not None and r.dataset != prev:
        lines.append("\\addlinespace")
    prev = r.dataset
    vals = r[MODELS].astype(float)
    best = vals.min()
    cellsx = []
    for m in MODELS:
        s = f"{vals[m]:.3f}"
        if np.isclose(vals[m], best):
            s = "\\textbf{" + s + "}"
        cellsx.append(s)
    lab = f"{DATASETS[r.dataset]}, {SCEN[r.scenario]}"
    lines.append(lab + " & " + " & ".join(cellsx) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_crps.tex", "\n".join(lines) + "\n")

# Leader / gap table + figure
rows = []
for (d, s), gdf in summ.groupby(["dataset", "scenario"]):
    gdf = gdf.set_index("model")
    focal = gdf.loc["Tweedie GPBoost", "crps"]
    alt = gdf.drop("Tweedie GPBoost").crps
    ba = alt.idxmin()
    rank = int((gdf.crps < focal).sum() + 1)
    pr = paired[(paired.dataset == d) & (paired.scenario == s) & (paired.metric == "crps") & (paired.baseline == ba)]
    lo = hi = np.nan
    if len(pr) and not np.isnan(pr.lower_95.iloc[0]):
        lo, hi = 100 * pr.lower_95.iloc[0] / alt[ba], 100 * pr.upper_95.iloc[0] / alt[ba]
    rows.append(dict(dataset=d, scenario=s, leader=gdf.crps.idxmin(), rank=rank, focal=focal,
                     best_alt=ba, alt=alt[ba], rel=100 * (focal / alt[ba] - 1), lo=lo, hi=hi))
lead = order_settings(pd.DataFrame(rows))
lines = ["\\begin{tabular}{llrrlr}", "\\toprule",
         "Setting & Leader & Rank & TwGPB & Best alternative & Gap (\\%) \\\\", "\\midrule"]
for _, r in lead.iterrows():
    ci = "" if np.isnan(r.lo) else f" [{r.lo:+.1f}, {r.hi:+.1f}]"
    lines.append(f"{setting_label(r.dataset, r.scenario)} & {SHORT[r.leader]} & {r['rank']} & {r.focal:.3f} & "
                 f"{SHORT[r.best_alt]} ({r.alt:.3f}) & {r.rel:+.1f}{ci} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_leaders.tex", "\n".join(lines) + "\n")

fig, ax = plt.subplots(figsize=(6.2, 3.4))
lb = lead[lead.dataset != "swiss_sic97"].reset_index(drop=True)
ax.axvline(0, color=TEXT2, lw=0.8)
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
for i, r in lb.iterrows():
    col = BLUE if r.rel < 0 else ORANGE
    ax.plot([r.lo, r.hi], [i, i], color=col, lw=2, solid_capstyle="round", alpha=0.6)
    ax.plot([r.rel], [i], "o", color=col, ms=6, mec="white", mew=1)
    ax.text(max(r.hi, r.rel) + 0.6, i, f"vs {r.best_alt}", va="center", fontsize=7, color=TEXT2)
ax.set_yticks(range(len(lb)), [setting_label(d, s) for d, s in zip(lb.dataset, lb.scenario)])
ax.invert_yaxis()
ax.set_xlabel("Tweedie GPBoost CRPS relative to the best alternative (%), 95% bootstrap interval")
ax.set_xlim(min(-6, lb.lo.min() - 1), lb.hi.max() + 12)
fig.savefig(FIG / "bench_gap.pdf")
plt.close(fig)

# Zero-rain probability: Brier and ECE per dataset for selected models
sel = ["Sqrt Gaussian GP", "Gaussian GP", "Tweedie GP", "Tweedie GPBoost", "Tweedie trees", "Hurdle spatial GP", "IDW"]
z = summ[summ.dataset != "swiss_sic97"]
agg = z.groupby(["dataset", "model"])[["brier", "zero_ece", "brier_1mm", "brier_10mm"]].agg(["min", "max"])
lines = ["\\begin{tabular}{lllll}", "\\toprule",
         "Model & \\multicolumn{2}{c}{Brier score, $P(Y=0)$} & \\multicolumn{2}{c}{Calibration error, $P(Y=0)$} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         " & MeteoSwiss & NOAA (FL, PNW) & MeteoSwiss & NOAA (FL, PNW) \\\\", "\\midrule"]
for m in sel:
    ms = z[(z.model == m) & (z.dataset == "meteoswiss_daily")]
    no = z[(z.model == m) & (z.dataset != "meteoswiss_daily")]
    lines.append(f"{m} & {ms.brier.min():.3f}--{ms.brier.max():.3f} & {no.brier.min():.3f}--{no.brier.max():.3f} & "
                 f"{ms.zero_ece.min():.3f}--{ms.zero_ece.max():.3f} & {no.zero_ece.min():.3f}--{no.zero_ece.max():.3f} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_zero.tex", "\n".join(lines) + "\n")

# Who has the best threshold Brier score in each of the 12 multi-day settings
lines = ["\\begin{tabular}{lll}", "\\toprule", "Score & Best model (number of settings out of 12) \\\\", "\\midrule"]
lab = {"brier": "$P(Y=0)$", "brier_1mm": "$P(Y\\ge 1)$", "brier_5mm": "$P(Y\\ge 5)$",
       "brier_10mm": "$P(Y\\ge 10)$", "brier_20mm": "$P(Y\\ge 20)$", "crps": "CRPS"}
for met in ["crps", "brier", "brier_1mm", "brier_5mm", "brier_10mm", "brier_20mm"]:
    w = z.loc[z.groupby(["dataset", "scenario"])[met].idxmin()].model.value_counts()
    lines.append(f"{lab[met]} & " + ", ".join(f"{k} ({v})" for k, v in w.items()) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_winners_rows.tex", "\n".join(lines[4:-2]) + "\n")

# Reliability diagrams pooled over the four holdouts of each panel
rel = pd.read_csv(REPO / "results/pooled/main/zero_reliability.csv")
fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.4), sharey=True)
for ax, d in zip(axes, ["meteoswiss_daily", "noaa_florida", "noaa_pacific_nw"]):
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls=(0, (3, 2)))
    for m, col in MODEL_COLOR.items():
        r = rel[(rel.dataset == d) & (rel.model == m)].copy()
        r["fw"], r["ow"] = r.forecast * r.n, r.observed * r.n
        b = r.groupby("bin")[["fw", "ow", "n"]].sum()
        b = b[b.n >= 20]
        ax.plot(b.fw / b.n, b.ow / b.n, color=col, marker="o", ms=3.5, lw=1.6, label=m)
    ax.set_title(DATASETS[d])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("forecast P(no rain)")
axes[0].set_ylabel("observed dry frequency")
axes[2].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
fig.savefig(FIG / "bench_reliability.pdf")
plt.close(fig)

# Per-day vs pooled comparison
cmp = pd.read_csv(REPO / "results/pooled/comparison_settings.csv", header=[0, 1], index_col=[0, 1])
cmp.index.names = ["dataset", "scenario"]
cmp = cmp.reset_index()
cmp.columns = ["dataset", "scenario"] + [f"{a}_{b}" for a, b in cmp.columns[2:]]
cmp = order_settings(cmp)
lines = ["\\begin{tabular}{lllrr}", "\\toprule",
         "Setting & Leader, per-day kernels & Leader, pooled kernels & \\multicolumn{2}{c}{TwGPB rank} \\\\",
         "\\cmidrule(lr){4-5}", " & & & per day & pooled \\\\", "\\midrule"]
for _, r in cmp.iterrows():
    lines.append(f"{setting_label(r.dataset, r.scenario)} & {SHORT[r.per_day_leader]} & {SHORT[r.pooled_leader]} & "
                 f"{int(r.per_day_focal_rank)} & {int(r.pooled_focal_rank)} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_pooled.tex", "\n".join(lines) + "\n")

# Power: fixed p (earlier version of the code, commit d5b9b78) vs GPBoost's estimate (current)
import subprocess, io
def old_csv(path):
    out = subprocess.run(["git", "-C", str(REPO), "show", f"d5b9b78:{path}"], capture_output=True, check=True).stdout
    return pd.read_csv(io.BytesIO(out))
runs = {"1.3": pd.read_csv(REPO / "results/pooled/power_1_3/summary.csv"),
        "1.5": old_csv("results/pooled/main/summary.csv"),
        "1.7": pd.read_csv(REPO / "results/pooled/power_1_7/summary.csv"),
        "est": pd.read_csv(REPO / "results/pooled/main/summary.csv")}
pw = {k: v[v.scenario == "scattered_standard"].set_index(["dataset", "model"]).crps for k, v in runs.items()}
kern = pd.read_csv(REPO / "results/pooled/main/pooled_kernels.csv")
pest = kern[kern.tweedie_power.notna()].groupby(["dataset", "family"]).tweedie_power.median()
lines = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{Tweedie GP} & \\multicolumn{4}{c}{Tweedie GPBoost} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "Panel & $p=1.3$ & $1.5$ & $1.7$ & est. & $p=1.3$ & $1.5$ & $1.7$ & est. \\\\", "\\midrule"]
for d in ["meteoswiss_daily", "noaa_florida", "noaa_pacific_nw"]:
    cellsx = []
    for m, fam in [("Tweedie GP", "tweedie"), ("Tweedie GPBoost", "tweedie_boosted")]:
        cellsx += [f"{pw[k][(d, m)]:.3f}" for k in ["1.3", "1.5", "1.7"]]
        cellsx.append(f"{pw['est'][(d, m)]:.3f} ({pest[(d, fam)]:.2f})")
    lines.append(f"{DATASETS[d]} & " + " & ".join(cellsx) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_power.tex", "\n".join(lines) + "\n")

# Leads of Tweedie GPBoost with fixed and estimated p, per run
leads = pd.read_csv(REPO / "results/estimated_power/leads.csv").set_index("run")
order = [("per-day", "Per-day kernels", 13), ("pooled", "Pooled kernels (main)", 13),
         ("pooled unguarded", "Pooled kernels, unguarded", 13), ("+ ERA5", "Pooled, + ERA5", 12),
         ("+ terrain", "Pooled, + terrain", 12), ("+ terrain + ERA5", "Pooled, + terrain + ERA5", 12)]
lines = ["\\begin{tabular}{lrr}", "\\toprule", "Run & $p=1.5$ fixed & $p$ estimated \\\\", "\\midrule"]
for k, lab, n in order:
    r = leads.loc[k]
    lines.append(f"{lab} & {r.leader_fixed_p} of {n} & {r.leader_estimated_p} of {n} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("power_leads.tex", "\n".join(lines) + "\n")

# Covariates: best-set comparison
cb = order_settings(pd.read_csv(REPO / "results/covariates/comparison_best_set.csv"))
lines = ["\\begin{tabular}{lllrl}", "\\toprule",
         "Setting & Leader (covariates) & TwGPB covariates & Rank & Gap to best alternative \\\\", "\\midrule"]
for _, r in cb.iterrows():
    lines.append(f"{setting_label(r.dataset, r.scenario)} & {SHORT[r.leader]} ({r.leader_covariates.replace('coordinates + elevation', 'base')}) & "
                 f"{r.focal_covariates.replace('coordinates + elevation', 'base')} & {int(r.focal_rank)} & {100*r.relative_difference:+.1f}\\,\\% \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("cov_best.tex", "\n".join(lines) + "\n")

# Fit status
fs = pd.read_csv(REPO / "results/pooled/comparison_fit_status.csv")
sf = pd.read_csv(REPO / "results/simulation/fit_status.csv")
lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Gauges, per-day kernels} & \\multicolumn{2}{c}{Gauges, pooled kernels} & Simulation \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-6}",
         "Model & fixed kernel & IDW fallback & fixed kernel & IDW fallback & fixed / IDW \\\\", "\\midrule"]
for m in ["Tweedie GP", "Tweedie GPBoost", "Hurdle spatial GP", "Gaussian GPBoost"]:
    def get(col, st):
        q = fs[(fs.model == m) & (fs.status == st)][col]
        return int(q.sum()) if len(q) else 0
    def gs(st):
        q = sf[(sf.model == m) & (sf.status == st)].fits
        return int(q.sum()) if len(q) else 0
    lines.append(f"{m} & {get('per_day','fixed_kernel')} & {get('per_day','IDW_fallback')} & "
                 f"{get('pooled','fixed_kernel')} & {get('pooled','IDW_fallback')} & {gs('fixed_kernel')} / {gs('IDW_fallback')} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("fit_status.tex", "\n".join(lines) + "\n")

print("done")

# Weather regimes (averaged over the four holdouts; exploratory)
w = pd.read_csv(REPO / "results/pooled/main/weather_regimes.csv")
w = w[w.dataset != "swiss_sic97"]
ms = ["Sqrt Gaussian GP", "Tweedie GP", "Tweedie GPBoost"]
q = w[w.model.isin(ms)].pivot_table(index=["dataset", "weather"], columns="model", values="crps")
dd = w[w.model == "Tweedie GPBoost"].groupby(["dataset", "weather"]).days.mean()
lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
         "Panel & Training-day regime & Days & Sqrt Gaussian GP & Tweedie GP & Tweedie GPBoost \\\\", "\\midrule"]
prev = None
for (d, reg), r in q.iterrows():
    if prev is not None and d != prev:
        lines.append("\\addlinespace")
    prev = d
    best = r.min()
    vals = [("\\textbf{%.3f}" if np.isclose(r[m], best) else "%.3f") % r[m] for m in ms]
    lines.append(f"{DATASETS[d]} & {reg} & {dd[(d, reg)]:.0f} & " + " & ".join(vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_weather.tex", "\n".join(lines) + "\n")
