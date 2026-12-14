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
MODEL_COLOR = {"Tweedie GPBoost": BLUE, "Sqrt Gaussian GP": ORANGE, "Tweedie GP": AQUA, "Censored GP": YELLOW}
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
            "noaa_pacific_nw": "Pacific NW", "noaa_arizona": "Arizona",
            "dwd_germany": "S. Germany", "swiss_sic97": "SIC97"}
MULTI = [d for d in DATASETS if d != "swiss_sic97"]
# The Arizona and southern Germany panels live in data/radar_panels and have their own result folders;
# their base runs use the same setup (pooled kernels, estimated power, coordinates and elevation).
RADAR_DATA = {"noaa_arizona", "dwd_germany"}
BASE_RUNS = ["results/pooled/main", "results/radar_panels/base", "results/radar_panels/germany/base"]
RADAR_RUNS = ["results/radar_panels/radar", "results/radar_panels/germany/radar"]
# The censored GP was run afterwards into results/censored/, with the same folders (compare_censored.py).
CENSORED = "results/censored/"


def read_runs(runs, name):
    return pd.concat([pd.read_csv(REPO / r / name) for r in runs], ignore_index=True)


def panel_path(key):
    return REPO / ("data/radar_panels" if key in RADAR_DATA else "data") / f"{key}.csv"
SCEN = {"scattered_standard": "scattered, standard", "scattered_sparse": "scattered, sparse",
        "spatial_gap_standard": "gap, standard", "spatial_gap_sparse": "gap, sparse",
        "original": "original split"}
SCEN_ORDER = list(SCEN)
MODELS = ["IDW", "Gaussian GP", "Sqrt Gaussian GP", "Gaussian GPBoost", "Tweedie trees",
          "Tweedie GP", "Tweedie GPBoost", "Hurdle trees", "Hurdle spatial GP"]
SHORT = {"IDW": "IDW", "Gaussian GP": "GGP", "Sqrt Gaussian GP": "$\\sqrt{}$GGP",
         "Gaussian GPBoost": "GGPB", "Tweedie trees": "TwT", "Tweedie GP": "TwGP",
         "Tweedie GPBoost": "TwGPB", "Hurdle trees": "HuT", "Hurdle spatial GP": "HuGP", "Censored GP": "CenGP"}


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
sim_censored = pd.read_csv(REPO / CENSORED / "simulation/summary.csv").query("model == 'Censored GP'")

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

# Figure: zero-rain calibration error across 108 cells, by model
fig, ax = plt.subplots(figsize=(6.2, 2.6))
ece_all = pd.concat([sim_summary, sim_censored], ignore_index=True)
order = ece_all.groupby("model").zero_ece.median().sort_values().index.tolist()
for k, m in enumerate(order):
    x = ece_all[ece_all.model == m].zero_ece.values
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
summ = read_runs(BASE_RUNS, "summary.csv")
paired = read_runs(BASE_RUNS, "paired_differences.csv")
rsumm = read_runs(RADAR_RUNS, "summary.csv")
rpaired = read_runs(RADAR_RUNS, "paired_differences.csv")

# Data panel table
lines = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
         "Panel & Dates & Stations & Gauges/day & Dry share & Mean (mm) & Elevation (m) \\\\", "\\midrule"]
for key in DATASETS:
    d = pd.read_csv(panel_path(key))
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

# Gap of Tweedie GPBoost to the best other model in each setting (figure; no covariates)
rows = []
for (d, s), gdf in summ.groupby(["dataset", "scenario"]):
    gdf = gdf.set_index("model")
    focal = gdf.loc["Tweedie GPBoost", "crps"]
    alt = gdf.drop("Tweedie GPBoost").crps
    ba = alt.idxmin()
    pr = paired[(paired.dataset == d) & (paired.scenario == s) & (paired.metric == "crps") & (paired.baseline == ba)]
    lo = hi = np.nan
    if len(pr) and not np.isnan(pr.lower_95.iloc[0]):
        lo, hi = 100 * pr.lower_95.iloc[0] / alt[ba], 100 * pr.upper_95.iloc[0] / alt[ba]
    rows.append(dict(dataset=d, scenario=s, leader=gdf.crps.idxmin(), rank=int((gdf.crps < focal).sum() + 1),
                     focal=focal, best_alt=ba, alt=alt[ba], rel=100 * (focal / alt[ba] - 1), lo=lo, hi=hi))
lead = order_settings(pd.DataFrame(rows))

fig, ax = plt.subplots(figsize=(6.2, 4.6))
lb = lead[lead.dataset != "swiss_sic97"].reset_index(drop=True)
ax.axvline(0, color=TEXT2, lw=0.8)
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
for i, r in lb.iterrows():
    col = BLUE if r.rel < 0 else ORANGE
    ax.plot([r.lo, r.hi], [i, i], color=col, lw=2, solid_capstyle="round", alpha=0.6)
    ax.plot([r.rel], [i], "o", color=col, ms=5.5, mec="white", mew=1)
    ax.text(max(r.hi, r.rel) + 0.6, i, f"vs {r.best_alt}", va="center", fontsize=6.5, color=TEXT2)
for k in range(4, len(lb), 4):
    ax.axhline(k - 0.5, color=GRID, lw=0.8)
ax.set_yticks(range(len(lb)), [setting_label(d, s) for d, s in zip(lb.dataset, lb.scenario)], fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("Tweedie GPBoost CRPS relative to the best alternative (%), 95% bootstrap interval")
ax.set_xlim(min(-6, lb.lo.min() - 1), lb.hi.max() + 14)
fig.savefig(FIG / "bench_gap.pdf")
plt.close(fig)

# ---------------------------------------------------------------- probability of no rain
# Calibration error of P(Y=0): range over the four holdouts, per panel, without and with radar.
zsel = ["Sqrt Gaussian GP", "Gaussian GP", "Gaussian GPBoost", "IDW", "Tweedie trees", "Hurdle trees",
        "Hurdle spatial GP", "Tweedie GP", "Tweedie GPBoost"]
z = summ[summ.dataset != "swiss_sic97"]
csumm = read_runs([CENSORED + r[len("results/"):] for r in BASE_RUNS], "summary.csv").query("model == 'Censored GP'")
crsumm = read_runs([CENSORED + r[len("results/"):] for r in RADAR_RUNS], "summary.csv").query("model == 'Censored GP'")
zc = pd.concat([z, csumm[csumm.dataset != "swiss_sic97"]], ignore_index=True)
rc = pd.concat([rsumm, crsumm], ignore_index=True)
cols = [(d, zc[zc.dataset == d]) for d in MULTI] + [(d + "_radar", rc[rc.dataset == d]) for d in ["noaa_arizona", "dwd_germany"]]
zsel.insert(3, "Censored GP")
lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         " & \\multicolumn{5}{c}{Coordinates and elevation} & \\multicolumn{2}{c}{With radar} \\\\",
         "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}",
         "Model & " + " & ".join([DATASETS[d] for d in MULTI] + ["Arizona", "S. Germany"]) + " \\\\", "\\midrule"]
for m in zsel:
    vals = []
    for _, df in cols:
        q = df[df.model == m].zero_ece
        vals.append(f"{q.min():.2f}--{q.max():.2f}")
    lines.append(f"{m} & " + " & ".join(vals) + " \\\\")
    if m in ("Gaussian GPBoost", "Censored GP"):
        lines.append("\\addlinespace")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_zero.tex", "\n".join(lines) + "\n")

# Paired zero-rain Brier comparisons of Tweedie GPBoost over all gauge settings (95% date-level intervals)
def paired_counts(df, metric, baseline):
    q = df[(df.metric == metric) & (df.baseline == baseline) & df.lower_95.notna()]
    return (q.upper_95 < 0).sum(), (q.lower_95 > 0).sum(), len(q)
lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
         " & & \\multicolumn{2}{c}{No covariates (20)} & \\multicolumn{2}{c}{With radar (8)} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         "Score & Tweedie GPBoost vs & Better & Worse & Better & Worse \\\\", "\\midrule"]
names = {"brier": "Brier, $P(Y=0)$", "brier_1mm": "Brier, $P(Y\\ge 1)$", "crps": "CRPS"}
for met in ["brier", "brier_1mm", "crps"]:
    for b in ["Sqrt Gaussian GP", "Tweedie GP", "IDW"]:
        b0, w0, _ = paired_counts(paired, met, b)
        b1, w1, _ = paired_counts(rpaired, met, b)
        lines.append(f"{names[met]} & {b} & {b0} & {w0} & {b1} & {w1} \\\\")
    if met != "crps":
        lines.append("\\addlinespace")
lines += ["\\bottomrule", "\\end{tabular}"]
write("bench_zero_paired.tex", "\n".join(lines) + "\n")

# Who has the best score in each multi-day setting, without and with radar
lab = {"brier": "$P(Y=0)$", "brier_1mm": "$P(Y\\ge 1)$", "brier_5mm": "$P(Y\\ge 5)$",
       "brier_10mm": "$P(Y\\ge 10)$", "brier_20mm": "$P(Y\\ge 20)$", "crps": "CRPS", "zero_ece": "ECE, $P(Y=0)$"}
def winners(df, met):
    w = df.loc[df.groupby(["dataset", "scenario"])[met].idxmin()].model.value_counts()
    return ", ".join(f"{SHORT[k]} ({v})" for k, v in w.items())
lines = []
for met in ["crps", "zero_ece", "brier", "brier_1mm", "brier_5mm", "brier_10mm", "brier_20mm"]:
    lines.append(f"{lab[met]} & {winners(z, met)} & {winners(rsumm, met)} \\\\")
write("bench_winners_rows.tex", "\n".join(lines) + "\n")

# Reliability diagrams pooled over the four holdouts of each panel
rel = pd.concat([read_runs(BASE_RUNS, "zero_reliability.csv"),
                 read_runs([CENSORED + r[len("results/"):] for r in BASE_RUNS], "zero_reliability.csv")
                 .query("model == 'Censored GP'")], ignore_index=True)
rrel = pd.concat([read_runs(RADAR_RUNS, "zero_reliability.csv"),
                  read_runs([CENSORED + r[len("results/"):] for r in RADAR_RUNS], "zero_reliability.csv")
                  .query("model == 'Censored GP'")], ignore_index=True)
fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.4), sharey=True, sharex=True)
panels = [(d, rel, DATASETS[d]) for d in MULTI] + [("dwd_germany", rrel, "S. Germany, with radar")]
for ax, (d, src, title) in zip(axes.flat, panels):
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls=(0, (3, 2)))
    binned = {}
    for m in MODEL_COLOR:
        r = src[(src.dataset == d) & (src.model == m)].copy()
        r["fw"], r["ow"] = r.forecast * r.n, r.observed * r.n
        b = r.groupby("bin")[["fw", "ow", "n"]].sum()
        binned[m] = b[b.n >= 20]
    largest = max(b.n.max() for b in binned.values())
    for m, col in MODEL_COLOR.items():
        b = binned[m]
        ax.plot(b.fw / b.n, b.ow / b.n, color=col, lw=1.2, label=m)
        # Marker area proportional to the number of forecasts in the bin (largest bin of the panel = 40).
        ax.scatter(b.fw / b.n, b.ow / b.n, s=40 * b.n / largest + 2, color=col, edgecolors="white",
                   linewidths=0.4, zorder=3)
    ax.set_title(title)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_aspect("equal")
for ax in axes[1]:
    ax.set_xlabel("forecast P(no rain)")
for ax in axes[:, 0]:
    ax.set_ylabel("observed dry frequency")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
fig.savefig(FIG / "bench_reliability.pdf")
plt.close(fig)

# ---------------------------------------------------------------- radar covariate
rlead = []
for (d, s), gdf in rsumm.groupby(["dataset", "scenario"]):
    gdf = gdf.set_index("model")
    b0 = summ[(summ.dataset == d) & (summ.scenario == s)].set_index("model")
    focal = gdf.loc["Tweedie GPBoost", "crps"]
    sq = gdf.loc["Sqrt Gaussian GP", "crps"]
    pr = rpaired[(rpaired.dataset == d) & (rpaired.scenario == s) & (rpaired.metric == "crps")
                 & (rpaired.baseline == "Sqrt Gaussian GP")].iloc[0]
    rlead.append(dict(dataset=d, scenario=s, leader0=b0.crps.idxmin(), rank0=int((b0.crps < b0.loc["Tweedie GPBoost", "crps"]).sum() + 1),
                      leader=gdf.crps.idxmin(), rank=int((gdf.crps < focal).sum() + 1),
                      twgpb=focal, sq=sq, twgp=gdf.loc["Tweedie GP", "crps"], twt=gdf.loc["Tweedie trees", "crps"],
                      rel=100 * (focal / sq - 1), lo=100 * pr.lower_95 / sq, hi=100 * pr.upper_95 / sq))
rlead = order_settings(pd.DataFrame(rlead))
lines = ["\\begin{tabular}{lllrrrrrl}", "\\toprule",
         " & \\multicolumn{2}{c}{Leader (TwGPB rank)} & \\multicolumn{4}{c}{CRPS with radar (mm)} & \\multicolumn{2}{c}{TwGPB vs $\\sqrt{}$GGP} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-9}",
         "Setting & no covariates & with radar & $\\sqrt{}$GGP & TwGP & TwT & TwGPB & \\% & 95\\,\\% interval \\\\", "\\midrule"]
prev = None
for _, r in rlead.iterrows():
    if prev is not None and r.dataset != prev:
        lines.append("\\addlinespace")
    prev = r.dataset
    lines.append(f"{setting_label(r.dataset, r.scenario)} & {SHORT[r.leader0]} ({r.rank0}) & {SHORT[r.leader]} ({r['rank']}) & "
                 f"{r.sq:.3f} & {r.twgp:.3f} & {r.twt:.3f} & {r.twgpb:.3f} & {r.rel:+.1f} & [{r.lo:+.1f}, {r.hi:+.1f}] \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("radar_settings.tex", "\n".join(lines) + "\n")

# ---------------------------------------------------------------- sensitivity analyses (appendix)
# Power: fixed p (p = 1.5 read from commit d5b9b78) vs GPBoost's estimate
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
for k, lab_, n in order:
    r = leads.loc[k]
    lines.append(f"{lab_} & {r.leader_fixed_p} of {n} & {r.leader_estimated_p} of {n} \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("power_leads.tex", "\n".join(lines) + "\n")

# Covariates: best-set comparison (ERA5 and terrain, first three panels)
cb = order_settings(pd.read_csv(REPO / "results/covariates/comparison_best_set.csv"))
lines = ["\\begin{tabular}{lllrl}", "\\toprule",
         "Setting & Leader (covariates) & TwGPB covariates & Rank & Gap to best alternative \\\\", "\\midrule"]
for _, r in cb.iterrows():
    lines.append(f"{setting_label(r.dataset, r.scenario)} & {SHORT[r.leader]} ({r.leader_covariates.replace('coordinates + elevation', 'base')}) & "
                 f"{r.focal_covariates.replace('coordinates + elevation', 'base')} & {int(r.focal_rank)} & {100*r.relative_difference:+.1f}\\,\\% \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("cov_best.tex", "\n".join(lines) + "\n")

# Fit status: original panels per day and pooled, each radar panel without and with radar, and the simulation
fs = pd.read_csv(REPO / "results/pooled/comparison_fit_status.csv")
sf = pd.read_csv(REPO / "results/simulation/fit_status.csv")
radar_fs = {(d, cov): pd.read_csv(REPO / run / "fit_status.csv")
            for d, cov, run in [("noaa_arizona", False, "results/radar_panels/base"),
                                ("noaa_arizona", True, "results/radar_panels/radar"),
                                ("dwd_germany", False, "results/radar_panels/germany/base"),
                                ("dwd_germany", True, "results/radar_panels/germany/radar")]}
rfs = pd.concat(radar_fs.values(), ignore_index=True)
nr = rfs[rfs.model == "IDW"].fits.sum()
lines = ["\\begin{tabular}{lccccccc}", "\\toprule",
         " & \\multicolumn{2}{c}{Original panels} & \\multicolumn{2}{c}{Arizona} & \\multicolumn{2}{c}{S. Germany} & Simulation \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-8}",
         "Model & per-day & pooled & no radar & radar & no radar & radar & pooled \\\\", "\\midrule"]
for m in ["Tweedie GP", "Tweedie GPBoost", "Hurdle spatial GP", "Gaussian GPBoost"]:
    def get(col, st):
        q = fs[(fs.model == m) & (fs.status == st)][col]
        return int(q.sum()) if len(q) else 0
    def gs(df, st, col="fits"):
        q = df[(df.model == m) & (df.status == st)][col]
        return int(q.sum()) if len(q) else 0
    cells = [f"{get('per_day', 'fixed_kernel')} / {get('per_day', 'IDW_fallback')}",
             f"{get('pooled', 'fixed_kernel')} / {get('pooled', 'IDW_fallback')}"]
    cells += [f"{gs(radar_fs[k], 'fixed_kernel')} / {gs(radar_fs[k], 'IDW_fallback')}"
              for k in [("noaa_arizona", False), ("noaa_arizona", True), ("dwd_germany", False), ("dwd_germany", True)]]
    cells.append(f"{gs(sf, 'fixed_kernel')} / {gs(sf, 'IDW_fallback')}")
    lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("fit_status.tex", "\n".join(lines) + "\n")
fits = {k: int(v[v.model == "IDW"].fits.sum()) for k, v in radar_fs.items()}
print("fits per model and radar run:", fits)
print("radar-panel fits per model:", nr)

# Calibration intervals (checks/calibration_intervals.py): first repeat, date-level bootstrap of the
# calibration-error difference, square-root Gaussian GP minus each Tweedie model, ranges over the holdouts.
ci = pd.read_csv(REPO / "results/checks/calibration_intervals.csv")
ccols = [(d, "none") for d in MULTI] + [(d, "radar") for d in ["noaa_arizona", "dwd_germany"]]
def cpart(d, cov, m=None):
    q = ci[(ci.panel == d) & (ci.covariates == cov)]
    return q if m is None else q[q.model == m]
lines = ["\\begin{tabular}{l" + "c" * len(ccols) + "}", "\\toprule",
         " & \\multicolumn{5}{c}{Coordinates and elevation} & \\multicolumn{2}{c}{With radar} \\\\",
         "\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}",
         " & " + " & ".join([DATASETS[d] for d in MULTI] + ["Arizona", "S. Germany"]) + " \\\\", "\\midrule"]
vals = []
for d, cov in ccols:
    q = cpart(d, cov, "Tweedie GP").ece_sqrt_gaussian_gp
    vals.append(f"{q.min():.2f}--{q.max():.2f}")
lines.append("ECE, Sqrt Gaussian GP & " + " & ".join(vals) + " \\\\")
lines += ["\\addlinespace", f"\\multicolumn{{{len(ccols) + 1}}}{{l}}{{Difference in ECE, Sqrt Gaussian GP minus}} \\\\"]
for m in ["Tweedie GP", "Tweedie GPBoost"]:
    diff = [cpart(d, cov, m).difference for d, cov in ccols]
    low = [cpart(d, cov, m).lower_95.min() for d, cov in ccols]
    lines.append(f"\\quad {m} & " + " & ".join(f"{q.min():.2f}--{q.max():.2f}" for q in diff) + " \\\\")
    lines.append("\\qquad lowest 95\\,\\% limit & " + " & ".join(f"{v:.2f}" for v in low) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("calibration_intervals.tex", "\n".join(lines) + "\n")
print("calibration intervals: settings", ci.groupby(["panel", "covariates", "scenario"]).ngroups,
      "| all exclude zero:", bool((ci.lower_95 > 0).all()),
      "| difference", round(ci.difference.min(), 3), "to", round(ci.difference.max(), 3),
      "| lowest limit", round(ci.lower_95.min(), 3))

# More boosting rounds with radar (checks/radar_rounds.py): mean CRPS over the dates of the first repeat
rr = pd.read_csv(REPO / "results/checks/radar_rounds.csv")
rm = rr.groupby(["panel", "scenario", "model", "rounds"]).crps.mean()
lines = ["\\begin{tabular}{lrrrrr}", "\\toprule",
         " & \\multicolumn{2}{c}{Tweedie trees} & \\multicolumn{2}{c}{Tweedie GPBoost} & \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
         "Setting & 40 rounds & 200 rounds & 40 rounds & 200 rounds & $\\sqrt{}$GGP \\\\", "\\midrule"]
for d in ["noaa_arizona", "dwd_germany"]:
    for s in [s for s in SCEN_ORDER if (d, s) in rm.index.droplevel([2, 3])]:
        v = [rm[(d, s, m, r)] for m, r in [("Tweedie trees", 40), ("Tweedie trees", 200),
                                           ("Tweedie GPBoost", 40), ("Tweedie GPBoost", 200),
                                           ("Sqrt Gaussian GP", 0)]]
        lines.append(f"{setting_label(d, s)} & " + " & ".join(f"{x:.3f}" for x in v) + " \\\\")
    if d == "noaa_arizona":
        lines.append("\\addlinespace")
lines += ["\\bottomrule", "\\end{tabular}"]
write("radar_rounds.tex", "\n".join(lines) + "\n")
wide = rm.unstack(["model", "rounds"])
change = {m: 100 * (wide[(m, 200)] / wide[(m, 40)] - 1) for m in ["Tweedie trees", "Tweedie GPBoost"]}
print("radar rounds, CRPS change 40 -> 200 (%):",
      {m: (round(float(c.min()), 1), round(float(c.max()), 1)) for m, c in change.items()},
      "| TwGPB-200 behind TwT-200:", int((wide[("Tweedie GPBoost", 200)] > wide[("Tweedie trees", 200)]).sum()),
      "| TwGPB-200 behind sqrt GGP:", int((wide[("Tweedie GPBoost", 200)] > wide[("Sqrt Gaussian GP", 0)]).sum()),
      "of", len(wide))

# ---------------------------------------------------------------- censored GP (compare_censored.py)
cset = pd.read_csv(REPO / CENSORED / "comparison_settings.csv")
cpair = pd.read_csv(REPO / CENSORED / "comparison_paired.csv").query("dataset != 'swiss_sic97'")
csim = pd.read_csv(REPO / CENSORED / "comparison_simulation.csv")
csim_paired = pd.read_csv(REPO / CENSORED / "simulation/paired.csv").merge(csim[["cell", "family"]], on="cell")
pairs = [("Tweedie GPBoost", "Censored GP"), ("Tweedie GP", "Censored GP"), ("Censored GP", "Sqrt Gaussian GP")]
names = {"crps": "CRPS", "brier": "Brier, $P(Y=0)$", "brier_1mm": "Brier, $P(Y\\ge 1)$"}
lines = ["\\begin{tabular}{llrrrr}", "\\toprule",
         " & & \\multicolumn{2}{c}{No covariates (20)} & \\multicolumn{2}{c}{With radar (8)} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
         "Score & Comparison & Better & Worse & Better & Worse \\\\", "\\midrule"]
for met in ["crps", "brier", "brier_1mm"]:
    for focal, base in pairs:
        vals = []
        for cov in ["none", "radar"]:
            q = cpair[(cpair.covariates == cov) & (cpair.metric == met) & (cpair.model == focal) & (cpair.baseline == base)]
            vals += [(q.upper_95 < 0).sum(), (q.lower_95 > 0).sum()]
        lines.append(f"{names[met]} & {SHORT[focal]} vs {SHORT[base]} & " + " & ".join(str(v) for v in vals) + " \\\\")
    if met != "brier_1mm":
        lines.append("\\addlinespace")
lines += ["\\bottomrule", "\\end{tabular}"]
write("censored_paired.tex", "\n".join(lines) + "\n")

cmods = ["Sqrt Gaussian GP", "Censored GP", "Tweedie GP", "Tweedie GPBoost"]
lines = ["\\begin{tabular}{lrrrrrrrrl}", "\\toprule",
         " & \\multicolumn{4}{c}{CRPS (mm)} & \\multicolumn{4}{c}{ECE, $P(Y=0)$} & \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "Setting & " + " & ".join(SHORT[m] for m in cmods) + " & " + " & ".join(SHORT[m] for m in cmods)
         + " & Leader \\\\", "\\midrule"]
for cov, title in [("none", "Coordinates and elevation"), ("radar", "With radar")]:
    lines.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{title}}}}} \\\\")
    prev = None
    for _, r in order_settings(cset[cset.covariates == cov]).iterrows():
        if prev is not None and r.dataset != prev:
            lines.append("\\addlinespace")
        prev = r.dataset
        crps_vals = [r[f"crps|{m}"] for m in cmods]
        best = min(crps_vals)
        cells_crps = [("\\textbf{%.3f}" if np.isclose(v, best) else "%.3f") % v for v in crps_vals]
        lines.append(f"{setting_label(r.dataset, r.scenario)} & " + " & ".join(cells_crps) + " & "
                     + " & ".join(f"{r[f'zero_ece|{m}']:.2f}" for m in cmods) + f" & {SHORT[r.leader_crps]} \\\\")
    if cov == "none":
        lines.append("\\midrule")
lines += ["\\bottomrule", "\\end{tabular}"]
write("censored_settings.tex", "\n".join(lines) + "\n")

lines = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{Median ECE, $P(Y=0)$} & \\multicolumn{2}{c}{TwGPB vs CenGP, CRPS} & "
         "\\multicolumn{2}{c}{TwGPB vs CenGP, Brier} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
         "Data & " + " & ".join(SHORT[m] for m in cmods) + " & Better & Worse & Better & Worse \\\\", "\\midrule"]
for fam_key, title in [("tweedie", "Tweedie (54 cells)"), ("censored", "Censored (54 cells)"), (None, "All 108 cells")]:
    sub = csim if fam_key is None else csim[csim.family == fam_key]
    pq = csim_paired if fam_key is None else csim_paired[csim_paired.family == fam_key]
    pq = pq[pq.baseline == "Censored GP"]
    vals = [f"{sub[f'zero_ece|{m}'].median():.2f}" for m in cmods]
    for met in ["crps", "brier"]:
        q = pq[pq.metric == met]
        vals += [str((q.upper_95 < 0).sum()), str((q.lower_95 > 0).sum())]
    if fam_key is None:
        lines.append("\\midrule")
    lines.append(f"{title} & " + " & ".join(vals) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("censored_sim.tex", "\n".join(lines) + "\n")
print("censored GP: ECE range", round(cset[cset.dataset != "swiss_sic97"]["zero_ece|Censored GP"].min(), 3),
      round(cset[cset.dataset != "swiss_sic97"]["zero_ece|Censored GP"].max(), 3),
      "| leads CRPS:", cset.groupby("covariates").leader_crps.apply(lambda s: int((s == "Censored GP").sum())).to_dict(),
      "| simulation verdicts with it:", csim.outcome_with_censored.value_counts().to_dict(),
      "| best alternative in", int((csim.best_alternative_with_censored == "Censored GP").sum()), "cells")

# ---------------------------------------------------------------- boosting hyperparameters (checks/boosting_sensitivity.py)
bs = pd.read_csv(REPO / "results/checks/boosting_sensitivity.csv")
BINS = 10
def sens_scores(frame):
    """Mean CRPS over dates and calibration error from the pooled bins, per setting."""
    g = frame.groupby(["panel", "covariates", "scenario", "model", "config"])
    out = g[["crps", "brier"]].mean()
    n = g[[f"n_{b}" for b in range(BINS)]].sum().to_numpy()
    f = g[[f"forecast_{b}" for b in range(BINS)]].sum().to_numpy()
    o = g[[f"observed_{b}" for b in range(BINS)]].sum().to_numpy()
    out["zero_ece"] = np.abs(f - o).sum(axis=1) / n.sum(axis=1)
    return out.reset_index()
bss = sens_scores(bs)
ref = bss[bss.config == "reference"].pivot_table(index=["panel", "covariates", "scenario"], columns="model", values="crps")
boost = bss[bss.config != "reference"].pivot_table(index=["panel", "covariates", "scenario", "config"],
                                                   columns="model", values=["crps", "zero_ece"])
main_cfg = boost.xs("main", level="config")
CONFIG_ORDER = ["main", "rounds 20", "rounds 100", "learning rate 0.03", "learning rate 0.15",
                "learning rate 0.035, rounds 80", "stumps", "depth 5, 31 leaves", "min. 3 per leaf", "min. 20 per leaf"]
CONFIG_LABEL = {"main": "Main (0.07, 40 rounds, depth 3, 7 leaves, 8 per leaf)", "rounds 20": "20 rounds",
                "rounds 100": "100 rounds", "learning rate 0.03": "Learning rate 0.03",
                "learning rate 0.15": "Learning rate 0.15", "learning rate 0.035, rounds 80": "Learning rate 0.035, 80 rounds",
                "stumps": "Stumps (depth 1)", "depth 5, 31 leaves": "Depth 5, 31 leaves",
                "min. 3 per leaf": "At least 3 per leaf", "min. 20 per leaf": "At least 20 per leaf"}
lines = ["\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & \\multicolumn{4}{c}{No covariates (12 settings)} & \\multicolumn{4}{c}{With radar (8 settings)} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         " & \\multicolumn{2}{c}{CRPS change (\\%)} & \\multicolumn{2}{c}{TwGPB ahead of} & "
         "\\multicolumn{2}{c}{CRPS change (\\%)} & \\multicolumn{2}{c}{TwGPB ahead of} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}",
         "Boosting setting & TwGPB & TwT & $\\sqrt{}$GGP & TwT & TwGPB & TwT & $\\sqrt{}$GGP & TwT \\\\", "\\midrule"]
sens_rows = []
for cfg in CONFIG_ORDER:
    cur = boost.xs(cfg, level="config")
    vals = []
    for cov in ["none", "radar"]:
        c = cur.xs(cov, level="covariates")
        m = main_cfg.xs(cov, level="covariates")
        r = ref.xs(cov, level="covariates")
        change = {mod: 100 * (c[("crps", mod)] / m[("crps", mod)] - 1) for mod in ["Tweedie GPBoost", "Tweedie trees"]}
        ahead_sq = int((c[("crps", "Tweedie GPBoost")] < r["Sqrt Gaussian GP"]).sum())
        ahead_tt = int((c[("crps", "Tweedie GPBoost")] < c[("crps", "Tweedie trees")]).sum())
        for mod in ["Tweedie GPBoost", "Tweedie trees"]:
            vals.append("--" if cfg == "main" else f"{change[mod].median():+.1f}")
        vals += [str(ahead_sq), str(ahead_tt)]
        sens_rows.append(dict(config=cfg, covariates=cov, settings=len(c),
                              twgpb_median=change["Tweedie GPBoost"].median(), twgpb_min=change["Tweedie GPBoost"].min(),
                              twgpb_max=change["Tweedie GPBoost"].max(), twt_median=change["Tweedie trees"].median(),
                              twt_min=change["Tweedie trees"].min(), twt_max=change["Tweedie trees"].max(),
                              ahead_sqrt=ahead_sq, ahead_twt=ahead_tt,
                              ece_min=c[("zero_ece", "Tweedie GPBoost")].min(), ece_max=c[("zero_ece", "Tweedie GPBoost")].max()))
    lines.append(f"{CONFIG_LABEL[cfg]} & " + " & ".join(vals) + " \\\\")
    if cfg == "main":
        lines.append("\\addlinespace")
lines += ["\\bottomrule", "\\end{tabular}"]
write("boosting_sensitivity.tex", "\n".join(lines) + "\n")
sens_rows = pd.DataFrame(sens_rows)
print("boosting sensitivity:\n", sens_rows.round(3).to_string())
print("IDW reference ahead of TwGPB (main):",
      {cov: int((ref.xs(cov, level="covariates")["IDW"] < main_cfg.xs(cov, level="covariates")[("crps", "Tweedie GPBoost")]).sum())
       for cov in ["none", "radar"]})
print("done")

# ---------------------------------------------------------------- Tweedie density evaluation near the edges of p
dens = pd.read_csv(REPO / "results/density/density_accuracy.csv")
METHOD_STYLE = {"series": ("Series (GPBoost)", BLUE, "o"), "fourier": ("Fourier inversion", AQUA, "s"),
                "saddle": ("Saddlepoint", ORANGE, "^")}
fig, axes = plt.subplots(3, 2, figsize=(6.2, 5.6), sharex=True, sharey="row",
                         gridspec_kw=dict(height_ratios=[1, 0.55, 1]))
PTICKS = [1.001, 1.01, 1.1, 1.5, 1.9, 1.99, 1.999]
for j, phi in enumerate([0.1, 1.0]):
    for m, (lab_, col, mk) in METHOD_STYLE.items():
        d = dens[(dens.phi == phi) & (dens.method == m)].sort_values("p")
        x = d.p - 1  # logit scale in p - 1 spreads out both edges of the range
        axes[0, j].plot(x, d.max_abs_error.clip(lower=1e-16), color=col, marker=mk, ms=4, lw=1.5, label=lab_)
        axes[1, j].plot(x, 100 * d.failures / d.points, color=col, marker=mk, ms=4, lw=1.5, label=lab_)
        axes[2, j].plot(x, d.microseconds, color=col, marker=mk, ms=4, lw=1.5, label=lab_)
    axes[0, j].set_title(f"$\\mu=1$, $\\varphi={phi:g}$")
    axes[2, j].set_xlabel("Tweedie power $p$")
    for i, ax in enumerate(axes[:, j]):
        if i != 1:
            ax.set_yscale("log")
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_xscale("logit")
        ax.set_xticks([t - 1 for t in PTICKS], [f"{t:g}" for t in PTICKS])
        ax.minorticks_off()
axes[0, 0].set_ylabel("max. abs. error\nof log density")
axes[1, 0].set_ylabel("failed\nevaluations (%)")
axes[2, 0].set_ylabel("time per\nevaluation ($\\mu$s)")
axes[0, 0].legend(frameon=False, loc="center", bbox_to_anchor=(0.5, 0.55))
for ax in axes[-1]:
    ax.tick_params(axis="x", labelrotation=45)
fig.tight_layout()
fig.savefig(FIG / "density_methods.pdf")
plt.close(fig)

est = pd.read_csv(REPO / "results/density/power_summary.csv")
cols = ["series", "fourier", "saddle", "gpboost"]
lines = ["\\begin{tabular}{l" + "r" * 8 + "}", "\\toprule",
         " & \\multicolumn{4}{c}{Bias of $\\hat p$ (RMSE)} & \\multicolumn{4}{c}{Median time per fit (s)} \\\\",
         "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}",
         "$p$ & Series & Fourier & Saddle & GPBoost & Series & Fourier & Saddle & GPBoost \\\\", "\\midrule"]
for p, g in est.groupby("p"):
    g = g.set_index("method")
    b = [f"{g.bias[c]:+.4f} ({g.rmse[c]:.4f})".replace("-0.0000 ", "+0.0000 ") for c in cols]
    t = [f"{g.seconds[c]:.2f}" if g.seconds[c] < 10 else f"{g.seconds[c]:.0f}" for c in cols]
    lines.append(f"{p:g} & " + " & ".join(b + t) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}"]
write("density_power.tex", "\n".join(lines) + "\n")
print("density done")
