"""Render the static project page from the benchmark tables."""
from html import escape
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
REPO = "https://github.com/oskweber/gpboost-tweedie-rainfall"
FOCAL = "Tweedie GPBoost"
NAMES = {
    "meteoswiss_daily": "MeteoSwiss daily",
    "noaa_florida": "NOAA Florida",
    "noaa_pacific_nw": "NOAA Pacific Northwest",
    "swiss_sic97": "Swiss SIC97",
}
SCENARIOS = {
    "scattered_standard": "Scattered · standard",
    "scattered_sparse": "Scattered · sparse",
    "spatial_gap_standard": "Spatial gap · standard",
    "spatial_gap_sparse": "Spatial gap · sparse",
    "original": "Original 100 / 367 split",
}
SOURCES = {
    "meteoswiss_daily": ("MeteoSwiss", "https://opendatadocs.meteoswiss.ch/a-data-groundbased/a2-automatic-precipitation-stations"),
    "noaa_florida": ("NOAA NCEI", "https://doi.org/10.7289/V5D21VHZ"),
    "noaa_pacific_nw": ("NOAA NCEI", "https://doi.org/10.7289/V5D21VHZ"),
    "swiss_sic97": ("SIC97 via gstat and geoR", "https://r-spatial.github.io/gstat/reference/sic97.html"),
}



STUDY_MODELS = {
    "idw": "Inverse-distance weighting",
    "gam": "Tweedie GAM",
    "trees": "Tweedie trees",
    "spatial_gam": "Spatial Tweedie GAM",
    "gpboost": "Tweedie GPBoost",
    "radar": "Radar alone",
    "ked": "Published external-drift kriging",
    "multiplicative": "Published multiplicative kriging",
}


def earlier_results():
    swiss, goth = (ROOT / "studies" / name for name in ("swiss_manual", "gothenburg"))
    sw = pd.read_csv(swiss / "scores.csv").query("subset == 'all'").set_index("model")
    sw_sens = pd.read_csv(swiss / "sensitivity.csv").query("subset == 'all' and floor_mm == 0")
    sw_sens = sw_sens.set_index("model").deviance
    g = pd.read_csv(goth / "scores.csv")
    gh = g.query("subset == 'all'").set_index("model")
    heavy = g.query("subset == 'heavy_5mm'").set_index("model").mae
    swiss_rows, goth_rows = [], []
    for model, row in sw.sort_values("deviance_floor_001").iterrows():
        issued = f"{sw_sens[model]:.3f}" if pd.notna(sw_sens[model]) and sw_sens[model] < float("inf") else "∞"
        swiss_rows.append(f"<tr><th scope='row'>{STUDY_MODELS[model]}</th>"
                          f"<td>{row.deviance_floor_001:.3f}</td><td>{issued}</td><td>{row.mae:.3f}</td></tr>")
    for model, row in gh.sort_values("mae").iterrows():
        goth_rows.append(f"<tr><th scope='row'>{STUDY_MODELS[model]}</th>"
                         f"<td>{row.mae:.4f}</td><td>{row.bias:+.4f}</td><td>{heavy[model]:.3f}</td></tr>")
    sw_gain = 100 * (1 - sw.loc["gpboost", "deviance_floor_001"] / sw.loc["trees", "deviance_floor_001"])
    gh_loss = 100 * (gh.loc["gpboost", "mae"] / gh.loc["trees", "mae"] - 1)
    interval = pd.read_csv(goth / "paired.csv").set_index("comparator").loc["trees"]
    gauge_rain = pd.read_csv(swiss / "rain.csv", usecols=["mm"]).mm
    sensor_panel = pd.read_csv(goth / "panel.csv.gz", usecols=["time", "mm"], parse_dates=["time"])
    return {
        "SWISS_ZERO": f"{gauge_rain.eq(0).mean():.1%}", "GOTH_ZERO": f"{sensor_panel.mm.eq(0).mean():.1%}",
        "GOTH_DATES": str((sensor_panel.time - pd.Timedelta(seconds=1)).dt.date.nunique()),
        "SWISS_ROWS": "".join(swiss_rows), "GOTH_ROWS": "".join(goth_rows),
        "SWISS_GAIN": f"{sw_gain:.1f}%",
        "SWISS_GAIN_ISSUED": f"{100 * (1 - sw_sens.gpboost / sw_sens.trees):.1f}%",
        "GOTH_LOSS": f"{gh_loss:.1f}%",
        "GOTH_INTERVAL": f"[{-interval.upper_95:.4f}, {-interval.lower_95:.4f}]",
    }

def main():
    scores = pd.read_csv(ROOT / "results/summary.csv")
    pairs = pd.read_csv(ROOT / "results/paired_differences.csv")
    fits = pd.read_csv(ROOT / "results/fit_status.csv")
    rows, data_rows, sensitivities = [], [], []
    wins = 0
    for key, label in NAMES.items():
        table = pd.read_csv(ROOT / "data" / f"{key}.csv")
        source, url = SOURCES[key]
        data_rows.append(f"<tr><th scope='row'>{label}</th><td>{len(table):,}</td>"
                         f"<td>{table.station.nunique()}</td><td>{table.date.nunique()}</td>"
                         f"<td>{table.rain_mm.eq(0).mean():.1%}</td>"
                         f"<td><a href='data/{key}.csv'>CSV</a> · <a href='{url}'>{source}</a></td></tr>")
        for scenario, scenario_label in SCENARIOS.items():
            frame = scores.loc[scores.dataset.eq(key) & scores.scenario.eq(scenario)]
            if frame.empty:
                continue
            focal = frame.loc[frame.model.eq(FOCAL)].iloc[0]
            alternative = frame.loc[~frame.model.eq(FOCAL)].sort_values("crps").iloc[0]
            best = frame.loc[frame.crps.idxmin()]
            wins += int(best.model == FOCAL)
            pair = pairs.loc[pairs.dataset.eq(key) & pairs.scenario.eq(scenario) &
                             pairs.metric.eq("crps") & pairs.baseline.eq(alternative.model)].iloc[0]
            interval = "—" if pd.isna(pair.lower_95) else f"[{pair.lower_95:+.3f}, {pair.upper_95:+.3f}]"
            difference = 100 * (focal.crps / alternative.crps - 1)
            cls = "better" if difference < 0 else "worse"
            rows.append(
                f"<tr><th scope='row'>{label}</th><td>{scenario_label}</td><td>{focal.crps:.3f}</td>"
                f"<td>{alternative.model}<br><small>{alternative.crps:.3f} mm</small></td>"
                f"<td class='{cls}'>{difference:+.2f}%</td><td>{interval}</td></tr>"
            )
        if key != "swiss_sic97":
            cells = []
            for folder in ("power_1_3", "", "power_1_7"):
                variant = pd.read_csv(ROOT / "results" / folder / "summary.csv")
                these = variant.loc[variant.dataset.eq(key) & variant.scenario.eq("scattered_standard")]
                top = these.loc[these.crps.idxmin()]
                focal = these.loc[these.model.eq(FOCAL)].iloc[0]
                cells.append(f"<td>{escape(top.model)}<br><small>Tweedie GPBoost {focal.crps:.3f} mm</small></td>")
            sensitivities.append(f"<tr><th scope='row'>{label}</th>{''.join(cells)}</tr>")
    focal_fits = fits.loc[fits.model.eq(FOCAL)].groupby("status").fits.sum()
    raw = pd.read_csv(ROOT / "results/unguarded/summary.csv")
    raw_max = raw.loc[raw.model.eq(FOCAL), "rmse"].max()
    guarded_max = scores.loc[scores.model.eq(FOCAL), "rmse"].max()
    total_cases = len(scores[["dataset", "scenario"]].drop_duplicates())
    replacements = {
        "WIN_COUNT": str(wins), "SCENARIO_COUNT": str(total_cases), "RESULT_ROWS": "".join(rows),
        "DATA_ROWS": "".join(data_rows), "POWER_ROWS": "".join(sensitivities),
        "REFITS": str(focal_fits.get("fixed_kernel", 0)),
        "FIT_COUNT": f"{focal_fits.sum():,}", "RAW_RMSE": f"{raw_max:.3g}",
        "GUARDED_RMSE": f"{guarded_max:.2f}", "REPO": REPO,
    }
    replacements.update(earlier_results())
    page = (ROOT / "page.html.in").read_text()
    for key, value in replacements.items():
        page = page.replace(f"@@{key}@@", value)
    (ROOT / "index.html").write_text(page)


if __name__ == "__main__":
    main()
