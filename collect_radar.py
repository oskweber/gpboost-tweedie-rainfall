"""Build gauge panels that come with a radar rainfall covariate.

Arizona (noaa_arizona): NOAA GHCN-Daily gauges, mostly CoCoRaHS volunteers, in south-central
Arizona during the North American monsoon, with NOAA MRMS radar-only 24-hour rainfall as the
covariate. The radar-only product uses no gauge readings, so it cannot leak test values.

Both sources are read from the NOAA Open Data Dissemination buckets on AWS (no account needed).
Outputs data/radar_panels/<panel>.csv in the benchmark's column layout, plus obs_hour_local, and
data/radar_panels/covariates/radar.csv (one row per gauge and date). Run once; the benchmark reads
the committed CSVs with `--data data/radar_panels --covariates radar`.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import gzip
import hashlib
import time

import eccodes
import numpy as np
import pandas as pd

from collect import select_spread

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "radar_panels"
RAW = ROOT / "data" / "raw" / "radar_panels"
GHCN = "https://noaa-ghcn-pds.s3.amazonaws.com"
MRMS = "https://noaa-mrms-pds.s3.amazonaws.com/CONUS"
COLUMNS = ["station", "date", "x_km", "y_km", "elevation_m", "rain_mm", "obs_hour_local"]

ARIZONA = (31.3, 35.0, -114.8, -109.0)
ARIZONA_UTC_OFFSET = -7  # Arizona keeps MST all year.
ARIZONA_GAUGES = 85
# Monsoon season, every 5 days from 1 July to 30 September in 2022-2024. Chosen by calendar alone.
# MRMS is on AWS from October 2020. Outside the monsoon almost every gauge is dry on most days.
ARIZONA_DATES = pd.DatetimeIndex([
    date for year in (2022, 2023, 2024) for date in pd.date_range(f"{year}-07-01", f"{year}-09-30", freq="5D")
])


def fetch(url, retries=4):
    for attempt in range(retries):
        try:
            with urlopen(url, timeout=120) as response:
                return response.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def cached(url, name):
    path = RAW / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(url))
    return path


def ghcn_station(station):
    raw = pd.read_csv(cached(f"{GHCN}/csv/by_station/{station}.csv", f"ghcn_{station}.csv"),
                      dtype={"DATE": str, "OBS_TIME": str, "M_FLAG": str, "Q_FLAG": str}, low_memory=False)
    raw = raw.loc[raw.ELEMENT.eq("PRCP") & raw.DATE.isin(ARIZONA_DATES.strftime("%Y%m%d"))
                  & raw.Q_FLAG.isna() & ~raw.M_FLAG.isin(["B", "D", "P"]) & raw.DATA_VALUE.ge(0)].copy()
    raw["date"] = pd.to_datetime(raw.DATE, format="%Y%m%d")
    raw["rain_mm"] = raw.DATA_VALUE / 10
    # Reading time in local standard time; most volunteers read at 07:00. Missing times are taken as 07:00.
    hhmm = pd.to_numeric(raw.OBS_TIME, errors="coerce")
    # 2400 means the end of the date, so hours run from 0 to 24.
    raw["obs_hour_local"] = np.round(hhmm // 100 + hhmm % 100 / 60).fillna(7).astype(int)
    return raw.rename(columns={"ID": "station"})[["station", "date", "rain_mm", "obs_hour_local"]]


def arizona_gauges():
    """Same station rules as collect.py's NOAA panels: US cooperative, ASOS or CoCoRaHS gauges with
    PRCP inventory spanning 2022-2024, one per coordinate, up to 85 by farthest-point sampling."""
    inventory = cached(f"{GHCN}/ghcnd-inventory.txt", "ghcnd-inventory.txt")
    station_file = cached(f"{GHCN}/ghcnd-stations.txt", "ghcnd-stations.txt")
    eligible = set()
    with inventory.open(encoding="utf-8") as stream:
        for line in stream:
            if line[31:35] == "PRCP" and int(line[36:40]) <= 2022 and int(line[41:45]) >= 2024:
                eligible.add(line[:11])
    rows = []
    with station_file.open(encoding="utf-8") as stream:
        for line in stream:
            if line[:11] in eligible and line.startswith(("USC", "USW", "US1")):
                rows.append((line[:11], float(line[12:20]), float(line[21:30]), float(line[31:37])))
    meta = pd.DataFrame(rows, columns=["station", "lat", "lon", "elevation_m"])
    south, north, west, east = ARIZONA
    stations = meta.loc[meta.lat.between(south, north) & meta.lon.between(west, east)
                        & meta.elevation_m.ne(-999.9)].copy()
    stations["x_km"] = (stations.lon - west) * 111.32 * np.cos(np.deg2rad((south + north) / 2))
    stations["y_km"] = (stations.lat - south) * 111.32
    stations = stations.drop_duplicates(["x_km", "y_km"]).sort_values("station")
    stations = select_spread(stations, ARIZONA_GAUGES)
    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(ghcn_station, stations.station))
    table = pd.concat(records, ignore_index=True).merge(stations, on="station", validate="many_to_one")
    return table.sort_values(["date", "station"]).reset_index(drop=True)


def mrms_values(product, end_utc, lat, lon):
    """Mean of the 3 x 3 MRMS pixels (about 3 km) around each gauge, for the 24-hour field ending at end_utc.

    MRMS marks pixels without radar coverage with negative values; those become NaN.
    """
    stamp = end_utc.strftime("%Y%m%d-%H%M%S")
    name = f"MRMS_{product}_00.00_{stamp}.grib2.gz"
    store = RAW / "mrms" / f"{product}_{stamp}.npy"
    if not store.exists():
        url = f"{MRMS}/{product}_00.00/{end_utc:%Y%m%d}/{name}"
        message = eccodes.codes_new_from_message(gzip.decompress(fetch(url)))
        try:
            ni, nj = eccodes.codes_get(message, "Ni"), eccodes.codes_get(message, "Nj")
            lat0 = eccodes.codes_get(message, "latitudeOfFirstGridPointInDegrees")
            lon0 = eccodes.codes_get(message, "longitudeOfFirstGridPointInDegrees")
            dlat = eccodes.codes_get(message, "jDirectionIncrementInDegrees")
            dlon = eccodes.codes_get(message, "iDirectionIncrementInDegrees")
            field = eccodes.codes_get_values(message).reshape(nj, ni)
        finally:
            eccodes.codes_release(message)
        # Keep only the panel box (rows run north to south from lat0).
        south, north, west, east = ARIZONA
        r0, r1 = int((lat0 - north) / dlat) - 2, int((lat0 - south) / dlat) + 3
        c0, c1 = int(((west % 360) - lon0) / dlon) - 2, int(((east % 360) - lon0) / dlon) + 3
        crop = field[r0:r1, c0:c1].astype(np.float32)
        store.parent.mkdir(parents=True, exist_ok=True)
        np.save(store, np.array([lat0 - r0 * dlat, lon0 + c0 * dlon, dlat, dlon], dtype=np.float64))
        np.save(store.with_suffix(".crop.npy"), crop)
    top, left, dlat, dlon = np.load(store)
    crop = np.load(store.with_suffix(".crop.npy")).astype(float)
    crop[crop < 0] = np.nan
    rows = np.rint((top - lat) / dlat).astype(int)
    cols = np.rint(((lon % 360) - left) / dlon).astype(int)
    stack = np.stack([crop[rows + dr, cols + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
    with np.errstate(all="ignore"):
        return np.nanmean(stack, axis=0)


def arizona_radar(table):
    south, north, west, east = ARIZONA
    gauges = table.drop_duplicates("station")[["station", "x_km", "y_km"]]
    lat = south + gauges.y_km.to_numpy() / 111.32
    lon = west + gauges.x_km.to_numpy() / (111.32 * np.cos(np.deg2rad((south + north) / 2)))
    where = {station: i for i, station in enumerate(gauges.station)}
    # GHCN-Daily stamps a gauge total with the date on which the 24 hours end at the reading time.
    # "prev" is that matching window; "next" is the following 24 hours, as for ERA5 in covariates.py.
    table = table.assign(end_utc=table.date + pd.to_timedelta(table.obs_hour_local - ARIZONA_UTC_OFFSET, unit="h"))
    jobs = sorted({(product, end + pd.Timedelta(days=shift))
                   for end in table.end_utc.unique() for shift in (0, 1)
                   for product in ("RadarOnly_QPE_24H", "RadarAccumulationQualityIndex_24H")})
    with ThreadPoolExecutor(8) as pool:
        fields = dict(zip(jobs, pool.map(lambda job: mrms_values(job[0], job[1], lat, lon), jobs)))
    index = np.array([where[s] for s in table.station])
    out = table[["station", "date"]].copy()
    for label, shift in (("prev", 0), ("next", 1)):
        ends = table.end_utc + pd.Timedelta(days=shift)
        qpe = np.array([fields["RadarOnly_QPE_24H", e][i] for e, i in zip(ends, index)])
        rqi = np.array([fields["RadarAccumulationQualityIndex_24H", e][i] for e, i in zip(ends, index)])
        out[f"radar_mm_{label}"] = qpe
        out[f"radar_quality_{label}"] = rqi
    out["dataset"] = "noaa_arizona"
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "covariates").mkdir(exist_ok=True)
    table = arizona_gauges()
    radar = arizona_radar(table)
    covered = radar[["radar_mm_prev", "radar_mm_next"]].notna().all(axis=1).to_numpy()
    print(f"noaa_arizona: dropped {np.sum(~covered)} gauge-days without radar coverage", flush=True)
    table, radar = table[covered], radar[covered]
    table[COLUMNS].to_csv(OUT / "noaa_arizona.csv", index=False, float_format="%.8f")
    radar["radar_log_prev"] = np.log1p(radar.radar_mm_prev)
    radar["radar_log_next"] = np.log1p(radar.radar_mm_next)
    radar["date"] = radar.date.dt.strftime("%Y-%m-%d")
    radar[["dataset", "station", "date", "radar_mm_prev", "radar_mm_next", "radar_log_prev", "radar_log_next",
           "radar_quality_prev", "radar_quality_next"]].to_csv(
        OUT / "covariates" / "radar.csv", index=False, float_format="%.5g")
    print("noaa_arizona", len(table), table.station.nunique(), table.date.nunique(), flush=True)
    with (OUT / "SHA256SUMS").open("w") as stream:
        for path in sorted(OUT.rglob("*.csv")):
            stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(OUT)}\n")


if __name__ == "__main__":
    main()
