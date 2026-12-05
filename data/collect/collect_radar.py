"""Build gauge panels that come with a radar rainfall covariate.

Arizona (noaa_arizona): NOAA GHCN-Daily gauges, mostly CoCoRaHS volunteers, in south-central
Arizona during the North American monsoon, with NOAA MRMS radar-only 24-hour rainfall as the
covariate. The radar-only product uses no gauge readings, so it cannot leak test values.
Both sources are read from the NOAA Open Data Dissemination buckets on AWS (no account needed).

Germany (dwd_germany): DWD manual daily gauges in southern Germany in the warm season, with DWD
RADOLAN SF 24-hour rainfall as the covariate. The DWD archive on opendata.dwd.de keeps only
gauge-adjusted RADOLAN products; their adjustment uses the hourly gauges. The panel therefore
keeps only gauges that report daily totals alone, with no hourly record and no hourly gauge
within 2 km, so the adjustment never sees the gauges that are scored.

Outputs data/radar_panels/<panel>.csv in the benchmark's column layout, plus obs_hour_local, and
data/radar_panels/covariates/radar.csv (one row per gauge and date). Run once; the benchmark reads
the committed CSVs with `--data data/radar_panels --covariates radar`.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import argparse
import gzip
import hashlib
import io
import re
import tarfile
import time
import zipfile

import eccodes
import numpy as np
import pandas as pd

from collect import select_spread

ROOT = Path(__file__).resolve().parents[2]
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


# ---------------------------------------------------------------------------------------------------
# Germany: DWD daily gauges and RADOLAN SF.
DWD = "https://opendata.dwd.de/climate_environment/CDC"
DWD_DAILY = f"{DWD}/observations_germany/climate/daily/more_precip/historical"
DWD_HOURLY = f"{DWD}/observations_germany/climate/hourly/precipitation/historical"
RADOLAN_SF = f"{DWD}/grids_germany/daily/radolan/historical/bin"
# Southern Germany (Baden-Wuerttemberg, Bavaria, southern Hesse and Thuringia), about 470 x 370 km,
# close to the size of the Arizona box.
GERMANY = (47.3, 50.6, 7.5, 13.8)
GERMANY_GAUGES = 85
# Warm season, every 8 days from 1 May to 30 September in 2022-2024. Chosen by calendar alone.
# The warm season avoids snow, which neither the manual gauges nor the radar measure well.
GERMANY_DATES = pd.DatetimeIndex([
    date for year in (2022, 2023, 2024) for date in pd.date_range(f"{year}-05-01", f"{year}-09-30", freq="8D")
])
# A DWD daily total stamped with date D is the 24 hours from 05:51 UTC on D to 05:50 UTC on D + 1
# ("05:51 - 05:50 FT. UTC" in each station's parameter metadata).
DWD_END_HOUR_UTC = 5
DWD_EXCLUSION_KM = 2.0


def dwd_station_list(url, name):
    """Parse a DWD station description file (fixed-width, Latin-1)."""
    rows = []
    for line in cached(url, name).read_text(encoding="latin-1").splitlines()[2:]:
        parts = line.split()
        if len(parts) >= 6:
            rows.append((parts[0], int(parts[1]), int(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])))
    return pd.DataFrame(rows, columns=["dwd_id", "start", "end", "elevation_m", "lat", "lon"])


def germany_xy(lat, lon):
    south, north, west, east = GERMANY
    return (np.asarray(lon) - west) * 111.32 * np.cos(np.deg2rad((south + north) / 2)), \
        (np.asarray(lat) - south) * 111.32


def dwd_daily_station(dwd_id, archive):
    """Daily totals of one station, with the gauge type in use. Returns rows only on panel dates."""
    with zipfile.ZipFile(io.BytesIO(cached(f"{DWD_DAILY}/{archive}", f"dwd/{archive}").read_bytes())) as zipped:
        names = zipped.namelist()
        product = next(n for n in names if n.startswith("produkt_nieder_tag"))
        values = pd.read_csv(zipped.open(product), sep=";", skipinitialspace=True, dtype={"MESS_DATUM": str})
        devices = next((n for n in names if n.startswith("Metadaten_Geraete_Niederschlagshoehe")
                        and n.endswith(".txt")), None)
        device_text = zipped.read(devices).decode("latin-1") if devices else ""
    # Gauge type over the panel period: manual (konventionell) Hellmann gauges only.
    manual = True
    for line in device_text.splitlines()[1:]:
        fields = line.split(";")
        if len(fields) > 9 and fields[6].isdigit() and fields[7].isdigit():
            if int(fields[6]) <= 20241231 and int(fields[7]) >= 20220101 and "konv" not in fields[9]:
                manual = False
    values["date"] = pd.to_datetime(values.MESS_DATUM, format="%Y%m%d")
    values = values.loc[values.date.isin(GERMANY_DATES) & values.RS.ge(0)]
    return pd.DataFrame({"dwd_id": dwd_id, "date": values.date, "rain_mm": values.RS.astype(float),
                         "manual": manual})


def germany_gauges():
    """DWD gauges that report daily totals only, so that RADOLAN's hourly adjustment does not use them.

    Rules: a daily precipitation record spanning 2022-2024 in the box; no hourly precipitation record
    in 2022-2024 under the same station ID; no such hourly gauge within 2 km; a manual gauge throughout
    2022-2024 by the station's instrument metadata. Up to 85 are chosen by farthest-point sampling on
    coordinates alone, as for the other panels.
    """
    daily = dwd_station_list(f"{DWD_DAILY}/RR_Tageswerte_Beschreibung_Stationen.txt", "dwd/daily_stations.txt")
    hourly = dwd_station_list(f"{DWD_HOURLY}/RR_Stundenwerte_Beschreibung_Stationen.txt", "dwd/hourly_stations.txt")
    hourly = hourly[(hourly.start <= 20241231) & (hourly.end >= 20220101)]
    south, north, west, east = GERMANY
    daily = daily[(daily.start <= 20220101) & (daily.end >= 20241231) & daily.lat.between(south, north)
                  & daily.lon.between(west, east) & ~daily.dwd_id.isin(hourly.dwd_id)].copy()
    daily["x_km"], daily["y_km"] = germany_xy(daily.lat, daily.lon)
    hx, hy = germany_xy(hourly.lat, hourly.lon)
    nearest = np.sqrt((daily.x_km.to_numpy()[:, None] - hx[None]) ** 2
                      + (daily.y_km.to_numpy()[:, None] - hy[None]) ** 2).min(axis=1)
    daily = daily[nearest > DWD_EXCLUSION_KM]
    listing = fetch(f"{DWD_DAILY}/").decode("latin-1")
    archives = {m.group(1): m.group(0) for m in re.finditer(r"tageswerte_RR_(\d{5})_\d{8}_\d{8}_hist\.zip", listing)}
    daily = daily[daily.dwd_id.isin(archives)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        records = list(pool.map(lambda i: dwd_daily_station(i, archives[i]), daily.dwd_id))
    values = pd.concat(records, ignore_index=True)
    manual = values.groupby("dwd_id").manual.all()
    daily = daily[daily.dwd_id.isin(manual.index[manual])]
    daily["station"] = "DWD" + daily.dwd_id
    daily = daily.drop_duplicates(["x_km", "y_km"]).sort_values("station")
    print(f"dwd_germany: {len(daily)} eligible daily-only manual gauges", flush=True)
    stations = select_spread(daily, GERMANY_GAUGES)
    table = values.merge(stations[["dwd_id", "station", "x_km", "y_km", "elevation_m"]], on="dwd_id",
                         validate="many_to_one")
    # Reading at 05:50 UTC is 06:50 CET (07:50 CEST, the warm season); obs_hour_local is in CEST.
    table["obs_hour_local"] = DWD_END_HOUR_UTC + 3
    return table.sort_values(["date", "station"]).reset_index(drop=True)


def radolan_xy(lat, lon):
    """RADOLAN polar stereographic grid (900 x 900, 1 km): column and row of each point, rows from south."""
    phi, lam = np.deg2rad(np.asarray(lat, float)), np.deg2rad(np.asarray(lon, float) - 10.0)
    scale = 6370.04 * (1 + np.sin(np.deg2rad(60.0))) / (1 + np.sin(phi))
    x = scale * np.cos(phi) * np.sin(lam)
    y = -scale * np.cos(phi) * np.cos(lam)
    return x + 523.4622, y + 4658.6447


def radolan_decode(raw):
    """Decode a RADOLAN binary composite into mm, with NaN where there is no radar coverage."""
    end = raw.index(b"\x03")
    header = raw[:end].decode("ascii")
    rows, cols = map(int, re.search(r"GP\s*(\d+)x\s*(\d+)", header).groups())
    precision = float("1" + re.search(r"PR\s*(E[-+]\d+)", header).group(1)) if "PR" in header else 1.0
    data = np.frombuffer(raw[end + 1:end + 1 + 2 * rows * cols], dtype="<u2").reshape(rows, cols)
    field = (data & 0x0FFF).astype(np.float32) * precision
    field[(data & 0x2000) > 0] = np.nan  # no data
    field[(data & 0x4000) > 0] *= -1
    return field


def radolan_month(month, wanted):
    """Stream a monthly RADOLAN SF archive and keep the composites ending at the wanted times (UTC)."""
    stores = {when: RAW / "radolan" / f"sf_{when:%Y%m%d%H%M}.npy" for when in wanted}
    missing = {when for when, path in stores.items() if not path.exists()}
    if missing:
        stamps = {f"{when:%y%m%d%H%M}": when for when in missing}
        url = f"{RADOLAN_SF}/{month:%Y}/SF{month:%Y%m}.tar.gz"
        for attempt in range(4):
            try:
                with urlopen(url, timeout=300) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
                    for member in archive:
                        stamp = re.search(r"sf_10000-(\d{10})-", member.name)
                        if stamp and stamp.group(1) in stamps:
                            path = stores[stamps[stamp.group(1)]]
                            path.parent.mkdir(parents=True, exist_ok=True)
                            raw = archive.extractfile(member).read()
                            if member.name.endswith(".gz"):
                                raw = gzip.decompress(raw)
                            np.save(path, radolan_decode(raw).astype(np.float32))
                            if all(p.exists() for p in stores.values()):
                                break
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
    return {when: np.load(path) if path.exists() else None for when, path in stores.items()}


def germany_radar(table):
    """Mean RADOLAN SF over the 3 x 3 km around each gauge, for the gauge's window and the next one."""
    south, north, west, east = GERMANY
    gauges = table.drop_duplicates("station")[["station", "x_km", "y_km"]]
    lat = south + gauges.y_km.to_numpy() / 111.32
    lon = west + gauges.x_km.to_numpy() / (111.32 * np.cos(np.deg2rad((south + north) / 2)))
    gx, gy = radolan_xy(lat, lon)
    cols, rows = np.floor(gx).astype(int), np.floor(gy).astype(int)
    where = {station: i for i, station in enumerate(gauges.station)}
    ends = pd.DatetimeIndex(sorted({date + pd.Timedelta(days=shift, hours=DWD_END_HOUR_UTC, minutes=50)
                                    for date in table.date.unique() for shift in (1, 2)}))
    fields = {}
    by_month = pd.Series(ends, index=ends).groupby(ends.to_period("M"))
    with ThreadPoolExecutor(3) as pool:
        for found in pool.map(lambda item: radolan_month(item[0].to_timestamp(), list(item[1])), by_month):
            fields.update(found)
    sampled = {}
    for when, field in fields.items():
        if field is None:
            sampled[when] = np.full(len(gauges), np.nan)
            continue
        stack = np.stack([field[rows + dr, cols + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)])
        with np.errstate(all="ignore"):
            sampled[when] = np.nanmean(stack, axis=0)
    index = np.array([where[s] for s in table.station])
    out = table[["station", "date"]].copy()
    for label, shift in (("prev", 1), ("next", 2)):
        stamp = table.date + pd.Timedelta(days=shift, hours=DWD_END_HOUR_UTC, minutes=50)
        out[f"radar_mm_{label}"] = [sampled[e][i] for e, i in zip(stamp, index)]
    out["dataset"] = "dwd_germany"
    return out


PANELS = {"noaa_arizona": (arizona_gauges, arizona_radar), "dwd_germany": (germany_gauges, germany_radar)}
RADAR_COLUMNS = ["dataset", "station", "date", "radar_mm_prev", "radar_mm_next", "radar_log_prev", "radar_log_next",
                 "radar_quality_prev", "radar_quality_next"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--panels", nargs="+", choices=sorted(PANELS), default=sorted(PANELS),
                        help="panels to rebuild; the rows of the other panels in covariates/radar.csv are kept")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "covariates").mkdir(exist_ok=True)
    radar_path = OUT / "covariates" / "radar.csv"
    kept = []
    if radar_path.exists():
        previous = pd.read_csv(radar_path, dtype={"station": str})
        kept.append(previous[~previous.dataset.isin(args.panels)])
    for key in args.panels:
        build_gauges, build_radar = PANELS[key]
        table = build_gauges()
        radar = build_radar(table)
        covered = radar[["radar_mm_prev", "radar_mm_next"]].notna().all(axis=1).to_numpy()
        print(f"{key}: dropped {np.sum(~covered)} gauge-days without radar coverage", flush=True)
        table, radar = table[covered], radar[covered].copy()
        table[COLUMNS].to_csv(OUT / f"{key}.csv", index=False, float_format="%.8f")
        radar["radar_log_prev"] = np.log1p(radar.radar_mm_prev)
        radar["radar_log_next"] = np.log1p(radar.radar_mm_next)
        radar["date"] = radar.date.dt.strftime("%Y-%m-%d")
        kept.append(radar.reindex(columns=RADAR_COLUMNS))
        print(key, len(table), table.station.nunique(), table.date.nunique(), flush=True)
    order = {key: i for i, key in enumerate(PANELS)}
    radar = pd.concat(kept, ignore_index=True)
    radar = radar.sort_values(["dataset", "date", "station"], key=lambda c: c.map(order) if c.name == "dataset" else c)
    radar[RADAR_COLUMNS].to_csv(radar_path, index=False, float_format="%.5g")
    with (OUT / "SHA256SUMS").open("w") as stream:
        for path in sorted(OUT.rglob("*.csv")):
            stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(OUT)}\n")


if __name__ == "__main__":
    main()
