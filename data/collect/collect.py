"""Download public gauge data and build the analysis tables."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen
import hashlib
import json
import time

import numpy as np
import pandas as pd
import rdata
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
NOAA = "https://www.ncei.noaa.gov/pub/data/ghcn/daily"
METEO = "https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn-precip"
METEO_STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn-precip/items?limit=100"
SIC = "https://raw.githubusercontent.com/cran/geoR/master/data/SIC.rda"
SIC_GSTAT = "https://raw.githubusercontent.com/cran/gstat/master/data/sic97.rda"
REGIONS = {
    "noaa_pacific_nw": (44.5, 48.8, -124.9, -120.4),
    "noaa_florida": (25.1, 28.9, -82.9, -79.9),
}
DATES = pd.DatetimeIndex([
    date for year in (2022, 2023, 2024)
    for date in pd.date_range(f"{year}-05-05", f"{year}-10-15", freq="14D")
])
COLUMNS = ["station", "date", "x_km", "y_km", "elevation_m", "rain_mm"]


def download(url, name):
    path = RAW / name
    if not path.exists():
        for attempt in range(3):
            try:
                with urlopen(url, timeout=35) as response:
                    contents = response.read()
                path.write_bytes(contents)
                break
            except (URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
    return path


def select_spread(stations, limit):
    xy = stations[["x_km", "y_km"]].to_numpy()
    selected = [np.argmin(np.sum((xy - xy.mean(axis=0)) ** 2, axis=1))]
    distance = np.full(len(xy), np.inf)
    while len(selected) < min(limit, len(xy)):
        distance = np.minimum(distance, np.sum((xy - xy[selected[-1]]) ** 2, axis=1))
        selected.append(int(distance.argmax()))
    return stations.iloc[selected]


def noaa_data():
    inventory = download(f"{NOAA}/ghcnd-inventory.txt", "ghcnd-inventory.txt")
    station_file = download(f"{NOAA}/ghcnd-stations.txt", "ghcnd-stations.txt")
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
    for key, (south, north, west, east) in REGIONS.items():
        stations = meta.loc[meta.lat.between(south, north) & meta.lon.between(west, east)
                            & meta.elevation_m.ne(-999.9)].copy()
        # Local equirectangular coordinates. Keep one gauge per exact coordinate.
        stations["x_km"] = (stations.lon - west) * 111.32 * np.cos(np.deg2rad((south + north) / 2))
        stations["y_km"] = (stations.lat - south) * 111.32
        stations = stations.drop_duplicates(["x_km", "y_km"]).sort_values("station")
        stations = select_spread(stations, 85)
        with ThreadPoolExecutor(max_workers=12) as pool:
            records = list(pool.map(noaa_station, stations.station))
        yield key, pd.concat(records, ignore_index=True).merge(stations, on="station", validate="many_to_one")


def noaa_station(station):
    name = f"{station}.csv.gz"
    raw = pd.read_csv(download(f"{NOAA}/by_station/{name}", name), header=None, low_memory=False,
                      names=["station", "day", "element", "value", "mflag", "qflag", "sflag", "time"],
                      dtype={"day": str})
    date_strings = DATES.strftime("%Y%m%d")
    raw = raw.loc[raw.element.eq("PRCP") & raw.day.isin(date_strings) & raw.qflag.isna()
                  & ~raw.mflag.isin(["B", "D", "P"]) & raw.value.ge(0)].copy()
    raw["date"] = pd.to_datetime(raw.day, format="%Y%m%d")
    raw["rain_mm"] = raw.value / 10
    return raw[["station", "date", "rain_mm"]]


def meteo_station(asset):
    station, url = asset
    name = f"ogd-smn-precip_{station.lower()}_d_historical.csv"
    path = download(url, name)
    raw = pd.read_csv(path, sep=";", encoding="latin-1", usecols=["reference_timestamp", "rre150d0"])
    raw["date"] = pd.to_datetime(raw.reference_timestamp.str[:10], format="%d.%m.%Y")
    raw["rain_mm"] = pd.to_numeric(raw.rre150d0, errors="coerce")
    return raw.loc[raw.date.isin(DATES) & raw.rain_mm.ge(0), ["date", "rain_mm"]].assign(station=station)


def meteo_data():
    name = "ogd-smn-precip_meta_stations.csv"
    stations = pd.read_csv(download(f"{METEO}/{name}", name), sep=";", encoding="latin-1").rename(
        columns={"station_abbr": "station", "station_coordinates_lv95_east": "x_km",
                 "station_coordinates_lv95_north": "y_km", "station_height_masl": "elevation_m"})
    stations = stations.dropna(subset=["x_km", "y_km", "elevation_m"]).drop_duplicates(["x_km", "y_km"])
    stations[["x_km", "y_km"]] /= 1000
    url, page = METEO_STAC, 1
    assets = {}
    while url:
        document = json.loads(download(url, f"meteoswiss_stac_{page}.json").read_text())
        for item in document["features"]:
            identifier = item["id"]
            key = f"ogd-smn-precip_{identifier}_d_historical.csv"
            if key in item["assets"]:
                assets[identifier.upper()] = item["assets"][key]["href"]
        url = next((link["href"] for link in document["links"] if link["rel"] == "next"), None)
        page += 1
    matched = [(station, assets[station]) for station in stations.station if station in assets]
    with ThreadPoolExecutor(max_workers=12) as pool:
        records = [record for record in pool.map(meteo_station, matched) if len(record)]
    return pd.concat(records, ignore_index=True).merge(stations[COLUMNS[:1] + COLUMNS[2:5]],
                                                       on="station", validate="many_to_one")


def sic_data():
    raw = rdata.read_rda(download(SIC, "SIC.rda"))
    frames = []
    for key, role in (("sic.100", "train"), ("sic.367", "test")):
        values = raw[key]
        xy = np.asarray(values["coords"])
        frames.append(pd.DataFrame({"x_km": xy[:, 0], "y_km": xy[:, 1],
                                    "elevation_m": values["covariate"].altitude.to_numpy(),
                                    "rain_mm": np.asarray(values["data"]) / 10, "sic_split": role}))
    result = pd.concat(frames, ignore_index=True)
    original = rdata.read_rda(download(SIC_GSTAT, "sic97_gstat.rda"))["sic_full"]
    geo_r_xy = result[["x_km", "y_km"]].to_numpy()
    gstat_xy = np.asarray(original.coords) / 1000
    distances = cdist(geo_r_xy - geo_r_xy.min(axis=0), gstat_xy - gstat_xy.min(axis=0))
    match = distances.argmin(axis=1)
    if len(np.unique(match)) != len(result) or distances.min(axis=1).max() > 1e-6:
        raise ValueError("SIC97 coordinate match failed")
    # geoR substitutes 0.05 mm at five dry sites. Restore the original zeros and station IDs.
    result["rain_mm"] = original.data.rainfall.to_numpy()[match] / 10
    result["station"] = [f"SIC{i:03d}" for i in original.data.ID.to_numpy()[match]]
    return result.assign(date="1986-05-08")


def save(key, table):
    cols = COLUMNS + (["sic_split"] if "sic_split" in table else [])
    result = table[cols].sort_values(["date", "station"])
    if result.empty or result.duplicated(["date", "station"]).any():
        raise ValueError(f"{key} has empty or duplicate observations")
    result.to_csv(DATA / f"{key}.csv", index=False, float_format="%.8f")
    print(key, len(result), result.station.nunique(), result.date.nunique(), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("group", nargs="?", choices=["sic", "meteo", "noaa"])
    group = parser.parse_args().group
    RAW.mkdir(parents=True, exist_ok=True)
    if group in (None, "sic"):
        save("swiss_sic97", sic_data())
    if group in (None, "meteo"):
        save("meteoswiss_daily", meteo_data())
    if group in (None, "noaa"):
        for name, main in noaa_data():
            save(name, main)
    if group is None:
        with (DATA / "SHA256SUMS").open("w") as stream:
            for path in sorted(DATA.glob("*.csv")):
                stream.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")
