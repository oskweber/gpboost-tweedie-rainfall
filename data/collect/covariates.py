"""Build gauge covariates for the three daily panels: terrain indices and ERA5 reanalysis rainfall.

Terrain comes from the Mapzen/Tilezen terrarium DEM tiles on AWS open data (SRTM-based outside
the US, 3DEP in the US, zoom 10, roughly 100 m pixels at these latitudes). ERA5 hourly total
precipitation comes from the Google ARCO ERA5 Zarr store (0.25 degree). Neither source uses the
gauge readings of the panels, so the covariates add information that is available everywhere.

Outputs data/covariates/terrain.csv (one row per gauge) and data/covariates/era5.csv (one row per
gauge and date). Run once; the benchmark reads the committed CSVs.
"""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
import time

import numcodecs
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "covariates"
CACHE = ROOT / "data" / "raw" / "covariates"
TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium"
ERA5 = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ZOOM = 10
PANELS = ("meteoswiss_daily", "noaa_florida", "noaa_pacific_nw")
NOAA_BOXES = {"noaa_pacific_nw": (44.5, 48.8, -124.9, -120.4), "noaa_florida": (25.1, 28.9, -82.9, -79.9)}
# Hour (UTC) that ends each provider's daily total. MeteoSwiss rre150d0 runs 06-06 UTC; most
# GHCN-Daily cooperative and CoCoRaHS gauges read at about 07 local time (PDT = UTC-7, EDT = UTC-4).
# Gauges differ, so both the 24 h window ending on the reading date and the one after are given.
DAY_END_UTC = {"meteoswiss_daily": 6, "noaa_florida": 11, "noaa_pacific_nw": 14}


def fetch(url, retries=4):
    for attempt in range(retries):
        try:
            with urlopen(url, timeout=90) as response:
                return response.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def lv95_to_wgs84(east_m, north_m):
    """Swisstopo approximate LV95 to WGS84 formulas (accuracy about 1 m)."""
    y = (east_m - 2_600_000) / 1e6
    x = (north_m - 1_200_000) / 1e6
    lon = (2.6779094 + 4.728982 * y + 0.791484 * y * x + 0.1306 * y * x ** 2 - 0.0436 * y ** 3)
    lat = (16.9023892 + 3.238272 * x - 0.270978 * y ** 2 - 0.002528 * x ** 2
           - 0.0447 * y ** 2 * x - 0.0140 * x ** 3)
    return lat * 100 / 36, lon * 100 / 36


def stations():
    frames = []
    for key in PANELS:
        data = pd.read_csv(ROOT / "data" / f"{key}.csv").drop_duplicates("station")
        if key == "meteoswiss_daily":
            lat, lon = lv95_to_wgs84(data.x_km * 1000, data.y_km * 1000)
        else:
            south, north, west, east = NOAA_BOXES[key]
            lat = south + data.y_km / 111.32
            lon = west + data.x_km / (111.32 * np.cos(np.deg2rad((south + north) / 2)))
        frames.append(pd.DataFrame({"dataset": key, "station": data.station, "lat": lat, "lon": lon,
                                    "elevation_m": data.elevation_m}))
    return pd.concat(frames, ignore_index=True)


def tile(tx, ty):
    path = CACHE / f"terrarium_{ZOOM}_{tx}_{ty}.png"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(fetch(f"{TILES}/{ZOOM}/{tx}/{ty}.png"))
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=float)
    return rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768


def pixel(lat, lon):
    n = 256 * 2 ** ZOOM
    px = (lon + 180) / 360 * n
    py = (1 - np.log(np.tan(np.deg2rad(lat)) + 1 / np.cos(np.deg2rad(lat))) / np.pi) / 2 * n
    return px, py


def window(lat, lon, radius_m):
    """DEM window centred on a point, with the ground size of a pixel in metres."""
    size = 40_075_016.686 * np.cos(np.deg2rad(lat)) / (256 * 2 ** ZOOM)
    half = int(np.ceil(radius_m / size)) + 1
    px, py = pixel(lat, lon)
    cx, cy = int(np.floor(px)), int(np.floor(py))
    x0, x1, y0, y1 = cx - half, cx + half + 1, cy - half, cy + half + 1
    out = np.empty((y1 - y0, x1 - x0))
    for ty in range(y0 // 256, (y1 - 1) // 256 + 1):
        for tx in range(x0 // 256, (x1 - 1) // 256 + 1):
            dem = tile(tx, ty)
            ya, yb = max(y0, ty * 256), min(y1, ty * 256 + 256)
            xa, xb = max(x0, tx * 256), min(x1, tx * 256 + 256)
            out[ya - y0:yb - y0, xa - x0:xb - x0] = dem[ya - ty * 256:yb - ty * 256, xa - tx * 256:xb - tx * 256]
    # Offsets in metres of each pixel centre from the gauge, east and north.
    east = (np.arange(x0, x1) + 0.5 - px) * size
    north = -(np.arange(y0, y1) + 0.5 - py) * size
    return out, *np.meshgrid(east, north)


def terrain_row(row):
    dem, east, north = window(row.lat, row.lon, 10_000)
    dist = np.hypot(east, north)
    centre = np.average(dem[dist < 150])
    # Slope and aspect from a least-squares plane over a 1 km radius, a scale relevant for rain.
    near = dist < 1_000
    design = np.column_stack((np.ones(near.sum()), east[near], north[near]))
    _, gx, gy = np.linalg.lstsq(design, dem[near], rcond=None)[0]
    slope = np.arctan(np.hypot(gx, gy))
    # Downslope direction as unit vector; scale by sin(slope) so flat sites get zero.
    northness = -gy / max(np.hypot(gx, gy), 1e-12) * np.sin(slope)
    eastness = -gx / max(np.hypot(gx, gy), 1e-12) * np.sin(slope)
    return dict(dataset=row.dataset, station=row.station, dem_m=centre, slope_deg=np.degrees(slope),
                northness=northness, eastness=eastness, tpi_2km=centre - dem[dist < 2_000].mean(),
                tpi_10km=centre - dem[dist < 10_000].mean(), relief_10km=dem[dist < 10_000].std())


def terrain(points):
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(terrain_row, (row for row in points.itertuples())))
    return pd.DataFrame(rows)


def era5_hour(index, boxes):
    raw = fetch(f"{ERA5}/total_precipitation/{index}.0.0")
    field = np.frombuffer(numcodecs.Blosc().decode(raw), dtype="<f4").reshape(721, 1440)
    return {key: field[r0:r1, c0:c1].copy() for key, (r0, r1, c0, c1) in boxes.items()}


def era5(points):
    dates = pd.to_datetime(sorted(pd.read_csv(ROOT / "data" / "meteoswiss_daily.csv").date.unique()))
    boxes, grids = {}, {}
    for key, part in points.groupby("dataset"):
        # ERA5 latitude runs from 90 to -90 and longitude from 0 to 359.75 in 0.25 degree steps.
        r0 = int(np.floor((90 - part.lat.max()) / 0.25)) - 1
        r1 = int(np.ceil((90 - part.lat.min()) / 0.25)) + 2
        lon = part.lon % 360
        c0, c1 = int(np.floor(lon.min() / 0.25)) - 1, int(np.ceil(lon.max() / 0.25)) + 2
        boxes[key] = (r0, r1, c0, c1)
        grids[key] = (90 - 0.25 * np.arange(r0, r1), 0.25 * np.arange(c0, c1))
    hours = sorted({int((date + pd.Timedelta(hours=h) - pd.Timestamp("1900-01-01")) / pd.Timedelta("1h"))
                    for date in dates for h in range(-24 + 1, 24 + 15)})
    path = CACHE / "era5_hourly.npz"
    if path.exists():
        stored = np.load(path)
        hourly = {key: stored[key] for key in boxes}
        assert stored["hours"].tolist() == hours
    else:
        with ThreadPoolExecutor(16) as pool:
            fields = list(pool.map(lambda i: era5_hour(i, boxes), hours))
        hourly = {key: np.stack([f[key] for f in fields]) for key in boxes}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, hours=np.array(hours), **hourly)
    position = {hour: i for i, hour in enumerate(hours)}
    rows = []
    for key, part in points.groupby("dataset"):
        lats, lons = grids[key]
        # Bilinear interpolation weights for each gauge.
        fr = (lats[0] - part.lat.to_numpy()) / 0.25
        fc = (part.lon.to_numpy() % 360 - lons[0]) / 0.25
        r, c = np.floor(fr).astype(int), np.floor(fc).astype(int)
        wr, wc = fr - r, fc - c
        for date in dates:
            totals = []
            for start in (-23, 1):
                # ERA5 accumulations are stamped at the end of their hour.
                end = date + pd.Timedelta(hours=DAY_END_UTC[key])
                idx = [position[int((end + pd.Timedelta(hours=h) - pd.Timestamp("1900-01-01")) / pd.Timedelta("1h"))]
                       for h in range(start, start + 24)]
                field = hourly[key][idx].sum(axis=0) * 1000
                totals.append((field[r, c] * (1 - wr) * (1 - wc) + field[r + 1, c] * wr * (1 - wc)
                               + field[r, c + 1] * (1 - wr) * wc + field[r + 1, c + 1] * wr * wc))
            for station, prev, nxt in zip(part.station, *totals):
                rows.append((key, station, date.strftime("%Y-%m-%d"), max(prev, 0), max(nxt, 0)))
    return pd.DataFrame(rows, columns=["dataset", "station", "date", "era5_mm_prev", "era5_mm_next"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    points = stations()
    terrain(points).to_csv(OUT / "terrain.csv", index=False, float_format="%.5g")
    era5(points).to_csv(OUT / "era5.csv", index=False, float_format="%.4g")


if __name__ == "__main__":
    main()
