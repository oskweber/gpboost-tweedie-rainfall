# Gauge data snapshots

The CSVs contain the exact inputs for the reported experiment. Verify them with
`(cd data && sha256sum -c SHA256SUMS)`. The scripts in `collect/` can rebuild them
from the providers. Upstream archives may revise historical records, so a
refresh can change the checksums. The snapshot was retrieved on 1 December 2026.

| File | Source and target | Analysis rows | Stations | Dates |
| --- | --- | ---: | ---: | ---: |
| swiss_sic97.csv | SIC97 Swiss 24-hour rainfall on 8 May 1986 | 467 | 467 | 1 |
| meteoswiss_daily.csv | MeteoSwiss automatic precipitation gauges, daily precipitation `rre150d0` | 5,037 | 141 | 36 |
| noaa_pacific_nw.csv | NOAA GHCN-Daily western Washington and Oregon, daily `PRCP` | 2,525 | 85 | 36 |
| noaa_florida.csv | NOAA GHCN-Daily Florida peninsula, daily `PRCP` | 2,354 | 84 | 36 |

All inputs use the columns `station`, `date` (provider's calendar date),
`x_km`, `y_km`, `elevation_m` and `rain_mm` (daily precipitation in mm).
SIC97 adds `sic_split`. The benchmark uses only coordinates, elevation and the
observed precipitation at the available gauges on the same date. Elevation is
static station metadata. Daily precipitation can include frozen precipitation
as liquid-water equivalent and gauge reporting intervals can differ across
providers and stations.

Panels that come with a radar covariate are in [radar_panels](radar_panels/README.md).

## SIC97

The original holdout contains 100 calibration and 367 validation gauges.
We match geoR's elevation and split records to gstat's original station IDs
and rain totals by a translation of projected coordinates. The match
restores five zeros represented by 0.05 mm in geoR. Original amounts in
tenths of millimetres are divided by ten. Sources are the
[original gstat dataset documentation](https://r-spatial.github.io/gstat/reference/sic97.html)
and the [geoR SIC documentation](https://search.r-project.org/CRAN/refmans/geoR/html/SIC.html).
The data originate with the Spatial Interpolation Comparison 1997 project.
Source access is through the GPL-distributed R packages as attributed above.

## Multi-day panels

Observations were selected every 14 days starting 5 May in each of
2022–2024, ending by 15 October. The same dates were used in all three panels.
The schedule was chosen without ranking dates by precipitation.

- Source: MeteoSwiss. Historical daily automatic precipitation station assets
  are discovered through the provider's STAC inventory and joined to
  station elevation and LV95 coordinates. The script drops missing and
  negative values. [Data documentation](https://opendatadocs.meteoswiss.ch/a-data-groundbased/a2-automatic-precipitation-stations) ·
  [Terms of use](https://opendatadocs.meteoswiss.ch/general/terms-of-use).
- Source: NOAA NCEI, Menne et al. (2012), GHCN-Daily, Version 3. The script
  uses U.S. GHCN cooperative, ASOS or volunteer-network gauge IDs with
  `PRCP` inventory coverage spanning 2022–2024. It selects up to 85
  unique-coordinate sites per box by farthest-point sampling on coordinates
  alone, then retains valid nonnegative precipitation on the fixed dates.
  The boxes are 44.5–48.8°N, 124.9–120.4°W and 25.1–28.9°N,
  82.9–79.9°W. It discards nonblank quality flags, as well as measurement flags
  B, D and P to keep the selected daily-total measurement rules consistent.
  Reported trace zeros stay zero. Raw measurements are in tenths of
  millimetres and are divided by ten. East and north coordinates use a local
  equirectangular projection in kilometres.
  [Dataset citation](https://doi.org/10.7289/V5D21VHZ) ·
  [File format and flag documentation](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt).

## Covariates

`collect/covariates.py` builds `covariates/terrain.csv` (one row per gauge) and
`covariates/era5.csv` (one row per gauge and date) for the three daily
panels. Station coordinates are converted back to WGS84 (swisstopo's
approximate LV95 formulas; the inverse of the NOAA local projection).

- Terrain: [Tilezen terrain tiles](https://registry.opendata.aws/terrain-tiles/)
  on AWS open data, terrarium encoding at zoom 10 (SRTM outside the US,
  USGS 3DEP inside). Columns: DEM elevation, slope, northness, eastness,
  topographic position within 2 and 10 km, and relief within 10 km.
- ERA5: hourly total precipitation from the
  [ARCO ERA5](https://github.com/google-research/arco-era5) Zarr store on
  Google Cloud public data (Hersbach et al., 2020; Copernicus Climate Change
  Service). Columns `era5_mm_prev` and `era5_mm_next` are the 24-hour totals
  ending at, and starting at, the provider's reading time on the date.

Within-day Spearman correlation between ERA5 and gauge totals has a median
of 0.39 (MeteoSwiss, following window), 0.31 (Florida, ending window) and
0.27 (Pacific NW, ending window).
