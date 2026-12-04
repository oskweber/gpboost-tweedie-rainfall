# Gauge panels with a radar covariate

`collect_radar.py` builds these files. They are kept apart from `data/*.csv` so
that the four-panel benchmark and its committed results stay unchanged. Run the
benchmark on them with `--data data/radar_panels`. Verify the files with
`(cd data/radar_panels && sha256sum -c SHA256SUMS)`. Retrieved on 4 December 2026.

| File | Source and target | Analysis rows | Stations | Dates |
| --- | --- | ---: | ---: | ---: |
| noaa_arizona.csv | NOAA GHCN-Daily, south-central Arizona, daily `PRCP` | 3,616 | 83 | 57 |
| covariates/radar.csv | NOAA MRMS radar-only 24-hour rainfall at those gauges | 3,616 | 83 | 57 |

## Arizona monsoon panel

- **Gauges.** Same rules as the NOAA panels in `collect.py`: U.S. cooperative,
  ASOS or CoCoRaHS gauge IDs with `PRCP` inventory spanning 2022–2024 in the box
  31.3–35.0°N, 114.8–109.0°W, one gauge per coordinate, up to 85 chosen by
  farthest-point sampling on coordinates alone. The median distance to the
  nearest other gauge is 32 km, and a median of 63 gauges report on a date.
  The same quality and measurement flags are dropped. Most selected gauges
  are CoCoRaHS volunteers reading at 07:00 local time. Files come from the NOAA Open Data Dissemination copy of GHCN-Daily
  on AWS (`noaa-ghcn-pds`), which has the same records as NCEI.
- **Dates.** Every 5 days from 1 July to 30 September in 2022, 2023 and 2024
  (57 dates), chosen by calendar alone. This is the monsoon season; outside it
  nearly every gauge is dry. 80% of all gauge readings are zero; the median
  day has 87% dry gauges.
- **Extra column.** `obs_hour_local` is the gauge's reading hour in Arizona
  standard time (UTC−7, no daylight saving), from GHCN's `OBS_TIME`
  (07:00 when missing; 2400 is the end of the date). The benchmark does not use it.
- **Radar covariate.** NOAA Multi-Radar Multi-Sensor (MRMS)
  `RadarOnly_QPE_24H` and `RadarAccumulationQualityIndex_24H`, 0.01° grid,
  from the public AWS bucket `noaa-mrms-pds`. The radar-only product uses no
  gauge readings, so it carries no information from the test gauges. Values
  are the mean over the 3 × 3 pixels (about 3 km) around each gauge.
  `*_prev` is the 24 hours ending at the gauge's reading time on the date,
  which matches the GHCN-Daily convention; `*_next` is the following 24
  hours. `radar_log_prev = log(1 + radar_mm_prev)`. The benchmark sets are
  `radar` (`radar_log_prev`) and `radar_quality` (`radar_quality_prev`, 0–1).
  Within-day Spearman correlation between radar and gauge totals has a median
  of 0.63 for the matching window (0.19 for the next one), against 0.27–0.39
  for ERA5 on the other panels.

Sources: [GHCN-Daily on AWS](https://registry.opendata.aws/noaa-ghcn/)
(Menne et al., 2012; NOAA data, public domain) ·
[MRMS on AWS](https://registry.opendata.aws/noaa-mrms-pds/) (NOAA NSSL/NCEP,
public domain).
