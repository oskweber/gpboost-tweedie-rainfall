# Gauge panels with a radar covariate

`../collect/collect_radar.py` builds these files. They are kept apart from `data/*.csv` so
that the four-panel benchmark and its committed results stay unchanged. Run the
benchmark on them with `--data data/radar_panels --only <panel>`. Verify the files with
`(cd data/radar_panels && sha256sum -c SHA256SUMS)`. Retrieved on 4 December 2026.

| File | Source and target | Analysis rows | Stations | Dates |
| --- | --- | ---: | ---: | ---: |
| noaa_arizona.csv | NOAA GHCN-Daily, south-central Arizona, daily `PRCP` | 3,616 | 83 | 57 |
| dwd_germany.csv | DWD daily gauges, southern Germany, daily `RS` | 5,017 | 85 | 60 |
| covariates/radar.csv | NOAA MRMS radar-only (Arizona) or DWD RADOLAN SF (Germany) 24-hour rainfall at those gauges | 8,633 | 168 | 117 |

## Arizona monsoon panel

- **Gauges.** Same rules as the NOAA panels in `../collect/collect.py`: U.S. cooperative,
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

## Southern Germany panel

- **Gauges.** DWD daily precipitation stations (`more_precip`, historical,
  quality-controlled) with records spanning 2022–2024 in the box
  47.3–50.6°N, 7.5–13.8°E (Baden-Württemberg, Bavaria, southern Hesse and
  Thuringia). The radar covariate is gauge-adjusted (see below), so only
  gauges that report daily totals alone are kept: no hourly precipitation
  record in 2022–2024 under the same station ID, no such hourly gauge within
  2 km, and a manual (Hellmann, "konventionell") gauge throughout 2022–2024
  by the station's instrument metadata. 388 stations qualify; up to 85 are
  chosen by farthest-point sampling on coordinates alone, as for the other
  panels. The median distance to the nearest other gauge is 35 km, and a
  median of 84 gauges report on a date. Values below zero (missing) are dropped.
- **Dates.** Every 8 days from 1 May to 30 September in 2022, 2023 and 2024
  (60 dates), chosen by calendar alone. The warm season avoids snow, which
  neither manual gauges nor radar measure well. 59% of all readings are
  zero; the median day has 64% dry gauges.
- **Reading window.** A DWD daily total stamped with date D covers
  05:51 UTC on D to 05:50 UTC on D + 1 (station parameter metadata:
  "05:51 - 05:50 FT. UTC"). `obs_hour_local` is 8 (07:50 CEST, rounded).
- **Radar covariate.** DWD RADOLAN SF, the 24-hour sum on the 1 km
  polar-stereographic RADOLAN grid, from the monthly archives in
  `grids_germany/daily/radolan/historical/bin` on opendata.dwd.de. Values
  are the mean over the 3 × 3 pixels around each gauge. `*_prev` is the SF
  composite ending at 05:50 UTC on D + 1, which matches the gauge window;
  `*_next` ends 24 hours later. Within-day Spearman correlation with the
  gauges has a median of 0.87 for the matching window (0.02 for the next
  one), and the radar sum is within 2% of the gauge sum. There is no
  quality index, so `radar_quality_*` is empty for this panel.
- **Gauge adjustment.** DWD's public archive keeps only gauge-adjusted
  RADOLAN products (RW, SF, YW); the unadjusted RY composite is kept online
  for two days only. RADOLAN's real-time adjustment uses the hourly
  (automatic) gauges, which are excluded above, so the scored gauges are
  never part of the adjustment. The radar field still carries information
  from nearby hourly gauges outside the panel, which makes it a stronger
  covariate than the Arizona radar-only field. Partner-network hourly
  gauges that are not in the DWD hourly station list could not be
  excluded by this rule.

Sources: [GHCN-Daily on AWS](https://registry.opendata.aws/noaa-ghcn/)
(Menne et al., 2012; NOAA data, public domain) ·
[MRMS on AWS](https://registry.opendata.aws/noaa-mrms-pds/) (NOAA NSSL/NCEP,
public domain) ·
[DWD Climate Data Center](https://opendata.dwd.de/climate_environment/CDC/)
daily precipitation and RADOLAN SF (Deutscher Wetterdienst, CC BY 4.0;
[terms of use](https://opendata.dwd.de/climate_environment/CDC/Terms_of_use.pdf)).
