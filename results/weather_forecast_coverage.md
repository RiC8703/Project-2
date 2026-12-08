# Leakage-free weather: coverage and gaps (HAG-19)

Built by `python -m src.weather_forecast`. Point 42.36, -71.01 (Boston Logan), Open-Meteo model `best_match`, the same 8 variables as `data/raw/weather.csv`.

## Issue-time rule

`data/processed/weather_forecast_hourly.parquet` has one row per Monday origin O and h = 1..168 (ds = O + (h-1) h). Each value is Open-Meteo Previous Runs `{var}_previous_dayN` with N = lead_day = ceil(h/24): the value for ds predicted N x 24 h before ds. So `issue_time` = ds - 24N h is at most O - 1 h (h=1 -> O-24h, h=24 -> O-1h, h=25 -> O-24h, h=168 -> O-1h). Every forecast-week value was issued before the origin (asserted in code). Caveat: Open-Meteo aligns runs to valid time and does not publish each value's model-run time; a run issued in the last few hours before O might not have been downloadable at O, so for the hours nearest each 24 h boundary the information may be up to a few hours newer than a real forecaster at O would have had.

## Coverage of the per-origin forecasts (share of non-missing hours)

| Period | origins | temperature_2m | apparent_temperature | precipitation | rain | snowfall | wind_speed_10m | relative_humidity_2m | cloud_cover |
|---|---|---|---|---|---|---|---|---|---|
| Train 2022-2023 | 104 | 100% | 0% | 0% | 0% | 0% | 0% | 0% | 0% |
| Train 2024 | 53 | 94% | 94% | 94% | 8% | 82% | 94% | 94% | 94% |
| Val 2025 (Jan-Sep) | 39 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Fall check (13 origins) | 13 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| Test (39 origins) | 39 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

First origin with every variable complete for all 168 h: **2024-12-09** (some later origins still have gaps, listed below).

Origins after that with missing hours (count of missing hours per variable):

| origin | temperature_2m | apparent_temperature | precipitation | rain | snowfall | wind_speed_10m | relative_humidity_2m | cloud_cover |
|---|---|---|---|---|---|---|---|---|
| 2026-04-13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 13 |

## Historical Forecast series (training stand-in)

`data/processed/weather_histforecast_hourly.parquet`: one ds-keyed series, 2022-01-01 to 2026-10-05, stitched from the first hours of successive runs (lead about 0-6 h). Use it where the per-origin forecasts have no data (2022-2023 for most variables). It is a model forecast, not an observation, but its lead is short, so for the forecast week it is close to the oracle; it must not be used as the forecast-week input at an origin.

| years | temperature_2m | apparent_temperature | precipitation | rain | snowfall | wind_speed_10m | relative_humidity_2m | cloud_cover |
|---|---|---|---|---|---|---|---|---|
| 2022 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| 2023 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| 2024 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| 2025 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| 2026 | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

## Forecast error against observed weather (`weather.csv`), origins 2025-01-06 to 2026-09-28

MAE by lead day. Temperature, wind, humidity and cloud-cover errors grow steadily with lead, which confirms these are genuine forecasts and not the observations; hourly precipitation error is small and noisy at every lead.

| lead_day | temperature_2m (°C) | precipitation (mm) | wind_speed_10m (km/h) | relative_humidity_2m (%) | cloud_cover (%) |
|---|---|---|---|---|---|
| 1 | 1.35 | 0.17 | 3.76 | 7.52 | 21.76 |
| 2 | 1.55 | 0.13 | 3.87 | 8.22 | 25.06 |
| 3 | 1.75 | 0.12 | 4.18 | 9.50 | 26.29 |
| 4 | 1.93 | 0.20 | 5.01 | 10.71 | 30.02 |
| 5 | 2.47 | 0.12 | 5.93 | 12.62 | 30.47 |
| 6 | 2.71 | 0.14 | 5.96 | 13.98 | 32.11 |
| 7 | 2.92 | 0.21 | 6.57 | 16.22 | 38.20 |

Historical Forecast series, same period: temperature MAE 1.08 °C (shorter lead, so smaller than lead day 1).
