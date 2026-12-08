"""Leakage-free weather (STRETCH, HAG-19): archived weather FORECASTS instead of observed weather.

The main runs use observed weather (Open-Meteo archive, data/raw/weather.csv) for the forecast week: an
"oracle" no real forecaster has at the origin. This module pulls what a forecaster could have known.

Two Open-Meteo sources, same point (42.36, -71.01, Boston Logan), same 8 variables as weather.csv,
timezone America/New_York, model best_match:

1. Previous Runs API (previous-runs-api.open-meteo.com): `{var}_previous_dayN`, N = 1..7, is the value for
   valid hour ds predicted N*24 h before ds. This is the source for per-origin forecasts.
   Issue-time rule: for origin O and h = 1..168 (ds = O + (h-1) h) we take lead day N = ceil(h / 24), so the
   forecast was issued at ds - 24N h <= O - 1 h (h=1: O-24h; h=24: O-1h; h=25: O-24h; h=168: O-1h).
   Every value used for a forecast week was therefore issued before the origin. Monday origins make N the
   day of the forecast week (Monday = day 1 ... Sunday = day 7).
   Coverage: full lead-time archives start in 2024 (temperature_2m from 2021); see the coverage note.
2. Historical Forecast API (historical-forecast-api.open-meteo.com): one continuous series stitched from the
   first hours of successive model runs (lead about 0-6 h), 2022 onward. It is a forecast-model product with
   no lead-time structure, offered as a training-period stand-in where (1) has no data.

Outputs (hourly.parquet is not touched):
  data/processed/weather_forecast_hourly.parquet   long: origin, ds, h, lead_day, issue_time, 8 vars,
                                                   is_test_origin, is_fall_origin (every Monday 2022-01-03..2026-09-28)
  data/processed/weather_histforecast_hourly.parquet  ds-keyed, 8 vars, 2022-01-01..2026-10-05 (source 2)
  results/weather_forecast_coverage.md             coverage, gaps, and forecast error by lead day vs observed
Raw API responses are cached in data/raw/weather_fc/ (git-ignored with data/).

Run: python -m src.weather_forecast  [--refresh]
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd

from src.evaluate import HORIZON, get_origins
from src.features import RAW, ROOT, WEATHER_VARS, dst_hours, get_weather

CACHE = RAW / "weather_fc"
PROC = ROOT / "data" / "processed"
OUT_LONG = PROC / "weather_forecast_hourly.parquet"
OUT_HIST = PROC / "weather_histforecast_hourly.parquet"
NOTE = ROOT / "results" / "weather_forecast_coverage.md"
LAT, LON, TZ, MODEL = 42.36, -71.01, "America/New_York", "best_match"
START, END = "2022-01-01", "2026-10-05"   # END covers the full 168 h of the last test origin (2026-09-28)
PREV_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
DAYS = range(1, 8)


def _get(url: str, params: dict, cache_name: str, refresh: bool) -> dict:
    f = CACHE / cache_name
    if f.exists() and not refresh:
        return json.loads(f.read_text())
    import requests  # urllib's chunked reads were cut off mid-transfer through the proxy; requests is reliable

    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=180)
            r.raise_for_status()
            txt = r.text
            break
        except Exception as e:  # rate limit / transient
            if attempt == 2:
                raise
            print(f"  retry {attempt + 1} {cache_name}: {e}", file=sys.stderr)
            time.sleep(10 * (attempt + 1))
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_text(txt)
    time.sleep(1)
    return json.loads(txt)


def _chunks(freq: str):
    edges = list(pd.date_range(START, END, freq=freq)) + [pd.Timestamp(END) + pd.Timedelta(days=1)]
    edges[0] = pd.Timestamp(START)
    for a, b in zip(edges[:-1], edges[1:]):
        if a < b:
            yield a.date().isoformat(), (b - pd.Timedelta(days=1)).date().isoformat()


def _to_frame(d: dict) -> pd.DataFrame:
    h = pd.DataFrame(d["hourly"])
    h["ds"] = pd.to_datetime(h.pop("time"))
    return h.groupby("ds").mean()   # the fall-back 01:00 appears once; mean() is a no-op safeguard


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex to every naive local hour, interpolate the spring-forward hour and gaps of <= 3 h only
    (longer gaps stay NaN so that coverage is reported honestly)."""
    idx = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h", name="ds")
    df = df.reindex(idx).astype(float)
    spring, _ = dst_hours(idx)
    df.loc[df.index.isin(spring)] = np.nan
    df = df.interpolate(method="linear", limit=3, limit_area="inside")
    precip = [c for c in df.columns if c.split("_previous")[0] in ("precipitation", "rain", "snowfall")]
    df[precip] = df[precip].clip(lower=0)
    return df


def fetch_previous_runs(refresh: bool = False) -> pd.DataFrame:
    cols = [f"{v}_previous_day{n}" for v in WEATHER_VARS for n in DAYS]
    parts = []
    for a, b in _chunks("QS"):
        p = dict(latitude=LAT, longitude=LON, hourly=",".join(cols), start_date=a, end_date=b, timezone=TZ, models=MODEL)
        try:
            parts.append(_to_frame(_get(PREV_URL, p, f"prev_{a}_{b}.json", refresh)))
        except Exception:  # large quarter responses can drop mid-transfer: fall back to monthly requests
            for m0 in pd.date_range(a, b, freq="MS"):
                m1 = min(m0 + pd.offsets.MonthEnd(0), pd.Timestamp(b))
                pm = dict(p, start_date=m0.date().isoformat(), end_date=m1.date().isoformat())
                parts.append(_to_frame(_get(PREV_URL, pm, f"prev_{pm['start_date']}_{pm['end_date']}.json", refresh)))
    return _normalize(pd.concat(parts).sort_index())[cols]


def fetch_hist_forecast(refresh: bool = False) -> pd.DataFrame:
    parts = []
    for a, b in _chunks("QS"):
        p = dict(latitude=LAT, longitude=LON, hourly=",".join(WEATHER_VARS), start_date=a, end_date=b, timezone=TZ, models=MODEL)
        parts.append(_to_frame(_get(HIST_URL, p, f"hist_{a}_{b}.json", refresh)))
    return _normalize(pd.concat(parts).sort_index())[WEATHER_VARS]


def build_long(prev: pd.DataFrame) -> pd.DataFrame:
    """One row per (Monday origin, h): the forecast issued at or before the origin (rule in module doc)."""
    origins = pd.date_range("2022-01-03", "2026-09-28", freq="W-MON")
    h = np.arange(1, HORIZON + 1)
    lead = np.ceil(h / 24).astype(int)
    test, fall = set(get_origins("test")), set(get_origins("fall"))
    rows = []
    for o in origins:
        ds = o + pd.to_timedelta(h - 1, unit="h")
        block = prev.reindex(ds)
        out = {"origin": o, "ds": ds, "h": h, "lead_day": lead, "issue_time": ds - pd.to_timedelta(24 * lead, unit="h")}
        for v in WEATHER_VARS:
            m = block[[f"{v}_previous_day{n}" for n in DAYS]].to_numpy()
            out[v] = m[np.arange(len(h)), lead - 1]
        df = pd.DataFrame(out)
        df["is_test_origin"], df["is_fall_origin"] = o in test, o in fall
        rows.append(df)
    long = pd.concat(rows, ignore_index=True)
    assert (long["issue_time"] < long["origin"]).all()
    return long


def _pct(x: pd.Series) -> str:
    return f"{100 * x.notna().mean():.0f}%"


def write_note(long: pd.DataFrame, hist: pd.DataFrame, obs: pd.DataFrame) -> None:
    periods = {
        "Train 2022-2023": (long.origin < "2024-01-01"),
        "Train 2024": (long.origin >= "2024-01-01") & (long.origin < "2025-01-01"),
        "Val 2025 (Jan-Sep)": (long.origin >= "2025-01-01") & (long.origin < "2025-10-01"),
        "Fall check (13 origins)": long.is_fall_origin,
        "Test (39 origins)": long.is_test_origin,
    }
    L = ["# Leakage-free weather: coverage and gaps (HAG-19)", "",
         "Built by `python -m src.weather_forecast`. Point 42.36, -71.01 (Boston Logan), Open-Meteo model `best_match`, "
         "the same 8 variables as `data/raw/weather.csv`.", "",
         "## Issue-time rule", "",
         "`data/processed/weather_forecast_hourly.parquet` has one row per Monday origin O and h = 1..168 "
         "(ds = O + (h-1) h). Each value is Open-Meteo Previous Runs `{var}_previous_dayN` with N = lead_day = ceil(h/24): "
         "the value for ds predicted N x 24 h before ds. So `issue_time` = ds - 24N h is at most O - 1 h "
         "(h=1 -> O-24h, h=24 -> O-1h, h=25 -> O-24h, h=168 -> O-1h). Every forecast-week value was issued before the origin "
         "(asserted in code). Caveat: Open-Meteo aligns runs to valid time and does not publish each value's model-run time; "
         "a run issued in the last few hours before O might not have been downloadable at O, so for the hours nearest each "
         "24 h boundary the information may be up to a few hours newer than a real forecaster at O would have had.", "",
         "## Coverage of the per-origin forecasts (share of non-missing hours)", "",
         "| Period | origins | " + " | ".join(WEATHER_VARS) + " |",
         "|---|---|" + "---|" * len(WEATHER_VARS)]
    for name, m in periods.items():
        sub = long[m]
        L.append(f"| {name} | {sub.origin.nunique()} | " + " | ".join(_pct(sub[v]) for v in WEATHER_VARS) + " |")
    full = long.groupby("origin")[WEATHER_VARS].apply(lambda g: g.notna().all().all())
    first_full = full[full].index.min()
    all_full_after = full[full.index >= first_full].all()
    L += ["", f"First origin with every variable complete for all 168 h: **{first_full.date()}**"
          + ("" if all_full_after else " (some later origins still have gaps, listed below)") + ".", ""]
    gaps = long[long.origin >= first_full].groupby("origin")[WEATHER_VARS].apply(lambda g: g.isna().sum())
    gaps = gaps[gaps.sum(axis=1) > 0]
    if len(gaps):
        L += ["Origins after that with missing hours (count of missing hours per variable):", "",
              "| origin | " + " | ".join(WEATHER_VARS) + " |", "|---|" + "---|" * len(WEATHER_VARS)]
        L += [f"| {o.date()} | " + " | ".join(str(int(x)) for x in r) + " |" for o, r in gaps.iterrows()]
        L.append("")
    hp = hist.loc[: "2026-09-30 23:00"]
    L += ["## Historical Forecast series (training stand-in)", "",
          "`data/processed/weather_histforecast_hourly.parquet`: one ds-keyed series, 2022-01-01 to 2026-10-05, stitched from "
          "the first hours of successive runs (lead about 0-6 h). Use it where the per-origin forecasts have no data "
          "(2022-2023 for most variables). It is a model forecast, not an observation, but its lead is short, so for the forecast "
          "week it is close to the oracle; it must not be used as the forecast-week input at an origin.", "",
          "| years | " + " | ".join(WEATHER_VARS) + " |", "|---|" + "---|" * len(WEATHER_VARS)]
    for y in sorted(set(hp.index.year)):
        s = hp[hp.index.year == y]
        L.append(f"| {y} | " + " | ".join(_pct(s[v]) for v in WEATHER_VARS) + " |")
    # sanity: error vs observed by lead day, 2025-2026 origins (fully covered)
    ev = long[long.origin >= "2025-01-01"].merge(obs[WEATHER_VARS], left_on="ds", right_index=True, suffixes=("", "_obs"))
    L += ["", "## Forecast error against observed weather (`weather.csv`), origins 2025-01-06 to 2026-09-28", "",
          "MAE by lead day. Temperature, wind, humidity and cloud-cover errors grow steadily with lead, which confirms these are genuine forecasts and not the observations; hourly precipitation error is small and noisy at every lead.", "",
          "| lead_day | temperature_2m (°C) | precipitation (mm) | wind_speed_10m (km/h) | relative_humidity_2m (%) | cloud_cover (%) |",
          "|---|---|---|---|---|---|"]
    for n, g in ev.groupby("lead_day"):
        L.append(f"| {n} | " + " | ".join(f"{(g[v] - g[v + '_obs']).abs().mean():.2f}" for v in
                                         ["temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m", "cloud_cover"]) + " |")
    hh = hp.loc["2025-01-01":].join(obs[WEATHER_VARS], rsuffix="_obs", how="inner")
    L += ["", f"Historical Forecast series, same period: temperature MAE {(hh.temperature_2m - hh.temperature_2m_obs).abs().mean():.2f} °C "
          "(shorter lead, so smaller than lead day 1)."]
    NOTE.write_text("\n".join(L) + "\n")


def main(refresh: bool = False) -> None:
    prev = fetch_previous_runs(refresh)
    hist = fetch_hist_forecast(refresh)
    long = build_long(prev)
    PROC.mkdir(parents=True, exist_ok=True)
    long.to_parquet(OUT_LONG, index=False)
    hist.reset_index().to_parquet(OUT_HIST, index=False)
    write_note(long, hist, get_weather())
    print(f"wrote {OUT_LONG.relative_to(ROOT)} {long.shape}, {OUT_HIST.relative_to(ROOT)} {hist.shape}, {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main(refresh="--refresh" in sys.argv)
