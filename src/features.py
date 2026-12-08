"""External and engineered features for IE7275 Bluebikes hourly demand (Plan §3.4-3.5).

Owner: Devansh. Shared timestamp convention: column ``ds``, tz-naive America/New_York
local hours, hourly, 2022-01-01 00:00 -> 2026-09-30 23:00.

Public API
----------
get_weather()                      -> hourly weather keyed by ds (cached in data/raw/weather.csv)
holiday_flags(ds)                  -> is_holiday, is_holiday_eve, is_bridge_day
academic_flags(ds)                 -> n_schools_in_session, is_move_in_week, is_finals
calendar_features(ds)              -> hour, dow, month, doy, sin/cos, is_weekend, is_dst, trend_days
build_external_features(ds)        -> all of the above joined on ds, no NaNs
add_ml_features(df, target="y")    -> leak-free lags and shifted rolling stats (ML models only)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WEATHER_CSV = RAW / "weather.csv"
WEATHER_RAW_JSON = RAW / "weather_raw.json"
ACADEMIC_CSV = RAW / "academic_calendar.csv"

START, END = "2022-01-01 00:00", "2026-09-30 23:00"
TREND_ORIGIN = pd.Timestamp("2022-01-01")
TZ = "America/New_York"

WEATHER_URL = (
    "https://archive-api.open-meteo.com/v1/archive?latitude=42.36&longitude=-71.01"
    "&start_date=2022-01-01&end_date=2026-09-30"
    "&hourly=temperature_2m,apparent_temperature,precipitation,rain,snowfall,"
    "wind_speed_10m,relative_humidity_2m,cloud_cover&timezone=America/New_York"
)
WEATHER_VARS = [
    "temperature_2m", "apparent_temperature", "precipitation", "rain", "snowfall",
    "wind_speed_10m", "relative_humidity_2m", "cloud_cover",
]
LAGS = [1, 2, 3, 24, 48, 168, 336]
ROLL_WINDOWS = [24, 168]

log = logging.getLogger("features")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def full_range(start: str = START, end: str = END) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h", name="ds")


# --------------------------------------------------------------------------- DST
def dst_hours(ds: pd.DatetimeIndex) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Return (spring_forward_hours, fall_back_hours) as naive local timestamps in ``ds``'s span.

    Spring-forward: the local 02:00 that does not exist. Fall-back: the local 01:00 that occurs twice.
    """
    days = pd.date_range(ds.min().normalize(), ds.max().normalize(), freq="D")
    spring, fall = [], []
    for d in days:
        h2 = d + pd.offsets.Hour(2)
        h1 = d + pd.offsets.Hour(1)
        try:
            pd.Timestamp(h2).tz_localize(TZ, nonexistent="raise")
        except Exception:
            spring.append(h2)
        try:
            pd.Timestamp(h1).tz_localize(TZ, ambiguous="raise")
        except Exception:
            fall.append(h1)
    return pd.DatetimeIndex(spring), pd.DatetimeIndex(fall)


# ----------------------------------------------------------------------- weather
def _fetch_weather_json() -> dict:
    if WEATHER_RAW_JSON.exists():
        return json.loads(WEATHER_RAW_JSON.read_text())
    import requests

    log.info("Downloading Open-Meteo archive (one call)")
    r = requests.get(WEATHER_URL, timeout=120)
    r.raise_for_status()
    RAW.mkdir(parents=True, exist_ok=True)
    WEATHER_RAW_JSON.write_text(r.text)
    return r.json()


def get_weather(refresh: bool = False) -> pd.DataFrame:
    """Hourly Boston Logan weather keyed by ds, DST-normalized, gaps interpolated.

    Open-Meteo with timezone=America/New_York returns one row per naive local hour
    (the spring-forward 02:00 is present, the fall-back 01:00 appears once). To follow the
    shared convention, the spring-forward hour is replaced by linear interpolation of its
    neighbours; the fall-back hour keeps its single value (the API already gives one value,
    i.e. no second hour to average). Remaining gaps are linearly interpolated and counted.
    """
    if WEATHER_CSV.exists() and not refresh:
        w = pd.read_csv(WEATHER_CSV, parse_dates=["ds"]).set_index("ds")
        return w
    d = _fetch_weather_json()
    w = pd.DataFrame(d["hourly"])
    w["ds"] = pd.to_datetime(w.pop("time"))
    w = w.groupby("ds", as_index=True)[WEATHER_VARS].mean()  # averages any duplicated hour
    idx = full_range()
    w = w.reindex(idx).astype(float)

    spring, _fall = dst_hours(idx)
    w.loc[w.index.isin(spring), WEATHER_VARS] = np.nan
    n_missing = int(w[WEATHER_VARS].isna().any(axis=1).sum())
    n_spring = int(w.index.isin(spring).sum())
    w = w.interpolate(method="linear", limit_direction="both")
    w[["precipitation", "rain", "snowfall"]] = w[["precipitation", "rain", "snowfall"]].clip(lower=0)
    log.info(
        "Weather: %d rows, %d hours interpolated (%d spring-forward DST hours, %d API gaps)",
        len(w), n_missing, n_spring, n_missing - n_spring,
    )
    w.attrs["n_interpolated"] = n_missing
    w.index.name = "ds"
    RAW.mkdir(parents=True, exist_ok=True)
    w.reset_index().to_csv(WEATHER_CSV, index=False)
    return w


def weather_features(ds: pd.DatetimeIndex) -> pd.DataFrame:
    w = get_weather()
    # 48h snowfall sum computed on the full series (before slicing) so the window is complete
    w = w.copy()
    w["is_raining"] = (w["precipitation"] > 0.2).astype(np.int8)
    w["snow_48h"] = w["snowfall"].rolling(48, min_periods=1).sum()
    out = w.reindex(ds)
    if out.isna().any().any():  # ds outside the weather span: nearest-hour fill, logged
        n = int(out.isna().any(axis=1).sum())
        log.warning("Weather: %d requested hours outside cached span, filled ffill/bfill", n)
        out = w.reindex(w.index.union(ds)).ffill().bfill().reindex(ds)
    return out


# ---------------------------------------------------------------------- holidays
def _ma_holidays_fallback(years) -> dict:
    """Rule-based copy of holidays.US(subdiv='MA') used only if the package is missing.

    Includes observed shifts (Sat -> Fri, Sun -> Mon) for fixed-date holidays, like the package.
    """
    def nth_weekday(y, m, wd, n):  # n>=1, or -1 for last
        if n > 0:
            d = pd.Timestamp(y, m, 1)
            d += pd.Timedelta(days=(wd - d.weekday()) % 7)
            return d + pd.Timedelta(weeks=n - 1)
        d = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
        return d - pd.Timedelta(days=(d.weekday() - wd) % 7)

    out = {}
    for y in years:
        fixed = {
            (1, 1): "New Year's Day", (6, 19): "Juneteenth National Independence Day",
            (7, 4): "Independence Day", (11, 11): "Veterans Day", (12, 25): "Christmas Day",
        }
        for (m, dd), name in fixed.items():
            d = pd.Timestamp(y, m, dd)
            out[d.date()] = name
            if d.weekday() == 5:
                out[(d - pd.Timedelta(days=1)).date()] = f"{name} (observed)"
            elif d.weekday() == 6:
                out[(d + pd.Timedelta(days=1)).date()] = f"{name} (observed)"
        out[nth_weekday(y, 1, 0, 3).date()] = "Martin Luther King Jr. Day"
        out[nth_weekday(y, 2, 0, 3).date()] = "Washington's Birthday"
        out[nth_weekday(y, 4, 0, 3).date()] = "Patriots' Day"
        out[nth_weekday(y, 5, 0, -1).date()] = "Memorial Day"
        out[nth_weekday(y, 9, 0, 1).date()] = "Labor Day"
        out[nth_weekday(y, 10, 0, 2).date()] = "Columbus Day"
        out[nth_weekday(y, 11, 3, 4).date()] = "Thanksgiving Day"
    return out


def get_holidays(years=range(2022, 2027)) -> dict:
    try:
        import holidays

        return dict(holidays.US(subdiv="MA", years=list(years)))
    except ImportError:
        log.warning("Package 'holidays' not installed: using built-in MA rule fallback")
        return _ma_holidays_fallback(years)


def holiday_flags(ds: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily flags broadcast to hours.

    is_holiday: date is a MA public holiday (incl. observed days and Patriots' Day).
    is_holiday_eve: next day is a holiday.
    is_bridge_day: a working weekday sandwiched between a holiday and a weekend
                   (Fri after a Thu holiday, Mon before a Tue holiday).
    """
    hol = {pd.Timestamp(d) for d in get_holidays(range(ds.min().year - 1, ds.max().year + 2))}
    days = pd.DatetimeIndex(ds.normalize())
    is_hol = days.isin(list(hol))
    nxt = (days + pd.offsets.Day(1)).isin(list(hol))
    prv = (days - pd.offsets.Day(1)).isin(list(hol))
    dow = days.dayofweek
    bridge = ((dow == 4) & prv | (dow == 0) & nxt) & ~is_hol
    return pd.DataFrame(
        {"is_holiday": is_hol, "is_holiday_eve": nxt & ~is_hol, "is_bridge_day": bridge},
        index=ds,
    ).astype(np.int8)


# ---------------------------------------------------------------------- academic
SCHOOLS = ["NEU", "BU", "Harvard", "MIT"]


def load_academic_calendar() -> pd.DataFrame:
    cal = pd.read_csv(ACADEMIC_CSV, comment="#", parse_dates=["start", "end"])
    return cal


def academic_flags(ds: pd.DatetimeIndex) -> pd.DataFrame:
    """n_schools_in_session (0-4): schools inside a term (classes or finals) and not on a break.
    is_move_in_week: any school's undergraduate move-in window.
    is_finals: any school's final-exam period.
    """
    cal = load_academic_calendar()
    days = pd.DatetimeIndex(ds.normalize())

    def in_events(rows: pd.DataFrame) -> np.ndarray:
        m = np.zeros(len(days), dtype=bool)
        for s, e in zip(rows["start"], rows["end"]):
            m |= (days >= s) & (days <= e)
        return m

    n = np.zeros(len(days), dtype=np.int8)
    for sch in SCHOOLS:
        c = cal[cal["school"] == sch]
        term = in_events(c[c["event"].str.startswith("term_")])
        brk = in_events(c[c["event"].isin(["spring_break", "thanksgiving"])])
        n += (term & ~brk).astype(np.int8)
    return pd.DataFrame(
        {
            "n_schools_in_session": n,
            "is_move_in_week": in_events(cal[cal["event"] == "move_in"]).astype(np.int8),
            "is_finals": in_events(cal[cal["event"].str.startswith("finals_")]).astype(np.int8),
        },
        index=ds,
    )


# ---------------------------------------------------------------------- calendar
def calendar_features(ds: pd.DatetimeIndex) -> pd.DataFrame:
    hour, dow, doy = ds.hour, ds.dayofweek, ds.dayofyear
    spring, fall = dst_hours(ds)
    df = pd.DataFrame(
        {
            "hour": hour, "dow": dow, "month": ds.month, "doy": doy,
            "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7), "dow_cos": np.cos(2 * np.pi * dow / 7),
            "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "is_weekend": (dow >= 5).astype(np.int8),
            "is_dst": (ds.isin(spring) | ds.isin(fall)).astype(np.int8),
            "trend_days": (ds - TREND_ORIGIN).total_seconds() / 86400.0,
        },
        index=ds,
    )
    int_cols = ["hour", "dow", "month", "doy"]
    df[int_cols] = df[int_cols].astype(np.int16)
    return df


# ------------------------------------------------------------------- entrypoints
def build_external_features(ds: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """All non-target features keyed by ds (index and column). No NaNs."""
    ds = full_range() if ds is None else pd.DatetimeIndex(ds, name="ds")
    if ds.tz is not None:
        raise ValueError("ds must be tz-naive America/New_York local time")
    w = weather_features(ds).rename(columns={
        "temperature_2m": "temp", "apparent_temperature": "temp_apparent",
        "wind_speed_10m": "wind_speed", "relative_humidity_2m": "humidity",
    })
    out = pd.concat([calendar_features(ds), w, holiday_flags(ds), academic_flags(ds)], axis=1)
    out.index.name = "ds"
    out = out.reset_index()
    assert not out.isna().any().any(), out.columns[out.isna().any()].tolist()
    return out


def add_ml_features(df: pd.DataFrame, target: str = "y") -> pd.DataFrame:
    """Lags and rolling stats on target.shift(1) (no leakage). Assumes hourly, sorted, gap-free.

    For direct h-step forecasting use only lags >= h (or let mlforecast run recursively).
    Rows in the warm-up (first 336 h) contain NaNs by construction.
    """
    out = df.sort_values("ds").copy()
    y = out[target]
    for L in LAGS:
        out[f"lag_{L}"] = y.shift(L)
    y1 = y.shift(1)
    for wdw in ROLL_WINDOWS:
        out[f"roll_mean_{wdw}"] = y1.rolling(wdw, min_periods=wdw).mean()
        out[f"roll_std_{wdw}"] = y1.rolling(wdw, min_periods=wdw).std()
    return out


# ---------------------------------------------------------------------- self-test
if __name__ == "__main__":
    ds = full_range()
    X = build_external_features(ds)
    assert len(X) == len(ds) == 41616, len(X)
    assert X["ds"].is_monotonic_increasing and X["ds"].is_unique
    assert not X.isna().any().any()
    assert X["n_schools_in_session"].between(0, 4).all()
    spring, fall = dst_hours(ds)
    assert len(spring) == 5 and len(fall) == 4, (len(spring), len(fall))
    assert int(X["is_dst"].sum()) == 9

    day = lambda s: X.loc[X["ds"] == pd.Timestamp(s)].iloc[0]  # noqa: E731
    assert day("2024-04-15")["is_holiday"] == 1, "Patriots' Day 2024"
    assert day("2025-07-03")["is_holiday_eve"] == 1
    assert day("2022-11-25")["is_bridge_day"] == 1, "Fri after Thanksgiving"
    assert day("2025-10-15")["n_schools_in_session"] == 4
    assert day("2025-07-15")["n_schools_in_session"] <= 1

    # leakage check: lag/rolling at t use only y up to t-1
    rng = np.random.default_rng(SEED)
    toy = pd.DataFrame({"ds": ds[:1000], "y": rng.poisson(100, 1000).astype(float)})
    F = add_ml_features(toy)
    t = 500
    assert F["lag_1"].iloc[t] == toy["y"].iloc[t - 1]
    assert F["lag_336"].iloc[t] == toy["y"].iloc[t - 336]
    assert np.isclose(F["roll_mean_24"].iloc[t], toy["y"].iloc[t - 24:t].mean())
    assert np.isclose(F["roll_std_168"].iloc[t], toy["y"].iloc[t - 168:t].std())

    print(f"OK: {X.shape[0]} rows x {X.shape[1]} cols, no NaNs")
    print(X.drop(columns="ds").describe().T[["mean", "min", "max"]].round(2).to_string())
