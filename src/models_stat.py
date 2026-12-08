"""Statistical models (Plan §5.2), owner Devansh.

MSTL + AutoETS (noexog): refit at every origin on a trailing window of y_train.
Prophet (exog / noexog): tuned on validation, fit once per period, predicts every origin.

Fit protocol (Plan §2.2, "document which models did which"):
    * tuning   : fit on Train (ds < 2025-01-01), score on validation Jan-Sep 2025
                 (Oct-Dec 2025 is kept out of tuning so the fall check stays out-of-sample).
    * fall     : fit-once models are fit on ds < 2025-10-01, then predict the 13 fall origins.
    * test     : fit-once models are refit on Train+Val (ds < 2026-01-01), then predict the 39 test origins.
    * MSTL     : no fit-once model; refit on the trailing window before each origin.
Models train on ``y_train`` (outage hours imputed, Rishi's data.py) and are scored by evaluate.py on raw ``y``.
Exog runs use observed weather ("oracle weather" upper bound, Plan §9).

Run:   python -m src.models_stat            (real run on data/processed/hourly.parquet)
       python -m src.models_stat --smoke    (synthetic y, 3 origins, tiny grid, writes to scratch only)
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import features as F
from src.evaluate import (FALL_START, HORIZON, HOURLY, ROOT, SEED, TEST_START, VAL_START, get_origins,
                          save_forecast, set_seed, validate_forecast_df)

log = logging.getLogger("models_stat")
TUNING_DIR = ROOT / "results" / "tuning"
VAL_TUNE_END = FALL_START  # tuning window: VAL_START <= ds < FALL_START

CALENDAR_COLS = ["hour", "dow", "month", "doy", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
                 "doy_sin", "doy_cos", "is_weekend", "trend_days"]
WEATHER_COLS = ["temp", "temp_apparent", "precipitation", "rain", "snowfall", "wind_speed", "humidity",
                "cloud_cover", "is_raining", "snow_48h"]
EVENT_COLS = ["is_holiday", "is_holiday_eve", "is_bridge_day", "n_schools_in_session", "is_move_in_week",
              "is_finals"]
EXTERNAL_COLS = WEATHER_COLS + EVENT_COLS


# ------------------------------------------------------------------------- data
def synthetic_y(X: pd.DataFrame, seed: int = SEED) -> np.ndarray:
    """Plausible hourly trip counts from the real features (smoke tests only)."""
    rng = np.random.default_rng(seed)
    h, wkend = X["hour"].to_numpy(), X["is_weekend"].to_numpy()
    commute = np.exp(-0.5 * ((h - 8) / 1.2) ** 2) + 1.3 * np.exp(-0.5 * ((h - 17.5) / 1.5) ** 2)
    leisure = 1.2 * np.exp(-0.5 * ((h - 14) / 3.0) ** 2)
    prof = 0.05 + np.where(wkend == 1, leisure, commute + 0.3 * leisure)
    season = 1 + 0.6 * np.sin(2 * np.pi * (X["doy"].to_numpy() - 110) / 365.25)
    temp = np.clip(1 - ((X["temp"].to_numpy() - 22) / 25) ** 2, 0.15, 1)
    rain = np.where(X["is_raining"].to_numpy() == 1, 0.5, 1.0)
    hol = np.where(X["is_holiday"].to_numpy() == 1, 0.7, 1.0)
    school = 1 + 0.05 * X["n_schools_in_session"].to_numpy()
    growth = 1 + 0.12 * X["trend_days"].to_numpy() / 365.25
    lam = 900 * prof * season * temp * rain * hol * school * growth
    return rng.poisson(lam).astype(float)


def load_data(smoke: bool = False) -> pd.DataFrame:
    """ds, y, y_train + all external feature columns, sorted, hourly, no NaN in features."""
    if smoke or not HOURLY.exists():
        if not smoke:
            raise FileNotFoundError(f"{HOURLY} missing; use --smoke until HAG-8 lands")
        df = F.build_external_features(F.full_range())
        df["y"] = synthetic_y(df)
        df["y_train"] = df["y"]
        return df
    df = pd.read_parquet(HOURLY)
    missing = [c for c in CALENDAR_COLS + EXTERNAL_COLS if c not in df.columns]
    if missing:  # merge whatever features hourly.parquet does not carry
        ext = F.build_external_features(pd.DatetimeIndex(df["ds"]))
        df = df.merge(ext[["ds"] + missing], on="ds", how="left")
    if "y_train" not in df.columns:
        df["y_train"] = df["y"]
    df = df.sort_values("ds").reset_index(drop=True)
    assert not df[CALENDAR_COLS + EXTERNAL_COLS + ["y_train"]].isna().any().any()
    return df


def fit_cutoff(origin: pd.Timestamp) -> pd.Timestamp:
    """Training end (exclusive) of the fit-once model that serves this origin."""
    return TEST_START if origin >= TEST_START else FALL_START


def val_origins(step: int = 1) -> pd.DatetimeIndex:
    """Mondays inside the tuning window (validation Jan-Sep 2025)."""
    m = pd.date_range(VAL_START, VAL_TUNE_END - pd.Timedelta(hours=HORIZON), freq="W-MON")
    return pd.DatetimeIndex(m[::step], name="origin")


def frame(origin: pd.Timestamp, y_hat, lo=None, hi=None, model="", exog=False, secs=0.0) -> pd.DataFrame:
    h = np.arange(1, HORIZON + 1)
    nan = np.full(HORIZON, np.nan)
    return pd.DataFrame({
        "origin": pd.Timestamp(origin), "ds": origin + pd.to_timedelta(h - 1, unit="h"), "h": h,
        "y_hat": np.clip(np.asarray(y_hat, float), 0, None),
        "lo80": nan if lo is None else np.clip(np.asarray(lo, float), 0, None),
        "hi80": nan if hi is None else np.clip(np.asarray(hi, float), 0, None),
        "model": model, "exog": bool(exog), "fit_seconds": float(secs),
    })


def future_rows(df: pd.DataFrame, start, end) -> pd.DataFrame:
    """Feature rows for start..end; hours past the data (last test week ends 2026-10-04) get
    build_external_features() rows (weather held at the last cached hour, logged)."""
    idx = pd.date_range(start, end, freq="h", name="ds")
    have = df[(df["ds"] >= start) & (df["ds"] <= end)]
    miss = idx.difference(pd.DatetimeIndex(have["ds"]))
    if len(miss):
        have = pd.concat([have, F.build_external_features(miss)], ignore_index=True)
    return have.sort_values("ds").reset_index(drop=True)


def mae_on(df: pd.DataFrame, fc: pd.DataFrame) -> float:
    j = fc.merge(df[["ds", "y"]], on="ds")
    return float((j["y"] - j["y_hat"]).abs().mean())


def write(fc: pd.DataFrame, out_dir: Path | None) -> Path:
    """save_forecast() to results/forecasts, or validate and write to out_dir (smoke)."""
    if out_dir is None:
        return save_forecast(fc)
    fc = validate_forecast_df(fc)
    p = Path(out_dir) / f"{fc['model'].iloc[0]}__{'exog' if fc['exog'].iloc[0] else 'noexog'}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    fc.to_parquet(p, index=False)
    return p


def save_json(name: str, obj, out_dir: Path | None = None) -> None:
    d = TUNING_DIR if out_dir is None else Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(json.dumps(obj, indent=2, default=str))


# ------------------------------------------------------------------ MSTL + ETS
def n_jobs() -> int:
    return int(os.environ.get("DEVANSH_NJOBS", max(1, (os.cpu_count() or 2) - 1)))


def _sf(jobs: int):
    from statsforecast import StatsForecast
    from statsforecast.models import MSTL, AutoETS

    return StatsForecast(models=[MSTL(season_length=[24, 168], trend_forecaster=AutoETS(model="ZZN"), alias="m")],
                         freq="h", n_jobs=jobs)


def mstl_forecasts(df: pd.DataFrame, origins, window_weeks: int = 26, log_scale: bool = False,
                   model_name: str = "MSTL_AutoETS") -> pd.DataFrame:
    """Refit MSTL(24,168)+AutoETS on the trailing window before each origin (one series per origin,
    fitted in parallel by statsforecast)."""
    y = df.set_index("ds")["y_train"].astype(float)
    n = window_weeks * 168
    parts = []
    for o in origins:
        hist = y[y.index < o].iloc[-n:]
        v = np.log1p(hist.to_numpy()) if log_scale else hist.to_numpy()
        parts.append(pd.DataFrame({"unique_id": str(o), "ds": hist.index, "y": v}))
    data = pd.concat(parts, ignore_index=True)
    t0 = time.perf_counter()
    try:
        out = _sf(n_jobs()).forecast(df=data, h=HORIZON, level=[80])
    except PermissionError:  # sandboxed shells cannot create process pools
        log.warning("process pool not permitted; MSTL runs single-process")
        out = _sf(1).forecast(df=data, h=HORIZON, level=[80])
    secs = (time.perf_counter() - t0) / len(origins)
    out = out.reset_index() if "unique_id" not in out.columns else out
    inv = np.expm1 if log_scale else (lambda a: a)
    frames = []
    for o in origins:
        g = out[out["unique_id"] == str(o)].sort_values("ds")
        frames.append(frame(o, inv(g["m"].to_numpy()), inv(g["m-lo-80"].to_numpy()), inv(g["m-hi-80"].to_numpy()),
                            model=model_name, exog=False, secs=secs))
    return pd.concat(frames, ignore_index=True)


def tune_mstl(df, grid=None, origins=None, out_dir=None) -> dict:
    grid = grid or {"window_weeks": [8, 26, 52], "log_scale": [False, True]}
    origins = val_origins(step=2) if origins is None else origins
    res = []
    for ww, lg in itertools.product(grid["window_weeks"], grid["log_scale"]):
        fc = mstl_forecasts(df, origins, ww, lg)
        res.append({"window_weeks": ww, "log_scale": lg, "val_mae": mae_on(df, fc)})
        log.info("MSTL %s", res[-1])
    best = min(res, key=lambda r: r["val_mae"])
    save_json("mstl_tuning.json", {"results": res, "best": best, "origins": list(map(str, origins))}, out_dir)
    return best


def run_mstl(df, origins=None, params=None, out_dir=None, tune_kw=None) -> Path:
    params = params or tune_mstl(df, out_dir=out_dir, **(tune_kw or {}))
    origins = get_origins("all") if origins is None else origins
    fc = mstl_forecasts(df, origins, params["window_weeks"], params["log_scale"])
    return write(fc, out_dir)


# --------------------------------------------------------------------- Prophet
PROPHET_REGRESSORS = ["temp", "temp_sq", "precipitation", "snowfall", "snow_48h", "is_raining",
                      "n_schools_in_session", "is_move_in_week", "is_finals"]


def _prophet_frame(df: pd.DataFrame, log_scale: bool, exog: bool) -> pd.DataFrame:
    p = pd.DataFrame({"ds": df["ds"].to_numpy(), "is_weekday": (df["is_weekend"] == 0).to_numpy(),
                      "is_weekend": (df["is_weekend"] == 1).to_numpy()})
    if "y_train" in df:
        p["y"] = np.log1p(df["y_train"].to_numpy()) if log_scale else df["y_train"].to_numpy()
    if exog:
        p["temp_sq"] = df["temp"].to_numpy() ** 2
        for c in PROPHET_REGRESSORS:
            if c != "temp_sq":
                p[c] = df[c].to_numpy()
    return p


def _holiday_frame() -> pd.DataFrame:
    h = F.get_holidays(range(2022, 2027))
    return pd.DataFrame({"holiday": [str(v) for v in h.values()], "ds": pd.to_datetime(list(h.keys())),
                         "lower_window": -1, "upper_window": 1})


def fit_prophet(train: pd.DataFrame, exog: bool, cps: float, mode: str, log_scale: bool,
                uncertainty_samples: int = 300):
    import logging as _l

    from prophet import Prophet
    _l.getLogger("cmdstanpy").setLevel(_l.WARNING)
    m = Prophet(changepoint_prior_scale=cps, seasonality_mode=mode, daily_seasonality=False,
                weekly_seasonality=True, yearly_seasonality=True, interval_width=0.8,
                uncertainty_samples=uncertainty_samples, holidays=_holiday_frame() if exog else None)
    # weekday and weekend days have different daily shapes (commute peaks vs midday leisure)
    m.add_seasonality("daily_weekday", period=1, fourier_order=10, condition_name="is_weekday")
    m.add_seasonality("daily_weekend", period=1, fourier_order=10, condition_name="is_weekend")
    if exog:
        for c in PROPHET_REGRESSORS:
            m.add_regressor(c)
    t0 = time.perf_counter()
    m.fit(_prophet_frame(train, log_scale, exog))
    return m, time.perf_counter() - t0


def prophet_predict(m, df_future: pd.DataFrame, exog: bool, log_scale: bool) -> pd.DataFrame:
    fut = _prophet_frame(df_future.drop(columns=["y_train"], errors="ignore"), log_scale, exog)
    p = m.predict(fut)
    inv = np.expm1 if log_scale else (lambda a: a)
    return pd.DataFrame({"ds": fut["ds"].to_numpy(), "y_hat": inv(p["yhat"].to_numpy()),
                         "lo80": inv(p["yhat_lower"].to_numpy()) if "yhat_lower" in p else np.nan,
                         "hi80": inv(p["yhat_upper"].to_numpy()) if "yhat_upper" in p else np.nan})


def tune_prophet(df, exog: bool, grid=None, out_dir=None) -> dict:
    """Fit on Train, score MAE on validation Jan-Sep 2025 (Prophet uses no lagged y, so one
    prediction over the window equals predicting every validation origin)."""
    grid = grid or {"cps": [0.01, 0.05, 0.2], "mode": ["additive", "multiplicative"], "log_scale": [True, False]}
    train = df[df["ds"] < VAL_START]
    val = df[(df["ds"] >= VAL_START) & (df["ds"] < VAL_TUNE_END)]
    res = []
    for cps, mode, lg in itertools.product(grid["cps"], grid["mode"], grid["log_scale"]):
        m, secs = fit_prophet(train, exog, cps, mode, lg, uncertainty_samples=0)
        p = prophet_predict(m, val, exog, lg)
        mae = float(np.abs(val["y"].to_numpy() - np.clip(p["y_hat"].to_numpy(), 0, None)).mean())
        res.append({"cps": cps, "mode": mode, "log_scale": lg, "val_mae": mae, "fit_seconds": secs})
        log.info("Prophet exog=%s %s", exog, res[-1])
    best = min(res, key=lambda r: r["val_mae"])
    save_json(f"prophet_{'exog' if exog else 'noexog'}_tuning.json", {"results": res, "best": best}, out_dir)
    return best


def run_prophet(df, exog: bool, origins=None, params=None, out_dir=None, grid=None) -> Path:
    params = params or tune_prophet(df, exog, grid=grid, out_dir=out_dir)
    origins = get_origins("all") if origins is None else pd.DatetimeIndex(origins)
    frames = []
    for cut in sorted({fit_cutoff(o) for o in origins}):
        m, secs = fit_prophet(df[df["ds"] < cut], exog, params["cps"], params["mode"], params["log_scale"])
        os_ = [o for o in origins if fit_cutoff(o) == cut]
        span = future_rows(df, min(os_), max(os_) + pd.Timedelta(hours=HORIZON - 1))
        p = prophet_predict(m, span, exog, params["log_scale"]).set_index("ds")
        for o in os_:
            w = p.loc[o: o + pd.Timedelta(hours=HORIZON - 1)]
            frames.append(frame(o, w["y_hat"], w["lo80"], w["hi80"], model="Prophet", exog=exog, secs=secs))
    return write(pd.concat(frames, ignore_index=True), out_dir)


# ------------------------------------------------------------------------ main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", choices=["mstl", "prophet"], default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    set_seed(SEED)
    df = load_data(smoke=a.smoke)
    if a.smoke:
        out = Path(os.environ.get("TMPDIR", "/tmp")) / "devansh_smoke"
        origins = pd.DatetimeIndex([get_origins("fall")[0], get_origins("test")[0], get_origins("test")[-1]])
        if a.only in (None, "mstl"):
            print(run_mstl(df, origins, out_dir=out,
                           tune_kw={"grid": {"window_weeks": [4], "log_scale": [False, True]},
                                    "origins": val_origins(step=13)}))
        if a.only in (None, "prophet"):
            g = {"cps": [0.05], "mode": ["additive"], "log_scale": [True]}
            for ex in (False, True):
                print(run_prophet(df, ex, origins, out_dir=out, grid=g))
        return
    if a.only in (None, "mstl"):
        print(run_mstl(df))
    if a.only in (None, "prophet"):
        for ex in (False, True):
            print(run_prophet(df, ex))


if __name__ == "__main__":
    main()
