"""HAG-20 (STRETCH): LightGBM exog on forecast weather instead of observed (oracle) weather.

Same variant and hyperparameters as the tuned LightGBM__exog (results/tuning/lgbm_exog_optuna.json),
no re-tuning. Training uses OBSERVED weather, as in LightGBM__exog (forecast archives with all
variables start only in 2024, so training on forecasts would leave about one year). At each origin
the 168 forecast-week weather values are replaced by the archived forecast issued before the origin
(data/processed/weather_forecast_hourly.parquet, HAG-19); history before the origin keeps observed weather.
Derived columns are recomputed: is_raining = precipitation > 0.2, snow_48h = 48-h snowfall sum over
observed history + forecast hours. Missing forecast hours (13 h of cloud_cover at 2026-04-13) are
forward-filled from the last known value, starting from the observation at origin - 1 h.
80% intervals: validation (Jan-Sep 2025) residual quantiles per 24-h block, computed with forecast
weather too, so they reflect the extra weather error.

Run:  python -m src.models_lgbm_fcst
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

import random

from src.evaluate import HORIZON, SEED, VAL_START, get_origins
from src.models_lgbm import CONTEXT, _series, add_level, feature_cols, fit, residual_quantiles
from src.models_stat import TUNING_DIR, fit_cutoff, frame, future_rows, load_data, val_origins, write

log = logging.getLogger("models_lgbm_fcst")
FC_FILE = "data/processed/weather_forecast_hourly.parquet"
RENAME = {"temperature_2m": "temp", "apparent_temperature": "temp_apparent", "precipitation": "precipitation",
          "rain": "rain", "snowfall": "snowfall", "wind_speed_10m": "wind_speed",
          "relative_humidity_2m": "humidity", "cloud_cover": "cloud_cover"}
RAW = list(RENAME.values())


def load_fc(root) -> pd.DataFrame:
    fc = pd.read_parquet(root / FC_FILE)
    assert (fc["issue_time"] <= fc["origin"] - pd.Timedelta(hours=1)).all(), "forecast issued after origin"
    return fc.rename(columns=RENAME)[["origin", "ds"] + RAW]


def swap_weather(f: pd.DataFrame, df: pd.DataFrame, fc: pd.DataFrame, o: pd.Timestamp) -> tuple[pd.DataFrame, int]:
    """Replace forecast-week weather in future frame f with the forecast issued before origin o."""
    w = fc[fc["origin"] == o].set_index("ds").reindex(pd.DatetimeIndex(f["ds"]))[RAW]
    hist = df[df["ds"] < o].set_index("ds")[RAW]
    n_fill = int(w.isna().sum().sum())
    w = pd.concat([hist.iloc[-1:], w]).ffill().iloc[1:]  # gap fill starts from the observation at o-1h
    f = f.copy()
    for c in RAW:
        f[c] = w[c].to_numpy()
    f["is_raining"] = (f["precipitation"] > 0.2).astype(np.int8)
    snow = pd.concat([hist["snowfall"].iloc[-47:], w["snowfall"]])
    f["snow_48h"] = snow.rolling(48, min_periods=1).sum().iloc[-len(f):].to_numpy()
    return f, n_fill


def predict_fc(mlf, df, fc, origins, variant) -> pd.DataFrame:
    cols = feature_cols(True)
    hist, fut, lvl, n_fill = [], [], {}, 0
    for o in origins:
        uid = str(o)
        h = df[(df["ds"] < o) & (df["ds"] >= o - pd.Timedelta(hours=CONTEXT))]
        hist.append(_series(h, cols, variant, uid))
        f, k = swap_weather(future_rows(df, o, o + pd.Timedelta(hours=HORIZON - 1)), df, fc, o)
        n_fill += k
        f = f[["ds"] + cols]
        f.insert(0, "unique_id", uid)
        fut.append(f)
        lvl[uid] = float(df.loc[df["ds"] < o, "level"].iloc[-1]) if variant == "ratio365" else 1.0
    if n_fill:
        log.info("forward-filled %d missing forecast values", n_fill)
    p = mlf.predict(h=HORIZON, new_df=pd.concat(hist, ignore_index=True), X_df=pd.concat(fut, ignore_index=True))
    p["y_hat"] = p["lgbm"] * p["unique_id"].map(lvl)
    p["origin"] = pd.to_datetime(p["unique_id"])
    return p[["origin", "ds", "y_hat"]].sort_values(["origin", "ds"]).reset_index(drop=True)


def run(out_dir=None):
    from src.evaluate import ROOT
    df = add_level(load_data())
    fc = load_fc(ROOT)
    best = json.loads((TUNING_DIR / "lgbm_exog_optuna.json").read_text())
    v, params = best["variant"], best["best_params"]
    mlf, _ = fit(df, VAL_START, True, v, params)
    pval = predict_fc(mlf, df, fc, val_origins(), v).merge(df[["ds", "y"]], on="ds")
    pval["res"] = pval["y"] - pval["y_hat"]
    log.info("val MAE with forecast weather: %.2f (oracle tuned: %.2f)", pval["res"].abs().mean(), best["best_val_mae"])
    q = residual_quantiles(pval)
    origins = get_origins("all")
    frames = []
    for cut in sorted({fit_cutoff(o) for o in origins}):
        mlf, secs = fit(df, cut, True, v, params)
        os_ = [o for o in origins if fit_cutoff(o) == cut]
        for o, g in predict_fc(mlf, df, fc, os_, v).groupby("origin"):
            blk = np.arange(HORIZON) // 24
            yh = g["y_hat"].to_numpy()
            frames.append(frame(o, yh, yh + q[0.1].reindex(blk).to_numpy(), yh + q[0.9].reindex(blk).to_numpy(),
                                model="LightGBM_fcstweather", exog=True, secs=secs))
    return write(pd.concat(frames, ignore_index=True), out_dir)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # evaluate.set_seed imports torch, and torch + a LightGBM fit segfault in one process here;
    # LightGBM is seeded by random_state=SEED, numpy/random seeded directly.
    random.seed(SEED); np.random.seed(SEED)
    print(run())
