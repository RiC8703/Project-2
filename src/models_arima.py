"""ARIMA with Fourier terms + exogenous inputs (Plan §5.2 SHOULD), owner Devansh.

A seasonal ARIMA with period 168 is too slow on 35k hours, so seasonality is modelled with
Fourier terms (K24 in 4..6 for the daily cycle, K168 in 3..5 for the weekly cycle) and the errors
follow an ARMA(p, q) (d = 0, as the EDA's ADF/KPSS found). statsmodels SARIMAX, fitted on the last
52 weeks before the cutoff.

Note on D = 1 at lag 168 (EDA): seasonal differencing at 168 removes every Fourier term with a
period that divides 168 (both 24 and 168), so it cannot be combined with Fourier terms. It is
fitted as a separate family, "sdiff168": (y - y[t-168]) ~ ARMA(p, q) + differenced exog.
Selection: K and order by AICc on the 2024 fit (within a family); family and scale (log vs raw)
by validation MAE on Jan-Sep 2025, because AICc is not comparable across them.

Fit protocol (like Prophet): parameters estimated once per period (ds < 2025-10-01 for fall
origins, ds < 2026-01-01 for test); at each origin the fitted model is re-filtered on the 52 weeks
before the origin (res.apply, no re-estimation) and forecasts 168 h.

Run:   python -m src.models_arima [--smoke]
"""
from __future__ import annotations

import argparse
import itertools
import logging
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import FALL_START, HORIZON, SEED, TEST_START, VAL_START, get_origins, set_seed
from src.models_stat import (fit_cutoff, frame, future_rows, load_data, mae_on, save_json, val_origins, write)

log = logging.getLogger("models_arima")
WINDOW = 52 * 168
ARIMA_EXOG = ["temp", "temp_sq", "precipitation", "is_raining", "snowfall", "snow_48h", "wind_speed", "humidity",
              "is_holiday", "is_holiday_eve", "is_bridge_day", "n_schools_in_session", "is_move_in_week",
              "is_finals"]
T0 = pd.Timestamp("2022-01-01")


def design(df: pd.DataFrame, k24: int, k168: int, exog: bool) -> pd.DataFrame:
    t = ((df["ds"] - T0).dt.total_seconds() / 3600).to_numpy()
    cols = {}
    for period, K in ((24, k24), (168, k168)):
        for k in range(1, K + 1):
            cols[f"s{period}_{k}"] = np.sin(2 * np.pi * k * t / period)
            cols[f"c{period}_{k}"] = np.cos(2 * np.pi * k * t / period)
    X = pd.DataFrame(cols, index=df.index)
    X["trend_days"] = df["trend_days"].to_numpy() / 365.25
    if exog:
        X["temp_sq"] = (df["temp"].to_numpy() - 15) ** 2 / 100
        for c in ARIMA_EXOG:
            if c != "temp_sq":
                X[c] = df[c].to_numpy()
    return X


def _target(df, log_scale):
    y = df["y_train"].to_numpy(float)
    return np.log1p(y) if log_scale else y


class Spec:
    def __init__(self, family, k24, k168, p, q, log_scale, exog):
        self.family, self.k24, self.k168, self.p, self.q, self.log, self.exog = family, k24, k168, p, q, log_scale, exog

    def as_dict(self):
        return dict(family=self.family, k24=self.k24, k168=self.k168, p=self.p, q=self.q, log_scale=self.log,
                    exog=self.exog)

    # endog / exog for a contiguous frame `d` (sdiff: differenced at 168, first 168 rows dropped)
    def arrays(self, d: pd.DataFrame):
        y = _target(d, self.log)
        if self.family == "fourier":
            return y, design(d, self.k24, self.k168, self.exog).to_numpy(float)
        X = design(d, 0, 0, self.exog)
        X = X.drop(columns=["trend_days"])
        Xd = (X - X.shift(168)).to_numpy(float)[168:]
        return y[168:] - y[:-168], (Xd if Xd.shape[1] else None)


def fit_spec(df, cutoff, spec: Spec):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    d = df[df["ds"] < cutoff].iloc[-WINDOW - (168 if spec.family == "sdiff168" else 0):]
    y, X = spec.arrays(d)
    m = SARIMAX(y, exog=X, order=(spec.p, 0, spec.q), trend="c" if spec.family == "fourier" else "n")
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = m.fit(disp=False, maxiter=200)
    return res, time.perf_counter() - t0


def forecast_spec(res, df, origins, spec: Spec, secs: float, model_name: str) -> pd.DataFrame:
    frames = []
    for o in origins:
        hist = df[df["ds"] < o].iloc[-WINDOW - (168 if spec.family == "sdiff168" else 0):]
        fut = future_rows(df, o, o + pd.Timedelta(hours=HORIZON - 1))
        y, X = spec.arrays(hist)
        r = res.apply(y, exog=X)
        if spec.family == "fourier":
            Xf = design(fut, spec.k24, spec.k168, spec.exog).to_numpy(float)
            add = 0.0
        else:  # difference future exog against the week before; add back y[t-168]
            both = pd.concat([hist.iloc[-168:], fut], ignore_index=True)
            Xb = design(both, 0, 0, spec.exog).drop(columns=["trend_days"])
            Xf = (Xb - Xb.shift(168)).to_numpy(float)[168:] if Xb.shape[1] else None
            add = _target(hist.iloc[-168:], spec.log)
        fc = r.get_forecast(HORIZON, exog=Xf)
        mu = fc.predicted_mean + add
        ci = fc.conf_int(alpha=0.2)
        lo, hi = ci[:, 0] + add, ci[:, 1] + add
        inv = np.expm1 if spec.log else (lambda a: a)
        frames.append(frame(o, inv(mu), inv(lo), inv(hi), model=model_name, exog=spec.exog, secs=secs))
    return pd.concat(frames, ignore_index=True)


def select(df, exog: bool, grid: dict, origins, out_dir=None) -> Spec:
    """Within family: K (with p=2, q=0) then order, by AICc of the 2024 fit. Across family/scale: val MAE."""
    res_log, finalists = [], []
    for family, lg in itertools.product(grid["family"], grid["log_scale"]):
        Ks = list(itertools.product(grid["k24"], grid["k168"])) if family == "fourier" else [(0, 0)]
        best = None
        for k24, k168 in Ks:
            s = Spec(family, k24, k168, 2, 0, lg, exog)
            r, secs = fit_spec(df, VAL_START, s)
            res_log.append({**s.as_dict(), "aicc": float(r.aicc), "fit_seconds": secs})
            log.info("ARIMA %s", res_log[-1])
            if best is None or r.aicc < best[0]:
                best = (r.aicc, s)
        for p, q in grid["orders"]:
            s0 = best[1]
            s = Spec(family, s0.k24, s0.k168, p, q, lg, exog)
            if (p, q) == (2, 0):
                continue
            r, secs = fit_spec(df, VAL_START, s)
            res_log.append({**s.as_dict(), "aicc": float(r.aicc), "fit_seconds": secs})
            log.info("ARIMA %s", res_log[-1])
            if r.aicc < best[0]:
                best = (r.aicc, s)
        s = best[1]
        r, secs = fit_spec(df, VAL_START, s)
        mae = mae_on(df, forecast_spec(r, df, origins, s, secs, "ARIMA_Fourier"))
        finalists.append({**s.as_dict(), "aicc": float(best[0]), "val_mae": mae})
        log.info("ARIMA finalist %s", finalists[-1])
    win = min(finalists, key=lambda f: f["val_mae"])
    save_json(f"arima_{'exog' if exog else 'noexog'}_selection.json",
              {"aicc_grid": res_log, "finalists": finalists, "best": win}, out_dir)
    return Spec(win["family"], win["k24"], win["k168"], win["p"], win["q"], win["log_scale"], exog)


def model_name(spec: Spec) -> str:
    return "ARIMA_Fourier" if spec.family == "fourier" else "ARIMA_SDiff168"


def run(df, exog: bool, origins=None, grid=None, tune_origins=None, out_dir=None) -> Path:
    grid = grid or {"family": ["fourier", "sdiff168"], "log_scale": [True, False], "k24": [4, 5, 6],
                    "k168": [3, 4, 5], "orders": [(1, 0), (2, 0), (1, 1), (2, 1)]}
    tune_origins = val_origins(step=2) if tune_origins is None else tune_origins
    spec = select(df, exog, grid, tune_origins, out_dir)
    origins = get_origins("all") if origins is None else pd.DatetimeIndex(origins)
    frames = []
    for cut in sorted({fit_cutoff(o) for o in origins}):
        r, secs = fit_spec(df, cut, spec)
        frames.append(forecast_spec(r, df, [o for o in origins if fit_cutoff(o) == cut], spec, secs, model_name(spec)))
    return write(pd.concat(frames, ignore_index=True), out_dir)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exog", choices=["both", "exog", "noexog"], default="both")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    set_seed(SEED)
    df = load_data(smoke=a.smoke)
    flags = {"both": (False, True), "exog": (True,), "noexog": (False,)}[a.exog]
    if a.smoke:
        out = Path(os.environ.get("TMPDIR", "/tmp")) / "devansh_smoke"
        origins = pd.DatetimeIndex([get_origins("fall")[0], get_origins("test")[0], get_origins("test")[-1]])
        g = {"family": ["fourier", "sdiff168"], "log_scale": [True], "k24": [4], "k168": [3], "orders": [(1, 0)]}
        for ex in flags:
            print(run(df, ex, origins, grid=g, tune_origins=val_origins(step=13), out_dir=out))
        return
    for ex in flags:
        print(run(df, ex))


if __name__ == "__main__":
    main()
