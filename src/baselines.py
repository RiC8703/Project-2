"""Baselines (Plan §5.1): Naive, SeasonalNaive 24 h / 168 h, WindowAverage (same
hour-of-week, past 4 weeks). Inputs use observed y with ds < origin only.

Run: python -m src.baselines   -> results/forecasts/{model}__noexog.parquet + score summary
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from src.evaluate import HORIZON, format_table, get_origins, load_actuals, metric_table, save_forecast


def _forecast(y: pd.Series, origin: pd.Timestamp, kind: str) -> np.ndarray:
    h = np.arange(1, HORIZON + 1)
    ds = origin + pd.to_timedelta(h - 1, unit="h")
    hist = y[y.index < origin]
    if kind == "Naive":
        return np.full(HORIZON, hist.iloc[-1], dtype=float)
    if kind in ("SeasonalNaive24", "SeasonalNaive168"):
        m = 24 if kind.endswith("24") else 168
        lag = m * np.ceil(h / m).astype(int)  # repeat the last full season
        return hist.reindex(ds - pd.to_timedelta(lag, unit="h")).to_numpy(float)
    if kind == "WindowAverage4w":
        lags = [hist.reindex(ds - pd.Timedelta(hours=168 * k)).to_numpy(float) for k in range(1, 5)]
        return np.mean(lags, axis=0)
    raise ValueError(kind)


def run(kinds=("Naive", "SeasonalNaive24", "SeasonalNaive168", "WindowAverage4w")) -> list:
    act = load_actuals()
    y = act.set_index("ds")["y"].astype(float)
    paths = []
    for kind in kinds:
        t0 = time.perf_counter()
        rows = []
        for origin in get_origins("all"):
            yh = _forecast(y, origin, kind)
            h = np.arange(1, HORIZON + 1)
            rows.append(pd.DataFrame({"origin": origin, "ds": origin + pd.to_timedelta(h - 1, unit="h"), "h": h,
                                      "y_hat": yh, "lo80": np.nan, "hi80": np.nan}))
        df = pd.concat(rows, ignore_index=True)
        # per-origin compute time (refit at every origin): total / number of origins
        secs = (time.perf_counter() - t0) / df["origin"].nunique()
        df = df.assign(model=kind, exog=False, fit_seconds=float(secs))
        paths.append(save_forecast(df))
    return paths


if __name__ == "__main__":
    paths = run()
    for period in ("test", "fall"):
        print(f"\n=== {period} ===")
        print(format_table(metric_table(paths, period=period)).to_string())
