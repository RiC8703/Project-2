"""Shared evaluation contract for IE7275 Project 2 (Plan §2). FROZEN once announced.

Import from here; never retype split dates or the seed.

Forecast convention (every model):
    * An origin is a Monday 00:00 (tz-naive America/New_York local time).
    * The model may use observations with ds < origin only.
    * It forecasts h = 1..168 with ds = origin + (h - 1) hours, i.e. the week
      Monday 00:00 .. Sunday 23:00 that starts at the origin.
    * Forecasts are in raw trip counts (back-transform log1p models with expm1).

File: results/forecasts/{model}__{exog|noexog}.parquet with exactly the columns
    origin, ds, h, y_hat, lo80, hi80, model, exog, fit_seconds
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SEED = 42

TRAIN_START, TRAIN_END = pd.Timestamp("2022-01-01 00:00"), pd.Timestamp("2024-12-31 23:00")
VAL_START, VAL_END = pd.Timestamp("2025-01-01 00:00"), pd.Timestamp("2025-12-31 23:00")
TEST_START, TEST_END = pd.Timestamp("2026-01-01 00:00"), pd.Timestamp("2026-09-30 23:00")
FALL_START, FALL_END = pd.Timestamp("2025-10-01 00:00"), pd.Timestamp("2025-12-31 23:00")

HORIZON = 168
SEASON = 168  # MASE scaling: 168 h seasonal naive, in-sample on train
BUCKETS = {"h=1": (1, 1), "h=1-24": (1, 24), "h=1-168": (1, 168)}
METRICS = ["MAE", "RMSE", "sMAPE", "MASE", "coverage80"]

COLUMNS = ["origin", "ds", "h", "y_hat", "lo80", "hi80", "model", "exog", "fit_seconds"]

ROOT = Path(__file__).resolve().parents[1]
HOURLY = ROOT / "data" / "processed" / "hourly.parquet"
FORECAST_DIR = ROOT / "results" / "forecasts"


def set_seed(seed: int = SEED) -> None:
    """Seed python, numpy and (if installed) torch."""
    import os
    import random

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def split_of(ds: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Label each timestamp train / val / test (or '' outside the study range)."""
    ds = pd.DatetimeIndex(ds)
    return np.select([(ds >= TRAIN_START) & (ds <= TRAIN_END),
                      (ds >= VAL_START) & (ds <= VAL_END),
                      (ds >= TEST_START) & (ds <= TEST_END)], ["train", "val", "test"], "")


# ------------------------------------------------------------------- origins
def _mondays(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(start.normalize(), end.normalize(), freq="W-MON")


def get_origins(kind: str = "test") -> pd.DatetimeIndex:
    """Forecast origins (Monday 00:00).

    kind = "test": the 39 Mondays in 2026-01-01..2026-09-30 (the last origin,
                   2026-09-28, is scored only up to TEST_END).
           "fall": the 13 Mondays of Oct-Dec 2025 ("fall check", inside validation).
           "all" : both.
    """
    test = _mondays(TEST_START, TEST_END)
    fall = _mondays(FALL_START, FALL_END)
    out = {"test": test, "fall": fall, "all": fall.append(test)}[kind]
    return pd.DatetimeIndex(out, name="origin")


def period_of(origin: pd.Series) -> np.ndarray:
    o = pd.DatetimeIndex(origin)
    return np.where(o >= TEST_START, "test", np.where((o >= FALL_START) & (o <= FALL_END), "fall", "other"))


# ---------------------------------------------------------------- validation
def validate_forecast_df(df: pd.DataFrame, origins: Iterable | None = None) -> pd.DataFrame:
    """Enforce the forecast schema. Returns a cleaned copy (column order fixed);
    raises ValueError naming every problem found."""
    errs: list[str] = []
    cols = list(df.columns)
    if set(cols) != set(COLUMNS):
        raise ValueError(f"columns must be exactly {COLUMNS}; missing {sorted(set(COLUMNS) - set(cols))}, "
                         f"extra {sorted(set(cols) - set(COLUMNS))}")
    df = df[COLUMNS].copy()

    for c in ("origin", "ds"):
        if not pd.api.types.is_datetime64_any_dtype(df[c]):
            errs.append(f"{c} must be datetime64")
        elif getattr(df[c].dt, "tz", None) is not None:
            errs.append(f"{c} must be tz-naive (America/New_York local)")
    if not pd.api.types.is_integer_dtype(df["h"]):
        errs.append("h must be int")
    for c in ("y_hat", "lo80", "hi80", "fit_seconds"):
        if not pd.api.types.is_float_dtype(df[c]):
            errs.append(f"{c} must be float")
    if not pd.api.types.is_bool_dtype(df["exog"]):
        errs.append("exog must be bool")
    if not (pd.api.types.is_object_dtype(df["model"]) or pd.api.types.is_string_dtype(df["model"])):
        errs.append("model must be str")
    if errs:
        raise ValueError("; ".join(errs))

    if df[["origin", "ds", "h", "y_hat", "model", "exog", "fit_seconds"]].isna().any().any():
        errs.append("NaN in origin/ds/h/y_hat/model/exog/fit_seconds (only lo80/hi80 may be NaN)")
    if not np.isfinite(df["y_hat"]).all():
        errs.append("y_hat has inf")
    if df["model"].nunique() != 1 or df["exog"].nunique() != 1:
        errs.append("one file = one model and one exog value")
    if not df["h"].between(1, HORIZON).all():
        errs.append("h outside 1..168")
    if (df["ds"] != df["origin"] + pd.to_timedelta(df["h"] - 1, unit="h")).any():
        errs.append("ds must equal origin + (h-1) hours")
    if df.duplicated(["origin", "h"]).any():
        errs.append("duplicate (origin, h) rows")
    per_origin = df.groupby("origin")["h"].nunique()
    if (per_origin != HORIZON).any():
        errs.append(f"origins without all 168 horizons: {list(per_origin[per_origin != HORIZON].index[:5])}")
    if (df["origin"].dt.dayofweek != 0).any() or (df["origin"].dt.hour != 0).any():
        errs.append("origins must be Monday 00:00")
    allowed = set(get_origins("all")) if origins is None else set(pd.DatetimeIndex(origins))
    bad = sorted(set(df["origin"]) - allowed)
    if bad:
        errs.append(f"origins not in get_origins(): {bad[:5]}")
    both = df["lo80"].notna() & df["hi80"].notna()
    if (df.loc[both, "lo80"] > df.loc[both, "hi80"]).any():
        errs.append("lo80 > hi80")
    if (df["lo80"].isna() != df["hi80"].isna()).any():
        errs.append("lo80 and hi80 must be NaN together")
    if errs:
        raise ValueError("; ".join(errs))
    return df.sort_values(["origin", "h"]).reset_index(drop=True)


# -------------------------------------------------------------------- scoring
def load_actuals(path: Path = HOURLY) -> pd.DataFrame:
    """ds, y (raw, never imputed) from hourly.parquet."""
    return pd.read_parquet(path, columns=["ds", "y"])


def mase_scale(actual_df: pd.DataFrame) -> float:
    """In-sample MAE of the 168 h seasonal naive on the training split."""
    a = actual_df.set_index("ds")["y"].sort_index()
    tr = a[(a.index >= TRAIN_START) & (a.index <= TRAIN_END)]
    return float((tr - tr.shift(SEASON)).abs().mean())


def _metrics(g: pd.DataFrame, scale: float) -> pd.Series:
    y, f = g["y"].to_numpy(float), g["y_hat"].to_numpy(float)
    e = y - f
    den = np.abs(y) + np.abs(f)
    nz = den > 0  # sMAPE: hours where both actual and forecast are 0 are excluded
    has_pi = g["lo80"].notna().to_numpy()
    cov = float(((y >= g["lo80"]) & (y <= g["hi80"]))[has_pi].mean()) if has_pi.any() else np.nan
    return pd.Series({"MAE": np.abs(e).mean(),
                      "RMSE": np.sqrt((e ** 2).mean()),
                      "sMAPE": 100 * (2 * np.abs(e[nz]) / den[nz]).mean() if nz.any() else np.nan,
                      "MASE": np.abs(e).mean() / scale,
                      "coverage80": cov,
                      "n": len(g)})


def _join(forecast_df: pd.DataFrame, actual_df: pd.DataFrame) -> pd.DataFrame:
    f = validate_forecast_df(forecast_df)
    a = actual_df[["ds", "y"]]
    j = f.merge(a, on="ds", how="left")
    # test origins are scored only inside the test period (last origin is partial)
    j = j[~((period_of(j["origin"]) == "test") & (j["ds"] > TEST_END))]
    if j["y"].isna().any():
        raise ValueError(f"no actual y for {j['y'].isna().sum()} forecast hours")
    j["period"] = period_of(j["origin"])
    return j


def score(forecast_df: pd.DataFrame, actual_df: pd.DataFrame, scale: float | None = None) -> pd.DataFrame:
    """Per-origin metrics for each horizon bucket.

    Returns one row per (model, exog, period, origin, bucket) with
    MAE, RMSE, sMAPE (%), MASE, coverage80, n.
    """
    scale = mase_scale(actual_df) if scale is None else scale
    j = _join(forecast_df, actual_df)
    out = []
    for b, (lo, hi) in BUCKETS.items():
        s = j[j["h"].between(lo, hi)]
        m = s.groupby(["model", "exog", "period", "origin"]).apply(_metrics, scale=scale, include_groups=False)
        out.append(m.reset_index().assign(bucket=b))
    res = pd.concat(out, ignore_index=True)
    return res[["model", "exog", "period", "origin", "bucket"] + METRICS + ["n"]]


def horizon_curve(forecast_df: pd.DataFrame, actual_df: pd.DataFrame, period: str = "test") -> pd.DataFrame:
    """MAE by h (1..168), averaged over origins, for the RQ3 horizon plot."""
    j = _join(forecast_df, actual_df)
    j = j[j["period"] == period]
    j["ae"] = (j["y"] - j["y_hat"]).abs()
    return j.groupby(["model", "exog", "h"], as_index=False)["ae"].mean().rename(columns={"ae": "MAE"})


def metric_table(files: Iterable[str | Path], period: str = "test",
                 actual_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Mean and std over origins of every metric, per model x exog x bucket.

    Returns a wide table indexed by (model, exog) with columns
    (bucket, metric, mean|std). Use format_table() for 'mean ± std' strings.
    """
    actual_df = load_actuals() if actual_df is None else actual_df
    scale = mase_scale(actual_df)
    per_origin = pd.concat([score(pd.read_parquet(f), actual_df, scale) for f in files], ignore_index=True)
    per_origin = per_origin[per_origin["period"] == period]
    agg = per_origin.groupby(["model", "exog", "bucket"])[METRICS].agg(["mean", "std"])
    wide = agg.unstack("bucket")  # columns: (metric, stat, bucket)
    wide = wide.reorder_levels([2, 0, 1], axis=1)
    order = [(b, m, s) for b in BUCKETS for m in METRICS for s in ("mean", "std")]
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(order, names=["bucket", "metric", "stat"]))
    wide["n_origins"] = per_origin.groupby(["model", "exog"])["origin"].nunique()
    return wide.sort_values(("h=1-168", "MASE", "mean"))


def format_table(wide: pd.DataFrame, metrics: Iterable[str] = ("MAE", "RMSE", "sMAPE", "MASE"),
                 digits: int = 2) -> pd.DataFrame:
    """'mean ± std' strings, columns (bucket, metric)."""
    out = {}
    for b in BUCKETS:
        for m in metrics:
            mu, sd = wide[(b, m, "mean")], wide[(b, m, "std")]
            out[(b, m)] = [f"{x:.{digits}f} ± {y:.{digits}f}" if pd.notna(x) else "" for x, y in zip(mu, sd)]
    return pd.DataFrame(out, index=wide.index)


def forecast_path(model: str, exog: bool) -> Path:
    return FORECAST_DIR / f"{model}__{'exog' if exog else 'noexog'}.parquet"


def save_forecast(df: pd.DataFrame) -> Path:
    """Validate and write to results/forecasts/{model}__{exog|noexog}.parquet."""
    df = validate_forecast_df(df)
    path = forecast_path(df["model"].iloc[0], bool(df["exog"].iloc[0]))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path
