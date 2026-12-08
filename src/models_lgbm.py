"""Gradient boosting (Plan §5.3), owner Devansh: LightGBM through mlforecast, recursive 168-step.

Features: lags [1,2,3,24,48,168,336] and rolling mean/std 24/168 on y.shift(1) (same definition as
features.add_ml_features, computed recursively by mlforecast), calendar columns (noexog) plus
weather, holiday and academic columns (exog) passed as dynamic features.

Trend variants (Plan §5.3 / §9), chosen on validation:
    "trend"    : raw y, trend_days as a feature
    "diff168"  : y - y(t-168) (mlforecast Differences([168])), trend_days as a feature
    "ratio365" : y / trailing 365-day mean of y (level held at its origin value over the week)
Tuning: Optuna TPE (seed 42), 25 trials, on mean validation MAE over the Jan-Sep 2025 Mondays.
Fit protocol: same as models_stat (fit on ds < 2025-10-01 for fall origins, on Train+Val for test).
80% intervals: empirical 10/90% quantiles of validation residuals per 24-h horizon block.
SHAP: summary + dependence (temp, hour) and the share of mean |SHAP| from external features.

Run:   python -m src.models_lgbm            (real run)
       python -m src.models_lgbm --smoke    (synthetic y, 3 origins, tiny search, scratch output)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import features as F
from src.evaluate import FALL_START, HORIZON, ROOT, SEED, TEST_START, VAL_START, get_origins
from src.models_stat import (TUNING_DIR, CALENDAR_COLS, EVENT_COLS, EXTERNAL_COLS, WEATHER_COLS, fit_cutoff, frame, future_rows, load_data, save_json,
                             val_origins, write)

log = logging.getLogger("models_lgbm")
FIG_DIR = ROOT / "results" / "figures"
VARIANTS = ["trend", "diff168", "ratio365"]
LEVEL_WIN = 365 * 24
CONTEXT = 24 * 30  # history handed to predict per origin (>= 336 lags + 168 diff + 168 rolling)
DEFAULT_PARAMS = dict(num_leaves=63, learning_rate=0.05, min_child_samples=50, colsample_bytree=0.8,
                      n_estimators=600)


REDSOX_COLS = ["is_redsox_home", "is_redsox_game_window"]
FEATURE_SETS = {"weather": WEATHER_COLS, "events": EVENT_COLS,  # RQ1 ablation subsets
                "redsox": EXTERNAL_COLS + REDSOX_COLS}         # SHOULD sidecar (joined at load time)
REDSOX_CSV = ROOT / "data" / "raw" / "redsox_home.csv"


def add_redsox(df: pd.DataFrame) -> pd.DataFrame:
    """Join Red Sox home-game flags by ds (hourly.parquet stays frozen; this is load-time only).
    is_redsox_home: a home game that day. is_redsox_game_window: from 1 h before first pitch to 4 h after
    (start time from the CSV; if missing, 13:00 for day and 19:00 for night games)."""
    g = pd.read_csv(REDSOX_CSV, dtype={"start_local": str})
    g["date"] = pd.to_datetime(g["date"])
    start = pd.to_datetime(g["date"].dt.strftime("%Y-%m-%d") + " " + g["start_local"].fillna("").where(
        g["start_local"].fillna("").str.len() > 0, np.where(g["day_night"] == "D", "13:00", "19:00")))
    hours = set()
    for s0 in start:
        hours.update(pd.date_range(s0.floor("h") - pd.Timedelta(hours=1), s0.floor("h") + pd.Timedelta(hours=4), freq="h"))
    out = df.copy()
    out["is_redsox_home"] = out["ds"].dt.normalize().isin(set(g["date"])).astype(np.int8)
    out["is_redsox_game_window"] = out["ds"].isin(hours).astype(np.int8)
    return out


def feature_cols(exog) -> list[str]:
    """exog: False (calendar only), True (all external), or "weather" / "events" (ablation)."""
    if isinstance(exog, str):
        return CALENDAR_COLS + FEATURE_SETS[exog]
    return CALENDAR_COLS + (EXTERNAL_COLS if exog else [])


def add_level(df: pd.DataFrame) -> pd.DataFrame:
    """level = trailing 365-day mean of y_train, shifted 1 h (known at every hour)."""
    df = df.copy()
    df["level"] = df["y_train"].shift(1).rolling(LEVEL_WIN, min_periods=LEVEL_WIN // 2).mean()
    return df


def _series(df: pd.DataFrame, cols, variant: str, uid="bluebikes") -> pd.DataFrame:
    y = df["y_train"] / df["level"] if variant == "ratio365" else df["y_train"]
    out = df[["ds"] + cols].copy()
    out.insert(0, "unique_id", uid)
    out["y"] = y.to_numpy()
    return out.dropna(subset=["y"])


XGB_PARAMS = dict(max_depth=8, learning_rate=0.05, n_estimators=800, subsample=0.8, colsample_bytree=0.6,
                  min_child_weight=5, tree_method="hist")


def make_mlf(params: dict, variant: str, engine: str = "lgbm"):
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean, RollingStd
    from mlforecast.target_transforms import Differences

    rolls = [t(window_size=w) for w in F.ROLL_WINDOWS for t in (RollingMean, RollingStd)]
    nj = int(os.environ.get("DEVANSH_NJOBS", 0)) or None
    if engine == "xgb":  # robustness check (Plan §5.3 SHOULD): same features, fixed sensible params
        import xgboost as xgb
        model = xgb.XGBRegressor(random_state=SEED, n_jobs=nj, **params)
    else:
        import lightgbm as lgb
        model = lgb.LGBMRegressor(random_state=SEED, verbose=-1, n_jobs=nj, subsample=0.8, subsample_freq=1, **params)
    return MLForecast(models={"lgbm": model}, freq="h", lags=F.LAGS, lag_transforms={1: rolls},
                      target_transforms=[Differences([168])] if variant == "diff168" else None)


def fit(df: pd.DataFrame, cutoff: pd.Timestamp, exog: bool, variant: str, params: dict, engine: str = "lgbm"):
    cols = feature_cols(exog)
    train = _series(df[df["ds"] < cutoff], cols, variant)
    mlf = make_mlf(params, variant, engine)
    t0 = time.perf_counter()
    mlf.fit(train, static_features=[])
    return mlf, time.perf_counter() - t0


def predict(mlf, df: pd.DataFrame, origins, exog: bool, variant: str) -> pd.DataFrame:
    """All origins in one call: each origin is its own series (history < origin)."""
    cols = feature_cols(exog)
    hist, fut, lvl = [], [], {}
    for o in origins:
        uid = str(o)
        h = df[(df["ds"] < o) & (df["ds"] >= o - pd.Timedelta(hours=CONTEXT))]
        hist.append(_series(h, cols, variant, uid))
        f = future_rows(df, o, o + pd.Timedelta(hours=HORIZON - 1))
        if exog == "redsox":
            f = add_redsox(f)
        f = f[["ds"] + cols]
        f.insert(0, "unique_id", uid)
        fut.append(f)
        lvl[uid] = float(df.loc[df["ds"] < o, "level"].iloc[-1]) if variant == "ratio365" else 1.0
    p = mlf.predict(h=HORIZON, new_df=pd.concat(hist, ignore_index=True), X_df=pd.concat(fut, ignore_index=True))
    p["y_hat"] = p["lgbm"] * p["unique_id"].map(lvl)
    p["origin"] = pd.to_datetime(p["unique_id"])
    return p[["origin", "ds", "y_hat"]].sort_values(["origin", "ds"]).reset_index(drop=True)


def val_score(df, exog, variant, params, origins, engine="lgbm") -> tuple[float, pd.DataFrame]:
    mlf, _ = fit(df, VAL_START, exog, variant, params, engine)
    p = predict(mlf, df, origins, exog, variant).merge(df[["ds", "y"]], on="ds")
    p["res"] = p["y"] - p["y_hat"]
    return float(p["res"].abs().mean()), p


def choose_variant(df, exog, origins, params=None, out_dir=None) -> dict:
    res = {}
    for v in VARIANTS:
        mae, p = val_score(df, exog, v, params or DEFAULT_PARAMS, origins)
        res[v] = {"val_mae": mae, "val_bias": float(p["res"].mean())}  # bias = mean(y - y_hat)
        log.info("LightGBM exog=%s variant=%s %s", exog, v, res[v])
    best = min(res, key=lambda v: res[v]["val_mae"])
    save_json(f"lgbm_{'exog' if exog else 'noexog'}_trend_check.json", {"results": res, "best": best}, out_dir)
    return {"variant": best, "results": res}


def tune(df, exog, variant, origins, n_trials=25, out_dir=None) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = dict(
            num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
            colsample_bytree=trial.suggest_float("feature_fraction", 0.4, 1.0),
            n_estimators=trial.suggest_int("n_estimators", 200, 2000, log=True),
        )
        return val_score(df, exog, variant, params, origins)[0]

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.enqueue_trial({"num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 50,
                         "feature_fraction": 0.8, "n_estimators": 600})
    study.optimize(objective, n_trials=n_trials)
    bp = dict(study.best_params)
    bp["colsample_bytree"] = bp.pop("feature_fraction")
    save_json(f"lgbm_{'exog' if exog else 'noexog'}_optuna.json",
              {"variant": variant, "best_params": bp, "best_val_mae": study.best_value,
               "trials": [{"params": t.params, "val_mae": t.value} for t in study.trials]}, out_dir)
    return bp


def residual_quantiles(p: pd.DataFrame) -> pd.DataFrame:
    """10/90% residual quantiles per 24-h horizon block from validation forecasts."""
    p = p.copy()
    p["h"] = ((p["ds"] - p["origin"]) / pd.Timedelta(hours=1)).astype(int) + 1
    p["blk"] = (p["h"] - 1) // 24
    return p.groupby("blk")["res"].quantile([0.1, 0.9]).unstack()


def shap_report(mlf, df, exog: bool, variant: str, cutoff, fig_dir: Path, n: int = 5000) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    variant_cols = feature_cols(exog)
    X = mlf.preprocess(_series(df[df["ds"] < cutoff], variant_cols, variant), static_features=[])
    X = X.drop(columns=["unique_id", "ds", "y"]).sample(min(n, len(X)), random_state=SEED)
    model = mlf.models_["lgbm"]
    X = X[model.feature_name_]
    # exact TreeSHAP from LightGBM itself (last column = expected value)
    sv = model.predict(X, pred_contrib=True)[:, :-1]
    imp = pd.Series(np.abs(sv).mean(axis=0), index=X.columns).sort_values(ascending=False)
    ext = [c for c in X.columns if c in EXTERNAL_COLS]
    share = float(imp[ext].sum() / imp.sum())
    tag = "exog" if exog else "noexog"
    fig_dir.mkdir(parents=True, exist_ok=True)
    shap.summary_plot(sv, X, show=False, max_display=20)
    plt.tight_layout(); plt.savefig(fig_dir / f"lgbm_shap_summary_{tag}.png", dpi=150); plt.close("all")
    for c in ["temp", "hour"]:
        if c in X.columns:
            shap.dependence_plot(c, sv, X, show=False, interaction_index="auto")
            plt.tight_layout(); plt.savefig(fig_dir / f"lgbm_shap_dependence_{c}_{tag}.png", dpi=150)
            plt.close("all")
    out = {"external_share_mean_abs_shap": share, "external_cols": ext,
           "mean_abs_shap": imp.round(4).to_dict()}
    save_json(f"lgbm_shap_{tag}.json", out, fig_dir)
    return out


def run(df, exog: bool, origins=None, n_trials=25, tune_origins=None, out_dir=None, fig_dir=FIG_DIR,
        do_shap=True, variant=None, params=None, model_name="LightGBM", engine="lgbm") -> Path:
    df = add_level(df)
    tune_origins = val_origins() if tune_origins is None else tune_origins
    v = variant or choose_variant(df, exog, tune_origins, out_dir=out_dir)["variant"]
    if params is None:
        params = tune(df, exog, v, tune_origins, n_trials=n_trials, out_dir=out_dir) if n_trials else DEFAULT_PARAMS
    _, pval = val_score(df, exog, v, params, tune_origins, engine)
    q = residual_quantiles(pval)
    origins = get_origins("all") if origins is None else pd.DatetimeIndex(origins)
    frames = []
    for cut in sorted({fit_cutoff(o) for o in origins}):
        mlf, secs = fit(df, cut, exog, v, params, engine)
        os_ = [o for o in origins if fit_cutoff(o) == cut]
        p = predict(mlf, df, os_, exog, v)
        for o, g in p.groupby("origin"):
            blk = np.arange(HORIZON) // 24
            yh = g["y_hat"].to_numpy()
            frames.append(frame(o, yh, yh + q[0.1].reindex(blk).to_numpy(), yh + q[0.9].reindex(blk).to_numpy(),
                                model=model_name, exog=bool(exog), secs=secs))
        if do_shap and cut == max(fit_cutoff(o) for o in origins):  # SHAP on the final (test) model
            rep = shap_report(mlf, df, exog, v, cut, fig_dir)
            log.info("SHAP exog=%s external share=%.3f", exog, rep["external_share_mean_abs_shap"])
    return write(pd.concat(frames, ignore_index=True), out_dir)


def run_ablation(df, out_dir=None) -> list[Path]:
    """RQ1: weather-only and events-only exog, reusing the tuned full-exog variant and params
    (no re-tuning, so the only change is the feature set)."""
    best = json.loads((TUNING_DIR / "lgbm_exog_optuna.json").read_text())
    paths = []
    for subset in ("weather", "events"):
        paths.append(run(df, subset, do_shap=False, variant=best["variant"], params=best["best_params"],
                         model_name=f"LightGBM_{subset}only", out_dir=out_dir))
        log.info("ablation %s -> %s", subset, paths[-1])
    return paths


def run_redsox(df, out_dir=None) -> Path:
    """LightGBM__exog + Red Sox flags, same variant and params as the tuned full-exog model."""
    best = json.loads((TUNING_DIR / "lgbm_exog_optuna.json").read_text())
    return run(add_redsox(df), "redsox", do_shap=False, variant=best["variant"], params=best["best_params"],
               model_name="LightGBM_redsox", out_dir=out_dir)


def run_xgb(df, out_dir=None) -> list[Path]:
    """XGBoost robustness row: same features and trend variant as the tuned LightGBM, fixed params."""
    paths = []
    for ex in (False, True):
        v = json.loads((TUNING_DIR / f"lgbm_{'exog' if ex else 'noexog'}_optuna.json").read_text())["variant"]
        paths.append(run(df, ex, do_shap=False, variant=v, params=XGB_PARAMS, model_name="XGBoost", engine="xgb",
                         out_dir=out_dir))
    return paths


def check_lag_parity(df: pd.DataFrame) -> None:
    """mlforecast lag/rolling features equal features.add_ml_features (no leakage, same definition)."""
    d = add_level(df.iloc[: 24 * 60])
    mlf = make_mlf(DEFAULT_PARAMS, "trend")
    X = mlf.preprocess(_series(d, [], "trend"), static_features=[]).set_index("ds")
    ref = F.add_ml_features(d.rename(columns={"y": "_y", "y_train": "y"})[["ds", "y"]]).set_index("ds").loc[X.index]
    pairs = {f"lag{L}": f"lag_{L}" for L in F.LAGS}
    for w in F.ROLL_WINDOWS:
        pairs[f"rolling_mean_lag1_window_size{w}"] = f"roll_mean_{w}"
        pairs[f"rolling_std_lag1_window_size{w}"] = f"roll_std_{w}"
    for a, b in pairs.items():
        assert np.allclose(X[a].to_numpy(), ref[b].to_numpy(), rtol=1e-6, atol=1e-6), (a, b)
    log.info("lag/rolling parity with features.add_ml_features: OK (%d features)", len(pairs))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--redsox", action="store_true", help="Red Sox sidecar variant")
    ap.add_argument("--xgb", action="store_true", help="XGBoost robustness check")
    ap.add_argument("--ablation", action="store_true", help="RQ1 weather-only / events-only runs")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # No evaluate.set_seed here: it imports torch, and torch's OpenMP + a LightGBM or XGBoost fit segfault
    # in one process. The models are seeded by random_state=SEED; random/numpy are seeded directly.
    random.seed(SEED)
    np.random.seed(SEED)
    df = load_data(smoke=a.smoke)
    if a.xgb:
        print(run_xgb(df))
        return
    check_lag_parity(df)
    if a.redsox:
        print(run_redsox(df))
        return
    if a.ablation:
        print(run_ablation(df))
        return
    if a.smoke:
        out = Path(os.environ.get("TMPDIR", "/tmp")) / "devansh_smoke"
        origins = pd.DatetimeIndex([get_origins("fall")[0], get_origins("test")[0], get_origins("test")[-1]])
        for ex in (False, True):
            print(run(df, ex, origins, n_trials=2, tune_origins=val_origins(step=13), out_dir=out, fig_dir=out))
        return
    for ex in (False, True):
        print(run(df, ex, n_trials=a.trials))


if __name__ == "__main__":
    main()
