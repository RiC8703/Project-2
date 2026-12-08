"""Inference seconds per origin for Devansh's models -> results/timings/{model}__{exog|noexog}.json.

Inference = producing one 168-h forecast at one origin from an already fitted model (for MSTL,
which refits at every origin, it is refit + forecast). Measured as the mean over 5 test origins
with the selected hyperparameters (results/tuning/*.json).
Run: python -m src.devansh_timings [--only stat|lgbm|xgb|arima]   (run xgb in its own process)
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time

import pandas as pd

from src.evaluate import ROOT, TEST_START, get_origins
from src.models_stat import TUNING_DIR, load_data

OUT = ROOT / "results" / "timings"
ORIGINS = get_origins("test")[:5]


def hardware() -> str:
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except Exception:
        chip = platform.processor()
    return f"CPU only, {chip or 'Apple Silicon ' + platform.machine()} Mac laptop, single process"


def save(model: str, exog: bool, secs: float) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{model}__{'exog' if exog else 'noexog'}.json"
    p.write_text(json.dumps({"inference_s_per_origin": round(secs, 4), "hardware": hardware(),
                             "n_origins_timed": len(ORIGINS)}, indent=2))
    print(p.name, round(secs, 4))


def tun(name):
    return json.loads((TUNING_DIR / name).read_text())


def stat(df):
    from src import models_stat as S
    b = tun("mstl_tuning.json")["best"]
    t0 = time.perf_counter()
    for o in ORIGINS:
        S.mstl_forecasts(df, [o], b["window_weeks"], b["log_scale"])
    save("MSTL_AutoETS", False, (time.perf_counter() - t0) / len(ORIGINS))
    for ex in (False, True):
        b = tun(f"prophet_{'exog' if ex else 'noexog'}_tuning.json")["best"]
        m, _ = S.fit_prophet(df[df["ds"] < TEST_START], ex, b["cps"], b["mode"], b["log_scale"])
        t0 = time.perf_counter()
        for o in ORIGINS:
            S.prophet_predict(m, S.future_rows(df, o, o + pd.Timedelta(hours=167)), ex, b["log_scale"])
        save("Prophet", ex, (time.perf_counter() - t0) / len(ORIGINS))


def boost(df, engine):
    from src import models_lgbm as L
    d = L.add_level(df)
    for ex in (False, True):
        o = tun(f"lgbm_{'exog' if ex else 'noexog'}_optuna.json")
        params = L.XGB_PARAMS if engine == "xgb" else o["best_params"]
        mlf, _ = L.fit(d, TEST_START, ex, o["variant"], params, engine)
        t0 = time.perf_counter()
        for org in ORIGINS:
            L.predict(mlf, d, [org], ex, o["variant"])
        save("XGBoost" if engine == "xgb" else "LightGBM", ex, (time.perf_counter() - t0) / len(ORIGINS))
        if engine == "lgbm" and ex:
            for sub in ("weather", "events"):
                mlf, _ = L.fit(d, TEST_START, sub, o["variant"], params)
                t0 = time.perf_counter()
                for org in ORIGINS:
                    L.predict(mlf, d, [org], sub, o["variant"])
                save(f"LightGBM_{sub}only", True, (time.perf_counter() - t0) / len(ORIGINS))
            dr = L.add_redsox(d)
            mlf, _ = L.fit(dr, TEST_START, "redsox", o["variant"], params)
            t0 = time.perf_counter()
            for org in ORIGINS:
                L.predict(mlf, dr, [org], "redsox", o["variant"])
            save("LightGBM_redsox", True, (time.perf_counter() - t0) / len(ORIGINS))


def arima(df):
    from src import models_arima as A
    for ex in (False, True):
        b = tun(f"arima_{'exog' if ex else 'noexog'}_selection.json")["best"]
        spec = A.Spec(b["family"], b["k24"], b["k168"], b["p"], b["q"], b["log_scale"], ex)
        r, _ = A.fit_spec(df, TEST_START, spec)
        t0 = time.perf_counter()
        A.forecast_spec(r, df, list(ORIGINS), spec, 0.0, A.model_name(spec))
        save(A.model_name(spec), ex, (time.perf_counter() - t0) / len(ORIGINS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["stat", "lgbm", "xgb", "arima"], required=True)
    a = ap.parse_args()
    df = load_data()
    {"stat": stat, "lgbm": lambda d: boost(d, "lgbm"), "xgb": lambda d: boost(d, "xgb"), "arima": arima}[a.only](df)
