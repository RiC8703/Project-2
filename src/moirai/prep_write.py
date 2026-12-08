"""Moirai zero-shot (HAG-22): data in/out on the main .venv. Pair: src/moirai/prep_write.py (this) + src/moirai/infer.py.
WHY TWO INTERPRETERS: uni2ts pins numpy~=1.26, which has no Python 3.13 build, so Moirai runs in .venv-moirai
(Python 3.11, requirements-moirai.txt). When this ran, pyarrow there did not import with numpy 1.26 (since fixed: pyarrow
pinned to 17.0.0), so the hand-off was .npz, and that is how the saved forecasts were made: prep writes $TMPDIR/moirai/in.npz, infer writes out_{variant}_{phase}.npz + meta.json,
write turns those into the schema parquet.
WEIGHTS: Salesforce/moirai-1.1-R-base (config.json + model.safetensors) in a local folder; MOIRAI_PATH points to it.
Commands, from the project root:
  .venv/bin/python src/moirai/prep_write.py prep
  # patch-size selection on the 39 Jan-Sep 2025 Mondays (picked 32; MAE noexog/exog 16: 381/369, 32: 115/119, 64: 119/130)
  for ps in 16 32 64; do MOIRAI_PATCH=$ps MOIRAI_PHASES=val MOIRAI_META=sel_$ps.json MOIRAI_PATH=<weights> HF_HUB_OFFLINE=1 .venv-moirai/bin/python src/moirai/infer.py; done
  MOIRAI_PATCH=32 MOIRAI_PATH=<weights> HF_HUB_OFFLINE=1 .venv-moirai/bin/python src/moirai/infer.py
  .venv/bin/python src/moirai/prep_write.py write   # -> results/forecasts/Moirai__{exog,noexog}.parquet + results/timings
"""
import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from src.evaluate import get_origins, validate_forecast_df

H, CTX = 168, 2048
WORK = Path(os.environ.get("TMPDIR", "/tmp")) / "moirai"; WORK.mkdir(exist_ok=True)
FUTR = ['temp', 'temp_apparent', 'precipitation', 'is_raining', 'snowfall', 'snow_48h', 'wind_speed', 'humidity',
        'cloud_cover', 'is_holiday', 'is_holiday_eve', 'is_bridge_day', 'n_schools_in_session', 'is_move_in_week',
        'is_finals', 'is_dst']
HARDWARE = "CPU only, Apple Silicon arm64 Mac laptop, single process"

def prep():
    raw = pd.read_parquet("data/processed/hourly.parquet")
    df = raw[["ds", "y", "y_train"] + FUTR].sort_values("ds").reset_index(drop=True)
    o_all = {k: pd.DatetimeIndex(get_origins(k)) for k in ("fall", "test")}
    need_end = max(o.max() for o in o_all.values()) + pd.Timedelta(hours=H - 1)
    if need_end > df.ds.max():   # last test origin runs past the data: pad (y NaN, covariates forward-filled), as in the notebook
        ext = pd.DataFrame({"ds": pd.date_range(df.ds.max() + pd.Timedelta("1h"), need_end, freq="h")})
        df = pd.concat([df, ext], ignore_index=True); df[FUTR] = df[FUTR].ffill()
    hr, dow = df.ds.dt.hour, df.ds.dt.dayofweek
    cov = np.column_stack([df[FUTR].astype(float).fillna(0.0).values,
                           np.sin(2*np.pi*hr/24), np.cos(2*np.pi*hr/24), np.sin(2*np.pi*dow/7), np.cos(2*np.pi*dow/7)])
    ds = df.ds.values; idx = {t: i for i, t in enumerate(pd.DatetimeIndex(ds))}
    out = {"y": df.y_train.astype("float32").values, "cov": cov.astype("float32")}
    o_all["val"] = pd.date_range("2025-01-06", "2025-09-29", freq="W-MON")   # Jan-Sep 2025 Mondays: patch-size selection only
    for k, o in o_all.items():
        out[f"pos_{k}"] = np.array([idx[t] for t in o]); out[f"origins_{k}"] = o.values.astype("int64")
    np.savez(WORK / "in.npz", **out)
    print("prep:", out["y"].shape, out["cov"].shape, {k: len(o) for k, o in o_all.items()})

def write():
    meta = json.loads((WORK / "meta.json").read_text())
    for variant in ("noexog", "exog"):
        parts = []
        for phase in ("fall", "test"):
            z = np.load(WORK / f"out_{variant}_{phase}.npz")   # q: [n_origins, H, 3] (0.1, 0.5, 0.9)
            q = np.clip(np.sort(z["q"], axis=-1), 0, None)
            for j, o in enumerate(pd.to_datetime(z["origins"])):
                parts.append(pd.DataFrame({"origin": o, "ds": o + pd.to_timedelta(np.arange(H), unit="h"),
                                           "h": np.arange(1, H + 1), "y_hat": q[j, :, 1], "lo80": q[j, :, 0], "hi80": q[j, :, 2]}))
        fc = pd.concat(parts, ignore_index=True)
        fc["model"], fc["exog"], fc["fit_seconds"] = "Moirai", variant == "exog", 0.0   # zero-shot: no training
        fc = fc[["origin", "ds", "h", "y_hat", "lo80", "hi80", "model", "exog", "fit_seconds"]]
        validate_forecast_df(fc)
        fc.to_parquet(f"results/forecasts/Moirai__{variant}.parquet", index=False)
        m = meta[variant]
        Path(f"results/timings/Moirai__{variant}.json").write_text(json.dumps({
            "inference_s_per_origin": m["infer_s_per_origin"], "hardware": HARDWARE, "fit_seconds_test_refit": 0.0,
            "n_seeds": 1, "note": f"zero-shot Salesforce/moirai-1.1-R-base, context {CTX} h, patch {meta['patch_size']}, "
            f"{meta['num_samples']} samples, quantiles from samples; load {meta['load_s']:.1f} s; covariates: {m['n_cov']}"}))
        print(f"Moirai__{variant}: {fc.origin.nunique()} origins, {len(fc)} rows")

{"prep": prep, "write": write}[sys.argv[1]]()
