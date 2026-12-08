"""Builds and executes notebooks/devansh_stat_ml.ipynb (final-notebook sections 7 and 8).

Run from the project root:  .venv/bin/python notebooks/build_devansh_stat_ml.py
"""
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "devansh_stat_ml.ipynb"
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# Statistical models and gradient boosting (Devansh)
Final-notebook sections **7 (Statistical)** and **8 (Gradient boosting + SHAP)**. Plan §5.2 and §5.3.

The code lives in `src/models_stat.py`, `src/models_arima.py` and `src/models_lgbm.py`. This notebook drives them and shows their results.
- `RUN_TRAINING = False` (the default) loads the cached forecasts (`results/forecasts/`), selection logs (`results/tuning/`) and figures (`results/figures/`). A top-to-bottom run takes under a minute.
- `RUN_TRAINING = True` retrains everything. Each model runs in its own Python process (`python -m src.models_...`), so a crash in one cannot take down the notebook. That takes about 1.5 h on a laptop CPU.

Protocol, shared by every model here:
- Train on `y_train` (outage hours imputed); score on raw `y` with the frozen `src/evaluate.py`.
- Tune on validation, January–September 2025, which keeps the October–December fall check out of tuning.
- Fit-once models use data before 2025-10-01 for the 13 fall-check origins and Train + Validation for the 39 test origins.
- Runs with external inputs use **observed** weather, so they are an oracle upper bound on the weather benefit."""),
code("""import json, os, subprocess, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import pandas as pd
from IPython.display import Image, Markdown, display
from src.evaluate import FORECAST_DIR, load_actuals, metric_table

RUN_TRAINING = False   # True: retrain every model (about 1.5 h, CPU)
TUNING = ROOT / "results" / "tuning"; FIGS = ROOT / "results" / "figures"
ACT = load_actuals()

def train(module, *args):
    \"\"\"Run one training module in a separate process (isolates native-library crashes).\"\"\"
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", module, *args], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-2000:]); assert r.returncode == 0, r.stderr[-3000:]

def tj(name):
    return json.loads((TUNING / name).read_text())

def scores(files, period="test"):
    w = metric_table([FORECAST_DIR / f for f in files], period=period, actual_df=ACT)
    cols = [(b, m, "mean") for b in ("h=1", "h=1-24", "h=1-168") for m in ("MAE", "MASE")]
    t = w[cols].round(3); t.columns = [f"{m} {b}" for b, m, _ in cols]
    return t

BARS = ["SeasonalNaive168__noexog.parquet", "WindowAverage4w__noexog.parquet"]"""),
md("""## 7 Statistical models
### 7.1 MSTL + AutoETS (no external inputs, refit at every origin)
MSTL takes out the 24-h and 168-h seasonal components, and AutoETS forecasts the remaining trend. The model is refit on a trailing window before each of the 52 origins. The window length and the scale (raw or log1p) were chosen on validation."""),
code("""if RUN_TRAINING:
    train("src.models_stat", "--only", "mstl")
m = tj("mstl_tuning.json")
display(pd.DataFrame(m["results"]).sort_values("val_mae").round(2)); print("chosen:", m["best"])"""),
md("""### 7.2 Prophet (with and without external inputs, fit once per period)
Yearly and weekly seasonality, plus separate daily seasonalities for weekdays and weekends. The version with external inputs adds the Massachusetts holidays (±1 day) and the weather and academic regressors. Grid from Plan §5.2: changepoint_prior_scale × seasonality_mode, plus log1p vs raw. Each grid point is fit on Train and scored on validation."""),
code("""if RUN_TRAINING:
    train("src.models_stat", "--only", "prophet")
for v in ("noexog", "exog"):
    p = tj(f"prophet_{v}_tuning.json")
    display(Markdown(f"**Prophet {v}**, chosen: `{p['best']}`"))
    display(pd.DataFrame(p["results"]).sort_values("val_mae").round(2).head(6))"""),
md("""### 7.3 ARIMA (Plan §5.2 SHOULD)
Differencing at lag 168 (D = 1) cancels every Fourier term whose period divides 168, so two families were compared on the last 52 weeks:
- *Fourier*: K24 4–6, K168 3–5, ARMA errors, d = 0.
- *SDiff168*: y − y[t−168] as ARMA plus the lag-168 differences of the external inputs.

AICc picks K and the order within a family; validation MAE picks the family and the scale. SDiff168 won both variants (files `ARIMA_SDiff168__*`). Fourier terms this small cannot express the different weekday and weekend daily shapes."""),
code("""if RUN_TRAINING:
    train("src.models_arima")
for v in ("noexog", "exog"):
    a = tj(f"arima_{v}_selection.json")
    display(Markdown(f"**ARIMA {v}** finalists (best AICc per family × scale)"))
    display(pd.DataFrame(a["finalists"]).round(2))"""),
md("### 7.4 Scores: statistical models against the baselines"),
code("""STAT = ["MSTL_AutoETS__noexog.parquet", "Prophet__noexog.parquet", "Prophet__exog.parquet",
        "ARIMA_SDiff168__noexog.parquet", "ARIMA_SDiff168__exog.parquet"]
display(Markdown("**Test (39 origins)**")); display(scores(STAT + BARS, "test"))
display(Markdown("**Fall check (13 origins)**")); display(scores(STAT + BARS, "fall"))"""),
md("""## 8 Gradient boosting and SHAP
### 8.1 LightGBM via mlforecast
Global recursive model (168 steps). Features:
- lags of 1, 2, 3, 24, 48, 168 and 336 h;
- rolling mean and std over 24 and 168 h on y shifted by one hour, asserted equal to `features.add_ml_features`;
- calendar columns;
- with external inputs, also weather, holiday and academic columns as dynamic features.

**Trend check:** three variants were compared on validation, and the ratio-to-365-day-level target was chosen for both versions.
- raw y with the trend feature;
- y − y[t−168];
- y divided by its trailing 365-day mean.

**Tuning:** 25 Optuna TPE trials (seed 42) on validation MAE. The 80% intervals come from validation residual quantiles, per 24-h horizon block."""),
code("""if RUN_TRAINING:
    train("src.models_lgbm", "--trials", "25")
for v in ("noexog", "exog"):
    t, o = tj(f"lgbm_{v}_trend_check.json"), tj(f"lgbm_{v}_optuna.json")
    display(Markdown(f"**LightGBM {v}**: trend check (val MAE, bias = mean(y − ŷ)); chosen `{t['best']}`; "
                     f"Optuna best val MAE {o['best_val_mae']:.1f} with `{o['best_params']}`"))
    display(pd.DataFrame(t["results"]).T.round(2))"""),
md("""### 8.2 SHAP (final model with external inputs)
Exact TreeSHAP from LightGBM (`pred_contrib`) on 5,000 training rows. The `shap` package only draws the plots: `shap.TreeExplainer` crashed in the sandboxed environment."""),
code("""s = json.loads((FIGS / "lgbm_shap_exog.json").read_text())
print(f"share of total mean |SHAP| from external features: {s['external_share_mean_abs_shap']:.1%}")
display(pd.Series(s["mean_abs_shap"]).head(12).rename("mean |SHAP|").to_frame())
for f in ["lgbm_shap_summary_exog.png", "lgbm_shap_dependence_temp_exog.png", "lgbm_shap_dependence_hour_exog.png"]:
    display(Image(filename=str(FIGS / f), width=620))"""),
md("""Lag features dominate, and external features carry only about 10% of mean |SHAP|. Recursive lags already hold the current weather. They cannot know next week's weather, which is where external inputs earn their gain (section 8.4)."""),
md("""### 8.3 XGBoost robustness check (Plan §5.3 SHOULD)
Same features and trend variant as LightGBM, with fixed settings. **It runs in a separate process on purpose.** XGBoost segfaults in a process that has already loaded torch's OpenMP (through `evaluate.set_seed`) or LightGBM's, so the notebook never imports it. `RUN_TRAINING=True` starts it with `subprocess`; otherwise the cached forecast files are used."""),
code("""if RUN_TRAINING:
    train("src.models_lgbm", "--xgb")
    train("src.models_lgbm", "--ablation")
GB = ["LightGBM__noexog.parquet", "LightGBM__exog.parquet", "XGBoost__noexog.parquet", "XGBoost__exog.parquet"]
display(Markdown("**Test (39 origins)**")); display(scores(GB + BARS, "test"))
display(Markdown("**Fall check (13 origins)**")); display(scores(GB + BARS, "fall"))"""),
md("""### 8.4 RQ1 ablation: which external inputs matter?
The same LightGBM variant and hyperparameters, refit three ways: weather columns only, event columns only (holiday + academic), and all external inputs plus Red Sox home-game flags (Plan §3.4 SHOULD). The Red Sox flags are `is_redsox_home` and `is_redsox_game_window`, which runs from 1 h before first pitch to 4 h after. They come from `data/raw/redsox_home.csv` (Baseball-Reference schedules, start times from the MLB Stats API) and are joined at load time, because `hourly.parquet` is frozen."""),
code("""ABL = ["LightGBM__noexog.parquet", "LightGBM_eventsonly__exog.parquet", "LightGBM_weatheronly__exog.parquet",
       "LightGBM__exog.parquet", "LightGBM_redsox__exog.parquet"]
display(Markdown("**Test**")); display(scores(ABL, "test"))
display(Markdown("**Fall check**")); display(scores(ABL, "fall"))"""),
md("""Weather accounts for almost all of the gain over the version without external inputs. Events add little alone but help on top of weather, most of all in the fall check (Thanksgiving, finals, move-out). The Red Sox flags do not help: the score is slightly worse than without them on both test and the fall check. About 81 home games a year shift traffic near Fenway, but that is a small share of system-wide demand. The weather inputs are observed values, so treat these gains as an upper bound."""),
code("""timings = {p.stem: json.loads(p.read_text())["inference_s_per_origin"]
           for p in sorted((ROOT / "results" / "timings").glob("*.json"))
           if p.stem.split("__")[0] in {"MSTL_AutoETS", "Prophet", "ARIMA_SDiff168", "LightGBM", "XGBoost",
                                         "LightGBM_weatheronly", "LightGBM_eventsonly", "LightGBM_redsox"}}
pd.Series(timings, name="inference seconds per origin (CPU)").to_frame()"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT / "notebooks")}}).execute()
nbf.write(nb, NB)
print("wrote", NB)
