"""Builds the final deliverable IE7275_Project2_Bluebikes.ipynb in the project root
from the team's working notebooks. Rebuild whenever a source notebook changes:

    .venv/bin/python notebooks/build_final.py
    cd <root> && .venv/bin/jupyter nbconvert --to notebook --execute --inplace IE7275_Project2_Bluebikes.ipynb

Sections: 1 Setup · 2 Data acquisition · 3 Preprocessing · 4 EDA · 5 Evaluation framework · 6 Baselines ·
7 Statistical · 8 Gradient boosting + SHAP · 9 Deep learning · 10 Foundation models · 11 Results · 12 Conclusions
RUN_TRAINING = False (default) loads cached forecasts so the notebook runs end to end in minutes. All heavy
training runs in subprocesses (python -m src.<module>) so a native crash (XGBoost after torch) cannot kill the kernel.
"""
import re
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"
OUT = ROOT / "IE7275_Project2_Bluebikes.ipynb"
EDA_NB = NB / "rishi_eda.ipynb"
DEVANSH_NB = NB / "devansh_stat_ml.ipynb"
VENKAT_NB = NB / "venkat_dl_foundation.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731


def source_cells(path: Path) -> list:
    nb = nbf.read(path, 4)
    out = []
    for c in nb.cells:
        c = nbf.v4.new_code_cell(c.source) if c.cell_type == "code" else nbf.v4.new_markdown_cell(c.source)
        out.append(c)
    return out


def demote(src: str, levels: int = 1) -> str:
    return re.sub(r"(?m)^(#+) ", lambda m: "#" * (len(m.group(1)) + levels) + " ", src)


# ------------------------------------------------------------------ 1 Setup
md("# Forecasting Hourly Bluebikes Demand\n"
   "**IE7275 Group Project 2, Fall 2026.** Rishi Hirpara, Devansh Nayak, Venkatashivsai Muppidi.  \nRepository: https://github.com/RiC8703/Project-2\n\n"
   "System-wide hourly Bluebikes trips, January 2022 to September 2026. We compare baselines, statistical models, "
   "gradient boosting, deep learning and zero-shot foundation models on 39 weekly rolling origins in 2026 "
   "(plus 13 fall-check origins in Oct-Dec 2025), with and without external factors.\n\n"
   "**How to run.** `RUN_TRAINING = False` (default) loads cached data, forecasts and tuning results, so the notebook "
   "runs top to bottom in a few minutes. `RUN_TRAINING = True` re-downloads the data and retrains every model in "
   "separate processes (several hours on a laptop CPU; Moirai uses its own environment, see README).")
md("## 1 Setup")
code('''import json, os, subprocess, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT); sys.path.insert(0, str(ROOT))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
import numpy as np, pandas as pd
from IPython.display import Image, Markdown, display

RUN_TRAINING = False   # True: rebuild data and retrain every model (hours)

def run_module(module, *args):
    """Run python -m <module> in a separate process; native-library crashes cannot kill this kernel."""
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", module, *args], cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-3000:]); assert r.returncode == 0, r.stderr[-3000:]

from src.evaluate import SEED, TRAIN_START, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END
print("SEED", SEED, "| train", TRAIN_START.date(), "-", TRAIN_END.date(), "| val", VAL_START.date(), "-", VAL_END.date(),
      "| test", TEST_START.date(), "-", TEST_END.date())''')

# ------------------------------------------------------------------ 2-3 Data
md("## 2 Data acquisition\n"
   "`src/data.py` lists the public Bluebikes bucket (s3.amazonaws.com/hubway-data), downloads the 57 monthly trip files "
   "202201-202609 (newest first, retries, skipped if present), and harmonizes the old (to March 2023) and new (Lyft-style) "
   "layouts into one schema (started_at, ended_at, start_station_id, member_casual, rideable_type). Weather (Open-Meteo, "
   "Boston Logan), US/MA holidays and the academic calendar of four universities come from `src/features.py`.")
code('''if RUN_TRAINING:
    run_module("src.data")          # download -> harmonize -> aggregate -> merge
q = json.loads((ROOT / "data" / "processed" / "data_quality.json").read_text())
d = q["download"]
print(f"{d['n_files']} trip files, {d['raw_bytes']/1e9:.2f} GB compressed;",
      pd.Series(q["layouts"]).value_counts().to_dict(), "files per layout")''')

md("## 3 Preprocessing\n"
   "All cleaning and hourly aggregation run in DuckDB. Each trip is counted under the first cleaning rule it fails. "
   "The hourly series is reindexed to every local hour 2022-01-01 00:00 to 2026-09-30 23:00 (empty hours = 0). "
   "Daylight saving: the spring-forward hour is linearly interpolated and the fall-back hour (two clock hours of trips) "
   "is halved; both are flagged `is_dst`. Runs of 3+ zero hours between 06:00 and 22:00 are flagged `is_outage`; "
   "`y_train` replaces them with the same hour one week earlier for training only, and scoring always uses `y`. "
   "Splits are chronological and never shuffled.")
eda = source_cells(EDA_NB)
# EDA notebook: [title md, setup code, quality md, quality code, then figure sections ...]
code(eda[1].source)
code(eda[3].source)

# ------------------------------------------------------------------ 4 EDA
md("## 4 Exploratory data analysis\nEach figure is saved to `results/figures/` with a one-sentence takeaway.")
for c in eda[4:]:
    if c.cell_type == "markdown":
        md(demote(c.source))
    else:
        code(c.source)

# ------------------------------------------------------------------ 5 Evaluation framework
md("## 5 Evaluation framework\n"
   "`src/evaluate.py` is the shared, frozen contract (sha256 in `results/FROZEN.md`). Every model writes "
   "`results/forecasts/{model}__{exog|noexog}.parquet` with columns origin, ds, h, y_hat, lo80, hi80, model, exog, "
   "fit_seconds, checked by `validate_forecast_df()`.\n\n"
   "- **Origins:** every Monday 00:00 in the test period (39) plus 13 fall-check Mondays (Oct-Dec 2025). At each origin "
   "a model sees only `ds < origin` and forecasts h = 1..168 with ds = origin + (h-1) hours, so h = 1 is always Monday 00:00.\n"
   "- **Metrics:** MAE and RMSE (trips per hour); sMAPE = mean 2|y-ŷ|/(|y|+|ŷ|), excluding hours where both are 0 "
   "(plain MAPE is undefined on the many zero overnight hours); MASE = MAE / in-sample MAE of the 168 h seasonal naive "
   "on train; 80% interval coverage.\n"
   "- **Horizons:** h = 1, 1-24, 1-168; stability = mean ± std over origins.")
code('''from src.evaluate import get_origins, mase_scale, load_actuals, validate_forecast_df, metric_table, format_table
ACT = load_actuals()
print("test origins:", len(get_origins("test")), get_origins("test")[0].date(), "...", get_origins("test")[-1].date())
print("fall-check origins:", len(get_origins("fall")), get_origins("fall")[0].date(), "...", get_origins("fall")[-1].date())
print(f"MASE scale (168 h seasonal naive, train in-sample MAE): {mase_scale(ACT):.2f} trips/h")''')

# ------------------------------------------------------------------ 6 Baselines
md("## 6 Baselines\n"
   "Naive (last value), seasonal naive 24 h and 168 h, and WindowAverage4w (mean of the same hour of the week over "
   "the past four weeks), computed at every origin from data before the origin (`src/baselines.py`).")
code('''if RUN_TRAINING:
    run_module("src.baselines")
BASE = [ROOT / "results" / "forecasts" / f"{m}__noexog.parquet" for m in ("Naive", "SeasonalNaive24", "SeasonalNaive168", "WindowAverage4w")]
display(format_table(metric_table(BASE, period="test", actual_df=ACT)))''')

# ------------------------------------------------------------------ 7-8 Devansh
for c in source_cells(DEVANSH_NB)[1:]:  # skip his title cell
    if c.cell_type == "code":
        s = c.source.replace("RUN_TRAINING = False", "RUN_TRAINING = globals().get('RUN_TRAINING', False)")
        code(s)
    else:
        md(c.source)

# ------------------------------------------------------------------ 9-10 Venkat
if VENKAT_NB and Path(VENKAT_NB).exists():
    for c in source_cells(Path(VENKAT_NB))[1:]:
        if c.cell_type == "code":
            code(c.source.replace("RUN_TRAINING = False", "RUN_TRAINING = globals().get('RUN_TRAINING', False)"))
        else:
            md(c.source)
else:
    md("## 9 Deep learning\n## 10 Foundation models\n_[Pending: Venkat's merge-ready notebook.]_")
md("**Moirai retraining.** `uni2ts` needs numpy 1.26, so Moirai runs in its own environment `.venv-moirai` "
   "(Python 3.11, `requirements-moirai.txt`). With `RUN_TRAINING = True` and `MOIRAI_PATH` set to a local copy of "
   "`Salesforce/moirai-1.1-R-base`, the cell below prepares the inputs in this environment, runs inference in `.venv-moirai` "
   "with the selected patch size 32, and writes the forecast files back here. The patch-size search (16/32/64 on the "
   "Jan-Sep 2025 Mondays) is in the `src/moirai/prep_write.py` docstring and is not repeated.")
code('''if RUN_TRAINING and os.environ.get("MOIRAI_PATH"):
    subprocess.run([sys.executable, "src/moirai/prep_write.py", "prep"], cwd=ROOT, check=True)
    env = dict(os.environ, MOIRAI_PATCH="32", HF_HUB_OFFLINE="1")
    subprocess.run([str(ROOT / ".venv-moirai" / "bin" / "python"), "src/moirai/infer.py"], cwd=ROOT, env=env, check=True)
    subprocess.run([sys.executable, "src/moirai/prep_write.py", "write"], cwd=ROOT, check=True)
elif RUN_TRAINING:
    print("MOIRAI_PATH not set: Moirai not retrained, cached forecasts are used")
print("Moirai forecasts:", sorted(p.name for p in (ROOT / "results" / "forecasts").glob("Moirai__*.parquet")))''')

# ------------------------------------------------------------------ 11 Results
md("## 11 Results and ablations\n"
   "`src/report_eval.py` rebuilds every table and figure below from whatever is in `results/forecasts/`.")
code('''run_module("src.report_eval")
TABLES = ROOT / "results" / "tables"; FIGS = ROOT / "results" / "figures"
for title, name in [("11.1 Benchmark, test (39 origins)", "benchmark_test"), ("11.2 Benchmark, fall check (13 origins)", "benchmark_fall"),
                    ("11.3 RQ1 ablation: exog vs noexog, test MAE", "ablation"), ("11.6 80% interval coverage and width", "intervals"),
                    ("11.7 Trade-offs", "tradeoff"), ("11.8 Diebold-Mariano, h=1-24", "dm_test")]:
    display(Markdown(f"### {title}\\n\\n" + (TABLES / f"{name}.md").read_text()))''')
code('''for title, f in [("11.4 MAE by horizon", "eval_horizon_curve.png"), ("11.5a Per-origin MAE", "eval_origin_boxplot.png"),
                 ("11.5b MAE by season", "eval_season_heatmap.png")] + \\
                [(f"11.9 Overlay {p.stem[13:]}", p.name) for p in sorted(FIGS.glob("eval_overlay_*.png"))]:
    display(Markdown(f"### {title}")); display(Image(filename=str(FIGS / f)))''')

md("### 11.10 Forecast weather instead of observed weather\n"
   "Every other exog run uses *observed* weather for the forecast week, an oracle no forecaster has at the origin. "
   "`src/weather_forecast.py` pulls archived forecasts from Open-Meteo's Previous Runs API: for origin O and hour h the "
   "value predicted ceil(h/24) days before that hour, so issued at most O - 1 h. `src/models_lgbm_fcst.py` refits the "
   "tuned LightGBM (observed weather in training, no re-tuning) and swaps the 168 forecast-week weather values for these "
   "forecasts at each origin. The oracle number is the upper bound, the forecast-weather number the realistic one. "
   "Both scripts run in their own process (`set_seed` loads torch, which crashes a LightGBM fit in the same process).")
code('''if RUN_TRAINING:
    run_module("src.weather_forecast")   # archived forecasts -> data/processed/weather_forecast_hourly.parquet
    run_module("src.models_lgbm_fcst")   # -> results/forecasts/LightGBM_fcstweather__exog.parquet
    run_module("src.report_eval")
note = (ROOT / "results" / "weather_forecast_coverage.md").read_text()
display(Markdown(note[note.index("## Coverage"):note.index("## Historical Forecast")]))
display(Markdown("**LightGBM by weather input (MASE)**\\n\\n" + (TABLES / "weather_source.md").read_text()))''')

# ------------------------------------------------------------------ 12 Conclusions
_rep = (ROOT / "report" / "report.md").read_text()
_disc = _rep[_rep.index("# 6 Discussion"):_rep.index("# References")]
_disc = re.sub(r"<!--.*?-->", "", _disc, flags=re.S).replace("# 6 Discussion", "## 12 Conclusions", 1)
md(_disc.strip())

# ------------------------------------------------------------------ text cleanup
# The teammates' source notebooks keep internal planning labels (execution-plan section numbers and
# MUST/SHOULD/stretch tiers). They mean nothing to a reader of the deliverable, so they are rewritten here,
# in markdown cells only; the source notebooks are left untouched. Each rule must still match something,
# so a rule that goes stale after a source edit is reported instead of silently doing nothing.
CLEANUP = [
    ("Grid from Plan §5.2: changepoint_prior_scale", "Grid: changepoint_prior_scale"),
    ("### 7.3 ARIMA (Plan §5.2 SHOULD)", "### 7.3 ARIMA"),
    ("### 8.3 XGBoost robustness check (Plan §5.3 SHOULD)", "### 8.3 XGBoost robustness check"),
    (" plus Red Sox home-game flags (Plan §3.4 SHOULD).", " plus Red Sox home-game flags."),
    ("Models: N-HiTS and LSTM (MUST), TCN and PatchTST (SHOULD; PatchTST takes no external inputs, so univariate), GRU (stretch;\n"
     "same settings, inputs and protocol as LSTM with a GRU cell).",
     "Models: N-HiTS, LSTM, TCN, PatchTST (takes no external inputs, so univariate) and GRU (same settings,\n"
     "inputs and protocol as LSTM with a GRU cell)."),
    ("*Stretch.* **Moirai** zero-shot", "*A third foundation model.* **Moirai** zero-shot"),
]
for old, new in CLEANUP:
    hits = [c for c in cells if c.cell_type == "markdown" and old in c.source]
    if not hits:
        print("WARNING: cleanup rule matched nothing:", old[:70])
    for c in hits:
        c.source = c.source.replace(old, new)
leftover = [c.source.splitlines()[0] for c in cells if c.cell_type == "markdown"
            and re.search(r"Plan §|\bMUST\b|\bSHOULD\b|[Ss]tretch", c.source)]
if leftover:
    print("WARNING: planning labels left in markdown cells:", leftover)

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
