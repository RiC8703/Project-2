"""Rebuild every Plan §6 evaluation output from results/forecasts/*.parquet.

One command, rerun whenever a model lands:
    .venv/bin/python -m src.report_eval

Writes
    results/tables/benchmark_{test,fall}.md|csv  main table, mean ± std over origins, best in bold
    results/tables/ablation.md|csv               RQ1: exog vs noexog MAE and % improvement
    results/tables/intervals.md|csv              80% coverage and mean width
    results/tables/tradeoff.md|csv               fit time, hardware, interpretability vs MASE@24
    results/tables/season_mae.csv                season x model MAE (h=1-168)
    results/tables/dm_test.md|csv                Diebold-Mariano at h=1-24 (SHOULD)
    results/figures/eval_horizon_curve.png       MAE vs h
    results/figures/eval_origin_boxplot.png      per-origin MAE by model
    results/figures/eval_season_heatmap.png      season x model MAE (incl. fall check)
    results/figures/eval_overlay_*.png           actual vs best model per family
    results/eval_summary.md                      all tables in one file
"""
from __future__ import annotations

import json
import re
from glob import glob
from math import erf, sqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from src.evaluate import (BUCKETS, FORECAST_DIR, ROOT, TEST_END, horizon_curve, load_actuals,  # noqa: E402
                          mase_scale, score, validate_forecast_df)

TABLES = ROOT / "results" / "tables"
FIGS = ROOT / "results" / "figures"
SUMMARY = ROOT / "results" / "eval_summary.md"
TIMINGS = ROOT / "results" / "timings"  # {model}__{exog|noexog}.json: inference_s_per_origin, hardware[, interpretability]

# model-name prefix -> family; extend as models land
FAMILIES = [
    ("baseline", r"^(Naive|SeasonalNaive|WindowAverage)"),
    ("statistical", r"^(MSTL|AutoETS|ETS|Prophet|ARIMA|AutoARIMA|SARIMAX)"),
    ("gradient boosting", r"^(LightGBM|LGBM|XGBoost|XGB)"),
    ("deep learning", r"^(NHITS|N-HiTS|LSTM|GRU|TCN|TFT|PatchTST)"),
    ("foundation", r"^(Chronos|TimesFM|Moirai)"),
]
# hardware / interpretability per family (edit per model in META_OVERRIDES if needed)
FAMILY_META = {
    "baseline": ("CPU", "High"), "statistical": ("CPU", "High"), "gradient boosting": ("CPU", "Med"),
    "deep learning": ("GPU (Colab)", "Low"), "foundation": ("GPU (Colab)", "Low"), "other": ("", ""),
}
META_OVERRIDES: dict[str, tuple[str, str]] = {}

# overlay weeks: (label, origin)
OVERLAYS = [
    ("typical week (2026-05-04)", pd.Timestamp("2026-05-04")),
    ("holiday week: Patriots' Day / Marathon Monday (2026-04-20)", pd.Timestamp("2026-04-20")),
    ("rainstorm week, ~112 mm on Sep 26-27 (2026-09-21)", pd.Timestamp("2026-09-21")),
    ("blizzard week, Feb 23-24 (2026-02-23)", pd.Timestamp("2026-02-23")),
]


def family(model: str) -> str:
    for fam, pat in FAMILIES:
        if re.match(pat, model, re.I):
            return fam
    return "other"


def label(model: str, exog: bool) -> str:
    return f"{model} ({'exog' if exog else 'noexog'})"


def season(origin: pd.Series) -> pd.Series:
    o = pd.DatetimeIndex(origin)
    s = np.select([o < pd.Timestamp("2026-01-01"), o.month.isin([12, 1, 2]), o.month.isin([3, 4, 5]),
                   o.month.isin([6, 7, 8])], ["fall check (Oct-Dec 2025)", "winter", "spring", "summer"],
                  "Sep 2026")
    return pd.Series(s, index=origin.index)


def md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}") -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else floatfmt.format(x))
    cols = [" / ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]
    idx_names = [str(n) for n in (df.index.names if df.index.names[0] else ["model"])]
    lines = ["| " + " | ".join(idx_names + cols) + " |", "|" + "---|" * (len(idx_names) + len(cols))]
    for idx, row in df.iterrows():
        idx = idx if isinstance(idx, tuple) else (idx,)
        lines.append("| " + " | ".join([str(i) for i in idx] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def save_table(df: pd.DataFrame, name: str, md: str | None = None) -> str:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv")
    md = md if md is not None else md_table(df)
    (TABLES / f"{name}.md").write_text(md + "\n")
    return md


# ------------------------------------------------------------------ loading
def load_all() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    actual = load_actuals()
    scale = mase_scale(actual)
    fc, per_origin = {}, []
    for f in sorted(glob(str(FORECAST_DIR / "*.parquet"))):
        try:
            df = validate_forecast_df(pd.read_parquet(f))
        except ValueError as e:
            print(f"SKIPPED {f}: {e}")
            continue
        key = (df["model"].iloc[0], bool(df["exog"].iloc[0]))
        fc[key] = df
        per_origin.append(score(df, actual, scale))
    if not fc:
        raise SystemExit("no valid forecast files in results/forecasts")
    po = pd.concat(per_origin, ignore_index=True)
    po["label"] = [label(m, e) for m, e in zip(po.model, po.exog)]
    po["family"] = po.model.map(family)
    return fc, po, actual


# ------------------------------------------------------------------ outputs
def benchmark(po: pd.DataFrame, period: str) -> str:
    p = po[po.period == period]
    if p.empty:
        return f"_no {period} origins scored_"
    metrics = ["MAE", "RMSE", "sMAPE", "MASE"]
    agg = p.groupby(["label", "bucket"])[metrics].agg(["mean", "std"])
    out = pd.DataFrame(index=sorted(p.label.unique()))
    raw = {}
    for b in BUCKETS:
        for m in metrics:
            mu = agg.xs(b, level="bucket")[(m, "mean")]
            sd = agg.xs(b, level="bucket")[(m, "std")]
            best = mu.idxmin()
            raw[(b, m)] = mu
            out[f"{b} {m}"] = [("**" if i == best else "") + f"{mu[i]:.2f} ± {sd[i]:.2f}" + ("**" if i == best else "")
                               for i in out.index]
    out["n origins"] = p.groupby("label").origin.nunique()
    out = out.loc[raw[("h=1-168", "MASE")].sort_values().index]
    out.index.name = "model"
    pd.DataFrame(raw).to_csv(TABLES / f"benchmark_{period}_means.csv")
    return save_table(out, f"benchmark_{period}")


def report_main(po: pd.DataFrame) -> str:
    """Compact table for report §5.1: MAE mean ± std per bucket and week-ahead MASE, best in bold."""
    p = po[po.period == "test"]
    g = p.groupby(["label", "bucket"])[["MAE", "MASE"]].agg(["mean", "std"])
    cols = [("h=1", "MAE"), ("h=1-24", "MAE"), ("h=1-168", "MAE"), ("h=1-168", "MASE")]
    out = pd.DataFrame(index=sorted(p.label.unique()))
    for b, m in cols:
        mu, sd = g.xs(b, level="bucket")[(m, "mean")], g.xs(b, level="bucket")[(m, "std")]
        best, d = mu.idxmin(), 2 if m == "MASE" else 1
        out[f"{m} {b}"] = [("**" if i == best else "") + f"{mu[i]:.{d}f} ± {sd[i]:.{d}f}" + ("**" if i == best else "")
                           for i in out.index]
    out.insert(0, "family", [family(i.split(" (")[0]) for i in out.index])
    order = g.xs("h=1-168", level="bucket")[("MASE", "mean")].sort_values().index
    out = out.loc[order]
    out.index.name = "model"
    return save_table(out, "report_main")


REPORT = ROOT / "report" / "report.md"


def fill_report() -> None:
    """Replace every <!-- TABLE:name --> ... <!-- /TABLE --> block in report.md with results/tables/name.md."""
    if not REPORT.exists():
        return
    text = REPORT.read_text()

    def sub(m):
        f = TABLES / f"{m.group(1)}.md"
        body = f.read_text().strip() if f.exists() else f"_missing table {m.group(1)}_"
        return f"<!-- TABLE:{m.group(1)} -->\n{body}\n<!-- /TABLE -->"

    new = re.sub(r"<!-- TABLE:([\w-]+) -->.*?<!-- /TABLE -->", sub, text, flags=re.S)
    if new != text:
        REPORT.write_text(new)
        print("report.md tables refreshed")


def ablation(po: pd.DataFrame) -> str:
    p = po[po.period == "test"]
    m = p.groupby(["model", "exog", "bucket"]).MAE.mean().unstack("exog")
    if True not in m.columns or False not in m.columns:
        return save_table(pd.DataFrame(), "ablation", "_no model has both exog and noexog runs yet_")
    m = m.dropna()
    if m.empty:
        return save_table(pd.DataFrame(), "ablation", "_no model has both exog and noexog runs yet_")
    m = m.rename(columns={False: "MAE noexog", True: "MAE exog"})
    m["% improvement"] = 100 * (m["MAE noexog"] - m["MAE exog"]) / m["MAE noexog"]
    wide = m.unstack("bucket")
    wide = wide.reindex(columns=[(c, b) for b in BUCKETS for c in ["MAE noexog", "MAE exog", "% improvement"]])
    return save_table(wide, "ablation")


def plot_horizon(fc: dict, actual: pd.DataFrame, po: pd.DataFrame) -> None:
    """Best model per family + SeasonalNaive168: thin = MAE at each h, thick = 24 h rolling mean.
    Also writes the day-by-day MAE table (day 1 = h 1-24 ... day 7 = h 145-168) for all runs."""
    keys = list(best_per_family(po).values())
    keys += [k for k in fc if k[0] == "SeasonalNaive168" and k not in keys]
    rows = []
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, (mdl, ex) in enumerate(keys):
        hc = horizon_curve(fc[(mdl, ex)], actual, "test")
        c = f"C{i}"
        ax.plot(hc.h, hc.MAE, lw=0.6, alpha=.35, color=c)
        ax.plot(hc.h, hc.MAE.rolling(24, center=True, min_periods=12).mean(), lw=2.2, color=c,
                ls="-" if ex else "--", label=f"{family(mdl)}: {label(mdl, ex)}")
    ax.set(xlabel="horizon h (hours ahead)", ylabel="MAE (trips per hour)", xticks=range(0, 169, 24),
           title="Test MAE by horizon: best model per family (thin = per hour, thick = 24 h rolling mean)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "eval_horizon_curve.png", dpi=150); plt.close(fig)
    for (mdl, ex), df in fc.items():
        hc = horizon_curve(df, actual, "test")
        day = ((hc.h - 1) // 24 + 1)
        rows.append(pd.Series(hc.groupby(day).MAE.mean().to_numpy(), index=[f"day {d}" for d in range(1, 8)],
                              name=label(mdl, ex)))
    t = pd.DataFrame(rows).sort_values("day 1")
    t.index.name = "model"
    save_table(t, "horizon_by_day", md_table(t, "{:.1f}"))


def plot_boxplot(po: pd.DataFrame) -> None:
    p = po[(po.period == "test") & (po.bucket == "h=1-168")]
    order = p.groupby("label").MAE.median().sort_values().index
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(order) + 2))
    sns.boxplot(data=p, y="label", x="MAE", order=order, hue="family", dodge=False, ax=ax)
    ax.set(xlabel="MAE per origin, h=1-168 (trips per hour)", ylabel="", title="Stability: per-origin week-ahead MAE (39 test origins)")
    fig.tight_layout(); fig.savefig(FIGS / "eval_origin_boxplot.png", dpi=150); plt.close(fig)


def season_heatmap(po: pd.DataFrame) -> None:
    p = po[po.bucket == "h=1-168"].copy()
    p["season"] = season(p.origin)
    cols = ["winter", "spring", "summer", "Sep 2026", "fall check (Oct-Dec 2025)"]
    t = p.pivot_table(index="label", columns="season", values="MAE", aggfunc="mean").reindex(columns=cols)
    t = t.loc[t.mean(axis=1).sort_values().index]
    t.to_csv(TABLES / "season_mae.csv")
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(t) + 2))
    sns.heatmap(t, annot=True, fmt=".0f", cmap="rocket_r", ax=ax, cbar_kws={"label": "MAE h=1-168"})
    ax.set(xlabel="", ylabel="", title="Week-ahead MAE by season (test origins + fall check)")
    fig.tight_layout(); fig.savefig(FIGS / "eval_season_heatmap.png", dpi=150); plt.close(fig)


def best_per_family(po: pd.DataFrame) -> dict:
    p = po[(po.period == "test") & (po.bucket == "h=1-168")]
    mase = p.groupby(["family", "model", "exog"]).MASE.mean().reset_index()
    return {r.family: (r.model, r.exog) for r in mase.sort_values("MASE").groupby("family").head(1).itertuples()}


def plot_overlays(fc: dict, po: pd.DataFrame, actual: pd.DataFrame) -> None:
    best = best_per_family(po)
    a = actual.set_index("ds").y
    for title, origin in OVERLAYS:
        ds = pd.date_range(origin, periods=168, freq="h")
        ds = ds[ds <= TEST_END]
        fig, ax = plt.subplots(figsize=(13, 4.5))
        ax.plot(ds, a.reindex(ds), color="black", lw=2, label="actual")
        for fam, key in best.items():
            f = fc[key]
            f = f[(f.origin == origin) & (f.ds.isin(ds))]
            if f.empty:
                continue
            line, = ax.plot(f.ds, f.y_hat, lw=1.3, label=f"{fam}: {label(*key)}")
            if f.lo80.notna().any():
                ax.fill_between(f.ds, f.lo80, f.hi80, color=line.get_color(), alpha=.12)
        ax.set(title=f"Forecast overlay: {title}", ylabel="trips per hour")
        ax.legend(fontsize=8, ncol=2)
        slug = re.sub(r"[^a-z0-9]+", "_", title.split("(")[-1].lower()).strip("_")
        fig.tight_layout(); fig.savefig(FIGS / f"eval_overlay_{slug}.png", dpi=150); plt.close(fig)


def intervals(fc: dict, actual: pd.DataFrame) -> str:
    a = actual.set_index("ds").y
    rows = []
    for (mdl, ex), df in sorted(fc.items()):
        d = df[(df.origin >= pd.Timestamp("2026-01-01")) & (df.ds <= TEST_END) & df.lo80.notna()]
        if d.empty:
            continue
        y = a.reindex(d.ds).to_numpy()
        for b, (lo, hi) in BUCKETS.items():
            s = d.h.between(lo, hi).to_numpy()
            rows.append({"model": label(mdl, ex), "bucket": b,
                         "coverage80": float(((y >= d.lo80) & (y <= d.hi80)).to_numpy()[s].mean()),
                         "mean width": float((d.hi80 - d.lo80).to_numpy()[s].mean())})
    if not rows:
        return save_table(pd.DataFrame(), "intervals", "_no model with 80% intervals yet_")
    t = pd.DataFrame(rows).pivot(index="model", columns="bucket").reindex(
        columns=[(m, b) for b in BUCKETS for m in ["coverage80", "mean width"]])
    return save_table(t, "intervals")


def load_timing(model: str, exog: bool) -> dict:
    f = TIMINGS / f"{model}__{'exog' if exog else 'noexog'}.json"
    if not f.exists():
        return {}
    try:
        return json.loads(f.read_text())
    except json.JSONDecodeError as e:
        print(f"bad timing file {f}: {e}")
        return {}


# models refit at every origin: fit_seconds is the time of one per-origin refit
REFIT_EVERY_ORIGIN = re.compile(r"^(MSTL|Naive|SeasonalNaive|WindowAverage)")
TRADEOFF_NOTE = ("Fit time = wall-clock training of the final Test model, tuning and selection fits excluded. "
                 "Fit-once models: one fit on 2022-2025. Refit-every-origin models (MSTL + AutoETS, baselines): "
                 "time per refit and total over the 39 test origins. Deep models: one seed's Train+Val refit (runs that average 3 seeds train 3x as long in total). Foundation models are zero-shot (no fit), except ChronosBoltFT (200 fine-tuning steps on Train+Val). "
                 "Inference = seconds to forecast one origin (from results/timings).")


def tradeoff(fc: dict, po: pd.DataFrame) -> str:
    p = po[(po.period == "test") & (po.bucket == "h=1-24")]
    mase24 = p.groupby(["model", "exog"]).MASE.mean()
    rows = []
    for (mdl, ex), df in sorted(fc.items()):
        test = df[df.origin >= pd.Timestamp("2026-01-01")].groupby("origin").fit_seconds.first()
        n = len(test)
        per_fit = float(test.mean())
        every = bool(REFIT_EVERY_ORIGIN.match(mdl))
        hw, interp = META_OVERRIDES.get(mdl, FAMILY_META[family(mdl)])
        t = load_timing(mdl, ex)
        if "fit_seconds_test_refit" in t:  # owner-supplied single Test-refit time overrides the parquet value
            per_fit = float(t["fit_seconds_test_refit"])
        rows.append({"model": label(mdl, ex), "family": family(mdl),
                     "refit": f"every origin ({n})" if every else ("none (zero-shot)" if per_fit == 0 else "once"),
                     "fit s per fit": per_fit, "fit s total (test)": per_fit * n if every else per_fit,
                     "inference s / origin": float(t.get("inference_s_per_origin", np.nan)),
                     "hardware": t.get("hardware", hw), "interpretability": t.get("interpretability", interp),
                     "MASE h=1-24": float(mase24.get((mdl, ex), np.nan))})
    t = pd.DataFrame(rows).set_index("model").sort_values("MASE h=1-24")
    return save_table(t, "tradeoff", f"_{TRADEOFF_NOTE}_\n\n" + md_table(t, "{:.3g}"))


def weather_source(po: pd.DataFrame) -> str:
    """STRETCH (HAG-19/20): LightGBM with observed weather (oracle, upper bound) vs archived forecast weather
    (realistic) vs no external inputs. Mean MASE over origins per bucket, test and fall check."""
    runs = [("LightGBM", False, "no external inputs"), ("LightGBM_fcstweather", True, "forecast weather (realistic)"),
            ("LightGBM", True, "observed weather (oracle, upper bound)")]
    rows = []
    for mdl, ex, name in runs:
        p = po[(po.model == mdl) & (po.exog == ex)]
        if p.empty:
            return save_table(pd.DataFrame(), "weather_source", "_forecast-weather run not available_")
        r = {"LightGBM weather input": name}
        for period, tag in (("test", "test"), ("fall", "fall")):
            g = p[p.period == period].groupby("bucket").MASE.mean()
            for b in (BUCKETS if tag == "test" else ["h=1-168"]):
                r[f"{tag} MASE {b}"] = float(g.get(b, np.nan))
        r["test MAE h=1-168"] = float(p[(p.period == "test") & (p.bucket == "h=1-168")].MAE.mean())
        rows.append(r)
    t = pd.DataFrame(rows).set_index("LightGBM weather input")
    no, fc_, orc = t.iloc[0], t.iloc[1], t.iloc[2]
    kept = 100 * (no["test MASE h=1-168"] - fc_["test MASE h=1-168"]) / (no["test MASE h=1-168"] - orc["test MASE h=1-168"])
    note = (f"_Share of the oracle's week-ahead gain kept with forecast weather: {kept:.0f}%. "
            "Forecast weather = Open-Meteo Previous Runs, value for each hour issued ceil(h/24) days before it, "
            "so at most origin - 1 h (src/weather_forecast.py)._")
    return save_table(t, "weather_source", md_table(t, "{:.3f}") + "\n\n" + note)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


def dm_test(e1: np.ndarray, e2: np.ndarray, lag: int = 23) -> tuple[float, float]:
    """Diebold-Mariano on absolute-error loss, Newey-West variance, Harvey correction.
    Negative stat: model 1 has lower loss."""
    d = np.abs(e1) - np.abs(e2)
    n = len(d)
    dc = d - d.mean()
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, lag + 1)]
    var = gamma[0] + 2 * sum((1 - k / (lag + 1)) * gamma[k] for k in range(1, lag + 1))
    stat = d.mean() / sqrt(var / n)
    h = lag + 1
    stat *= sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(stat), float(2 * (1 - _norm_cdf(abs(stat))))


def diebold_mariano(fc: dict, po: pd.DataFrame, actual: pd.DataFrame) -> str:
    p = po[(po.period == "test") & (po.bucket == "h=1-24")]
    rank = p.groupby(["model", "exog"]).MAE.mean().sort_values()
    best = rank.index[0]
    a = actual.set_index("ds").y

    def errs(key):
        f = fc[key]
        f = f[(f.origin >= pd.Timestamp("2026-01-01")) & (f.h <= 24)].sort_values(["origin", "h"])
        return f.set_index(["origin", "h"]), f

    refs = [k for k in fc if k[0] == "SeasonalNaive168"] + [k for k in fc if re.match(r"^(LightGBM|LGBM)", k[0])]
    rows = []
    fb, _ = errs(best)
    for r in refs:
        if r == best:
            continue
        fr, _ = errs(r)
        idx = fb.index.intersection(fr.index)
        e1 = (a.reindex(fb.loc[idx, "ds"]).to_numpy() - fb.loc[idx, "y_hat"].to_numpy())
        e2 = (a.reindex(fr.loc[idx, "ds"]).to_numpy() - fr.loc[idx, "y_hat"].to_numpy())
        stat, pv = dm_test(e1, e2)
        rows.append({"model": label(*best), "vs": label(*r), "n hours": len(idx), "DM stat": stat, "p-value": pv})
    if not rows:
        return save_table(pd.DataFrame(), "dm_test", "_no comparison available yet_")
    t = pd.DataFrame(rows).set_index("model")
    return save_table(t, "dm_test", md_table(t, "{:.3f}"))


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    fc, po, actual = load_all()
    po.to_csv(TABLES / "per_origin_scores.csv", index=False)
    parts = [f"# Evaluation summary\n\nModels: {len(fc)} runs ({', '.join(label(*k) for k in sorted(fc))}).\n"
             "MAE/RMSE in trips per hour, sMAPE in %, MASE relative to the 168 h seasonal naive (train in-sample).\n"
             "Mean ± std over origins; **bold** = best in column. h=1 is always Monday 00:00 (a low-volume hour).\n"]
    parts += ["## 1. Benchmark, test (39 origins, Jan-Sep 2026)\n", benchmark(po, "test"),
              "\n## 1b. Benchmark, fall check (13 origins, Oct-Dec 2025)\n", benchmark(po, "fall")]
    report_main(po)
    parts += ["\n## 2. Ablation (RQ1): exog vs noexog, test MAE\n", ablation(po)]
    plot_horizon(fc, actual, po)
    plot_boxplot(po)
    season_heatmap(po)
    plot_overlays(fc, po, actual)
    parts += ["\n## 3-5. Figures\n", "eval_horizon_curve.png, eval_origin_boxplot.png, eval_season_heatmap.png, "
              "eval_overlay_*.png in results/figures/\n"]
    parts += ["\n## 6. 80% interval coverage and width (test)\n", intervals(fc, actual)]
    parts += ["\n## 7. Trade-offs\n", tradeoff(fc, po)]
    parts += ["\n## 7b. Weather source (STRETCH): oracle vs forecast weather, LightGBM\n", weather_source(po)]
    parts += ["\n## 8. Diebold-Mariano, h=1-24, absolute error (best model vs references)\n", diebold_mariano(fc, po, actual)]
    SUMMARY.write_text("\n".join(parts) + "\n")
    fill_report()
    print(f"wrote {SUMMARY} and {len(list(TABLES.glob('*.md')))} tables, figures in {FIGS}")


if __name__ == "__main__":
    main()
