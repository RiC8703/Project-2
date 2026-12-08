"""Builds notebooks/rishi_eda.ipynb (Plan §4). Run: python notebooks/build_rishi_eda.py
then execute with: jupyter nbconvert --to notebook --execute --inplace notebooks/rishi_eda.ipynb
Takeaway sentences live in TAKEAWAYS below (filled after inspecting the figures)."""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
TAKEAWAYS = {i: "TBD" for i in range(1, 11)}
TAKEAWAYS_FILE = HERE / "rishi_eda_takeaways.txt"
if TAKEAWAYS_FILE.exists():
    for line in TAKEAWAYS_FILE.read_text().splitlines():
        if line.strip() and ":" in line:
            k, v = line.split(":", 1)
            TAKEAWAYS[int(k)] = v.strip()

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s))  # noqa: E731

md("# Bluebikes hourly demand: exploratory data analysis (Rishi)\n"
   "Plan §4. Every figure is saved to `results/figures/` with a one-sentence takeaway below it.")
code('''import sys, json, warnings
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from statsmodels.tsa.seasonal import MSTL
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller, kpss
from src.evaluate import SEED, TRAIN_START, TRAIN_END, VAL_START, VAL_END, TEST_START, TEST_END
np.random.seed(SEED)
FIG = ROOT / "results" / "figures"; FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
df = pd.read_parquet(ROOT / "data" / "processed" / "hourly.parquet")
q = json.loads((ROOT / "data" / "processed" / "data_quality.json").read_text())
df = df.set_index("ds")
daily = df[["y", "y_member", "y_casual"]].resample("D").sum()
dw = df[["temp", "precipitation", "snowfall"]].resample("D").agg({"temp": "mean", "precipitation": "sum", "snowfall": "sum"})
daily = daily.join(dw)
def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, dpi=150, bbox_inches="tight"); plt.show()
print(df.shape, df.index.min(), df.index.max())''')

md("## Data quality summary")
code('''a, d = q["aggregate"], q["download"]
print(f"Files: {d['n_files']} ({d['n_study_months']} study months + spillover {d['spillover_files']}), "
      f"{d['raw_bytes']/1e9:.2f} GB compressed on disk")
print(f"Raw trip rows: {a['rows_total']:,}; kept: {a['rows_kept']:,} ({a['rows_kept']/a['rows_total']:.2%})")
display(pd.Series(a["rows_removed_by_rule"], name="rows removed").to_frame())
print(f"Hours: {a['n_hours']:,}; empty hours set to 0: {a['hours_missing_in_aggregate_set_to_0']}; "
      f"DST spring hours interpolated: {a['dst_spring_hours_interpolated']}; fall hours halved: {a['dst_fall_hours_halved']}")
print(f"Outage hours (>=3 consecutive daytime zeros): {a['outage_hours']} on {len(a['outage_days'])} days: {a['outage_days'][:10]}")
print("NaN in y:", int(df['y'].isna().sum()))
display(pd.Series(a["kept_trips_by_year"], name="kept trips").to_frame())
display(df.describe().T)''')

md("## Fig 1: full series")
code('''fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(daily.index, daily.y, lw=0.5, color="0.6", label="daily trips")
ax.plot(daily.index, daily.y.rolling(30, center=True).mean(), lw=2, color="C0", label="30-day rolling mean")
ax.set(title="Bluebikes daily trips, 2022 to Sep 2026", ylabel="trips per day", xlabel="")
ax.legend(); save(fig, "fig01_full_series.png")
yr = daily.y.groupby(daily.index.year).sum(); print(yr)''')
md(f"**Takeaway:** {TAKEAWAYS[1]}")

md("## Fig 2: monthly totals by year")
code('''m = daily.y.resample("MS").sum().to_frame("trips")
m["year"], m["month"] = m.index.year, m.index.month
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.lineplot(data=m, x="month", y="trips", hue="year", marker="o", palette="viridis", ax=ax)
ax.set(xticks=range(1, 13), title="Monthly trips by year", ylabel="trips per month")
save(fig, "fig02_monthly_by_year.png")
piv = m.pivot(index="month", columns="year", values="trips"); print((piv.pct_change(axis=1) * 100).round(1))''')
md(f"**Takeaway:** {TAKEAWAYS[2]}")

md("## Fig 3: MSTL decomposition (hourly: 10 weeks, periods 24 and 168; daily: period 365)")
code('''hw = df.loc["2024-04-01":"2024-06-09 23:00", "y"]
rh = MSTL(hw, periods=(24, 168)).fit()
dd = daily.loc[TRAIN_START:VAL_END, "y"]
rd = MSTL(dd, periods=(7, 365)).fit()
fig, axes = plt.subplots(5, 2, figsize=(14, 11))
for ax, (s, t) in zip(axes[:, 0], [(rh.observed, "observed (hourly, Apr-Jun 2024)"), (rh.trend, "trend"),
                                  (rh.seasonal["seasonal_24"], "daily season (24 h)"),
                                  (rh.seasonal["seasonal_168"], "weekly season (168 h)"), (rh.resid, "residual")]):
    ax.plot(s, lw=0.6); ax.set_title(t, fontsize=10)
for ax, (s, t) in zip(axes[:, 1], [(rd.observed, "observed (daily, 2022-2025)"), (rd.trend, "trend"),
                                  (rd.seasonal["seasonal_7"], "weekly season (7 d)"),
                                  (rd.seasonal["seasonal_365"], "yearly season (365 d)"), (rd.resid, "residual")]):
    ax.plot(s, lw=0.6, color="C1"); ax.set_title(t, fontsize=10)
save(fig, "fig03_mstl.png")
amp = lambda s: float(s.quantile(.95) - s.quantile(.05))
print({k: round(amp(v)) for k, v in {"h24": rh.seasonal["seasonal_24"], "h168": rh.seasonal["seasonal_168"], "hresid": rh.resid,
       "d7": rd.seasonal["seasonal_7"], "d365": rd.seasonal["seasonal_365"], "dresid": rd.resid}.items()})''')
md(f"**Takeaway:** {TAKEAWAYS[3]}")

md("## Fig 4: ACF / PACF of hourly y (train), lags 0-400")
code('''ytr = df.loc[TRAIN_START:TRAIN_END, "y"]
fig, axes = plt.subplots(2, 1, figsize=(13, 6.5))
plot_acf(ytr, lags=400, ax=axes[0], markersize=2); plot_pacf(ytr, lags=400, ax=axes[1], method="ywm", markersize=2)
for ax in axes:
    for L in (24, 168, 336): ax.axvline(L, color="red", lw=0.6, ls="--")
axes[0].set_title("ACF of hourly trips (train 2022-2024); dashed = 24, 168, 336 h")
axes[1].set_title("PACF of hourly trips (train)")
save(fig, "fig04_acf_pacf.png")
from statsmodels.tsa.stattools import acf
ac = acf(ytr, nlags=400); print({L: round(ac[L], 3) for L in (1, 12, 24, 48, 167, 168, 336)})''')
md(f"**Takeaway:** {TAKEAWAYS[4]}")

md("## Fig 5: hour x weekday heatmap, member vs casual")
code('''dows = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, col in zip(axes, ["y_member", "y_casual"]):
    hm = df.groupby([df.index.dayofweek, df.index.hour])[col].mean().unstack()
    hm.index = dows
    sns.heatmap(hm, cmap="mako_r", ax=ax, cbar_kws={"label": "mean trips / hour"})
    ax.set(title=f"{col.split('_')[1]} riders: mean trips by hour and weekday", xlabel="hour of day", ylabel="")
save(fig, "fig05_heatmap_member_casual.png")
print(df.groupby(df.index.hour)[["y_member", "y_casual"]].mean().idxmax())''')
md(f"**Takeaway:** {TAKEAWAYS[5]}")

md("## Fig 6: daily trips vs mean temperature, rain vs no rain")
code('''d6 = daily.loc[:TEST_END].copy(); d6["rain day (>= 5 mm)"] = d6.precipitation >= 5
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.scatterplot(data=d6, x="temp", y="y", hue="rain day (>= 5 mm)", palette={False: "C0", True: "C3"}, s=12, alpha=.6, ax=ax)
for flag, c in [(False, "C0"), (True, "C3")]:
    s = d6[d6["rain day (>= 5 mm)"] == flag]; z = np.polyfit(s.temp, s.y, 2); xs = np.linspace(s.temp.min(), s.temp.max(), 100)
    ax.plot(xs, np.polyval(z, xs), color=c, lw=2)
ax.set(xlabel="daily mean temperature (°C)", ylabel="trips per day", title="Daily trips vs temperature (quadratic fit per group)")
save(fig, "fig06_temp_rain.png")
print(d6.groupby("rain day (>= 5 mm)").y.mean(), d6.groupby(pd.cut(d6.temp, range(-20, 40, 5))).y.mean())''')
md(f"**Takeaway:** {TAKEAWAYS[6]}")

md("## Fig 7: academic calendar: term vs break weeks, and September move-in")
code('''sub = df.loc[TRAIN_START:VAL_END].copy()
sub = sub[(sub.index.dayofweek < 5) & (sub.is_holiday == 0) & sub.index.month.isin([5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4])]
sub["state"] = np.where(sub.n_schools_in_session >= 3, "term (3-4 schools in session)",
               np.where(sub.n_schools_in_session == 0, "break (0 schools)", "partial"))
sub = sub[sub.state != "partial"]
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
prof = sub.groupby([sub.index.hour, "state"]).y.mean().unstack()
prof.plot(ax=axes[0]); axes[0].set(title="Weekday hourly profile, 2022-2025", xlabel="hour", ylabel="mean trips / hour")
for yv in (2022, 2023, 2024, 2025):
    s = daily.loc[f"{yv}-08-15":f"{yv}-09-30", "y"]; axes[1].plot(range(len(s)), s.values, label=str(yv))
mi = df.loc[df.is_move_in_week == 1].index.normalize().unique()
axes[1].set(title="Daily trips Aug 15 - Sep 30 (x = days since Aug 15)", xlabel="days since Aug 15", ylabel="trips per day"); axes[1].legend()
save(fig, "fig07_academic.png")
print("move-in days:", [str(d.date()) for d in mi][:20])
print(sub.groupby("state").y.mean())''')
md(f"**Takeaway:** {TAKEAWAYS[7]}")

md("## Fig 8: anomaly panel")
code('''snow_day = daily.loc[:TEST_END, "snowfall"].idxmax()
pat = [d for d in df.index.normalize().unique() if d.month == 4 and d.dayofweek == 0 and 15 <= d.day <= 21 and d.year == 2025][0]
thx = [d for d in pd.date_range("2024-11-22", "2024-11-28") if d.dayofweek == 3][0]
events = {f"Biggest snowfall: {snow_day.date()}": snow_day, "July 4, 2025": pd.Timestamp("2025-07-04"),
          f"Marathon Monday: {pat.date()}": pat, f"Thanksgiving: {thx.date()}": thx}
fig, axes = plt.subplots(2, 2, figsize=(14, 7))
for ax, (t, d) in zip(axes.ravel(), events.items()):
    w = pd.date_range(d - pd.Timedelta(days=3), d + pd.Timedelta(days=4) - pd.Timedelta(hours=1), freq="h")
    ax.plot(w, df.y.reindex(w), label="actual", color="C0")
    ax.plot(w, df.y.reindex(w - pd.Timedelta(hours=168)).values, label="same hours 1 week earlier", color="0.6", ls="--")
    ax.axvspan(d, d + pd.Timedelta(days=1), color="C3", alpha=.12); ax.set_title(t); ax.tick_params(axis="x", labelrotation=30)
axes[0, 0].legend(); save(fig, "fig08_anomalies.png")
for t, d in events.items():
    print(t, int(daily.y.get(d, np.nan)), "vs week before", int(daily.y.get(d - pd.Timedelta(days=7), np.nan)))''')
md(f"**Takeaway:** {TAKEAWAYS[8]}")

md("## Fig 9: train / validation / test split")
code('''fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(daily.index, daily.y, lw=0.5, color="0.3")
for (a, b, c, l) in [(TRAIN_START, TRAIN_END, "C0", "train 2022-2024"), (VAL_START, VAL_END, "C1", "validation 2025"),
                     (TEST_START, TEST_END, "C2", "test Jan-Sep 2026")]:
    ax.axvspan(a, b, color=c, alpha=.15, label=l)
ax.axvspan(pd.Timestamp("2025-10-06"), pd.Timestamp("2026-01-04"), color="C3", alpha=.15, hatch="//", label="fall check origins")
ax.set(title="Chronological split (never shuffled)", ylabel="trips per day"); ax.legend(loc="upper left", ncol=4)
save(fig, "fig09_splits.png")''')
md(f"**Takeaway:** {TAKEAWAYS[9]}")

md("## Stationarity tests (ADF and KPSS), train period")
code('''def tests(s, name):
    s = s.dropna()
    adf = adfuller(s, autolag="AIC", maxlag=400 if len(s) > 5000 else None)
    kp = kpss(s, regression="c", nlags="auto")
    return {"series": name, "ADF stat": round(adf[0], 2), "ADF p": round(adf[1], 4),
            "KPSS stat": round(kp[0], 3), "KPSS p": kp[1]}
st = pd.DataFrame([tests(ytr, "y (hourly)"), tests(ytr - ytr.shift(168), "y - y[t-168]"),
                   tests(daily.loc[TRAIN_START:TRAIN_END, "y"], "daily y")])
display(st)''')
md("ADF null: unit root (non-stationary). KPSS null: stationary (KPSS p-values are bounded at 0.01 / 0.10 by the lookup table).\n\n"
   f"**Takeaway:** {TAKEAWAYS[10]}")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, HERE / "rishi_eda.ipynb")
print("wrote", HERE / "rishi_eda.ipynb")
