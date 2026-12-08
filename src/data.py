"""Data acquisition and preparation for IE7275 Project 2 (Plan §3.1-3.3).

Pipeline
    1. download   : list s3://hubway-data, fetch every YYYYMM Bluebikes trip file
                    202201..202609 (newest first, retries, skip if present).
    2. harmonize  : map old (2022-early 2023) and new (Lyft-style) layouts to one
                    schema, one parquet per month (DuckDB, no pandas on raw rows).
    3. aggregate  : hourly y, y_member, y_casual in DuckDB with logged cleaning rules.
    4. finalize   : reindex to the full hourly range (missing = 0), DST handling,
                    is_outage flag + training-only imputation column.
    5. merge      : join Devansh's external features (src/features.py) ->
                    data/processed/hourly.parquet.

Run:  python -m src.data            (all steps)
      python -m src.data --step download|harmonize|aggregate|merge

Timestamp convention: column `ds`, tz-naive America/New_York local hours.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "trips"
INTERIM_DIR = ROOT / "data" / "interim"
MONTHLY_DIR = INTERIM_DIR / "trips_monthly"
PROCESSED_DIR = ROOT / "data" / "processed"
TRIPS_HOURLY = INTERIM_DIR / "hourly_trips.parquet"
HOURLY = PROCESSED_DIR / "hourly.parquet"
QUALITY = PROCESSED_DIR / "data_quality.json"

BUCKET = "https://s3.amazonaws.com/hubway-data"
FIRST_MONTH, LAST_MONTH = "202201", "202609"
# Checked 2026-12-05: some files carry a few trips that started in the previous month
# (e.g. 30 rides of 2025-12-31 in 202601), but the 202610 file has 0 trips starting before
# 2026-10-01, so no spillover file is needed. Add months here if that ever changes.
SPILLOVER: list[str] = []
START, END = pd.Timestamp("2022-01-01 00:00"), pd.Timestamp("2026-09-30 23:00")
TZ = "America/New_York"
DAY_START, DAY_END = 6, 22  # outage window: hours 06:00..21:00 (hour start < 22:00)
OUTAGE_MIN_RUN = 3
TARGETS = ["y", "y_member", "y_casual"]


def months() -> list[str]:
    return [p.strftime("%Y%m") for p in pd.period_range(FIRST_MONTH[:4] + "-" + FIRST_MONTH[4:],
                                                         LAST_MONTH[:4] + "-" + LAST_MONTH[4:], freq="M")]


def _sql_path(p: Path) -> str:
    """Path as a SQL string literal body (the project path contains an apostrophe)."""
    return p.as_posix().replace("'", "''")


def file_months() -> list[str]:
    return months() + SPILLOVER


def _load_quality() -> dict:
    return json.loads(QUALITY.read_text()) if QUALITY.exists() else {}


def _save_quality(update: dict) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    q = _load_quality()
    q.update(update)
    QUALITY.write_text(json.dumps(q, indent=2, default=str))


# ---------------------------------------------------------------- 1. download
def list_bucket() -> dict[str, tuple[str, int]]:
    """Return {YYYYMM: (key, size)} for Bluebikes trip files. Names vary
    (.zip, .csv.zip, plain .csv), so resolve from the S3 listing."""
    out: dict[str, tuple[str, int]] = {}
    token = None
    while True:
        params = {"list-type": "2"}
        if token:
            params["continuation-token"] = token
        xml = requests.get(BUCKET + "/", params=params, timeout=60).text
        for c in re.findall(r"<Contents>(.*?)</Contents>", xml, re.S):
            key = re.search(r"<Key>(.*?)</Key>", c).group(1)
            size = int(re.search(r"<Size>(\d+)</Size>", c).group(1))
            m = re.match(r"^(\d{6})-bluebikes-tripdata\.(zip|csv\.zip|csv)$", key)
            if m:
                out[m.group(1)] = (key, size)
        t = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", xml)
        if not t:
            break
        token = t.group(1)
    return out


def _fetch(url: str, dest: Path, size: int, retries: int = 5) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != expected {size}")
            tmp.rename(dest)
            return
        except Exception as e:  # noqa: BLE001
            wait = 2 ** attempt
            print(f"  retry {attempt}/{retries} for {dest.name}: {e}; sleeping {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"failed to download {url}")


def download() -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    listing = list_bucket()
    wanted = file_months()
    missing = [m for m in wanted if m not in listing]
    if missing:
        raise RuntimeError(f"months missing from bucket: {missing}")
    for m in sorted(wanted, reverse=True):  # newest first (Plan §9 fallback)
        key, size = listing[m]
        dest = RAW_DIR / key
        if dest.exists() and dest.stat().st_size == size:
            continue
        print(f"downloading {key} ({size / 1e6:.1f} MB)")
        _fetch(f"{BUCKET}/{key}", dest, size)
    files = [RAW_DIR / listing[m][0] for m in wanted]
    info = {"n_files": len(files), "n_study_months": len(months()), "spillover_files": SPILLOVER,
            "raw_bytes": int(sum(f.stat().st_size for f in files)),
            "files": {m: listing[m][0] for m in wanted}}
    print(f"download: {info['n_files']} files, {info['raw_bytes'] / 1e9:.2f} GB on disk")
    _save_quality({"download": info})
    return info


# --------------------------------------------------------------- 2. harmonize
# old layout -> unified ; new layout already uses unified names
OLD_MAP = {"starttime": "started_at", "stoptime": "ended_at",
           "start station id": "start_station_id", "usertype": "member_casual"}


def _unified_select(cols: list[str]) -> str:
    norm = {c.strip().lower(): c for c in cols}

    def q(name):  # quoted original column
        return '"' + norm[name].replace('"', '""') + '"'

    if "starttime" in norm:  # old layout
        member = (f"CASE lower(trim({q('usertype')})) WHEN 'subscriber' THEN 'member' "
                  f"WHEN 'customer' THEN 'casual' ELSE lower(trim({q('usertype')})) END")
        return (f"try_cast({q('starttime')} AS TIMESTAMP) AS started_at, "
                f"try_cast({q('stoptime')} AS TIMESTAMP) AS ended_at, "
                f"nullif(trim({q('start station id')}), '') AS start_station_id, "
                f"{member} AS member_casual, 'unknown' AS rideable_type, 'old' AS layout")
    rideable = f"{q('rideable_type')}" if "rideable_type" in norm else "'unknown'"
    return (f"try_cast({q('started_at')} AS TIMESTAMP) AS started_at, "
            f"try_cast({q('ended_at')} AS TIMESTAMP) AS ended_at, "
            f"nullif(trim({q('start_station_id')}), '') AS start_station_id, "
            f"lower(trim({q('member_casual')})) AS member_casual, "
            f"coalesce({rideable}, 'unknown') AS rideable_type, 'new' AS layout")


def harmonize(force: bool = False) -> dict:
    MONTHLY_DIR.mkdir(parents=True, exist_ok=True)
    files = _load_quality().get("download", {}).get("files", {})
    if not all(m in files for m in file_months()):
        files = {m: k for m, (k, _) in list_bucket().items()}
    con = duckdb.connect()
    layouts = {}
    for m in sorted(file_months(), reverse=True):
        out = MONTHLY_DIR / f"trips_{m}.parquet"
        src = RAW_DIR / files[m]
        if out.exists() and not force:
            continue
        work = INTERIM_DIR / f"_extract_{m}"
        work.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                csvs = [n for n in z.namelist() if n.lower().endswith(".csv") and "__macosx" not in n.lower()]
                if len(csvs) != 1:
                    raise RuntimeError(f"{src.name}: expected 1 csv, found {csvs}")
                z.extract(csvs[0], work)
                csv = work / csvs[0]
        else:
            csv = src
        rel = con.sql(f"SELECT * FROM read_csv('{_sql_path(csv)}', all_varchar=true, header=true) LIMIT 0")
        sel = _unified_select(rel.columns)
        con.sql(f"COPY (SELECT {sel} FROM read_csv('{_sql_path(csv)}', all_varchar=true, header=true)) "
                f"TO '{_sql_path(out)}' (FORMAT parquet)")
        layouts[m] = "old" if "starttime" in [c.strip().lower() for c in rel.columns] else "new"
        shutil.rmtree(work, ignore_errors=True)
        print(f"harmonized {m} ({layouts[m]} layout)")
    if layouts:
        q = _load_quality().get("layouts", {})
        q.update(layouts)
        _save_quality({"layouts": dict(sorted(q.items()))})
    return layouts


# --------------------------------------------------------------- 3. aggregate
def aggregate() -> pd.DataFrame:
    """Hourly counts in DuckDB; each cleaning rule's removals logged in order."""
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    glob = _sql_path(MONTHLY_DIR / "trips_*.parquet")
    con.sql(f"CREATE VIEW trips_unified AS SELECT * FROM read_parquet('{glob}')")
    start, end_excl = START.strftime("%Y-%m-%d %H:%M:%S"), (END + pd.Timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    dur = "(ended_at - started_at)"
    # rules applied sequentially; each row counted under the first rule it fails
    rules = [
        ("unparseable started_at", "started_at IS NULL"),
        ("started_at outside 2022-01-01..2026-09-30", f"started_at < TIMESTAMP '{start}' OR started_at >= TIMESTAMP '{end_excl}'"),
        ("null start_station_id", "start_station_id IS NULL"),
        ("missing/unparseable ended_at", "ended_at IS NULL"),
        ("duration < 1 minute (incl. negative)", f"{dur} < INTERVAL 1 MINUTE"),
        ("duration > 24 hours", f"{dur} > INTERVAL 24 HOUR"),
    ]
    case = "CASE " + " ".join(f"WHEN {cond} THEN {i}" for i, (_, cond) in enumerate(rules)) + " ELSE -1 END"
    counts = con.sql(f"SELECT {case} AS rule, count(*) AS n FROM trips_unified GROUP BY 1").df()
    total = int(counts.n.sum())
    by_rule = dict(zip(counts.rule, counts.n))
    removed = {name: int(by_rule.get(i, 0)) for i, (name, _) in enumerate(rules)}
    kept = int(by_rule.get(-1, 0))
    other_member = con.sql(f"SELECT member_casual, count(*) n FROM trips_unified WHERE ({case}) = -1 "
                           f"AND member_casual NOT IN ('member','casual') GROUP BY 1").df()
    hourly = con.sql(f"""
        SELECT date_trunc('hour', started_at) AS ds,
               count(*) AS y,
               count(*) FILTER (WHERE member_casual = 'member') AS y_member,
               count(*) FILTER (WHERE member_casual = 'casual') AS y_casual
        FROM trips_unified
        WHERE ({case}) = -1
        GROUP BY 1 ORDER BY 1""").df()
    per_year = con.sql(f"SELECT year(started_at) yr, count(*) n FROM trips_unified WHERE ({case}) = -1 GROUP BY 1 ORDER BY 1").df()
    qual = {"rows_total": total, "rows_kept": kept, "rows_removed_by_rule": removed,
            "kept_trips_by_year": dict(zip(per_year.yr.astype(str), per_year.n.astype(int))),
            "kept_member_casual_other": dict(zip(other_member.member_casual.astype(str), other_member.n.astype(int))),
            "monthly_parquet_bytes": int(sum(p.stat().st_size for p in MONTHLY_DIR.glob("trips_*.parquet")))}
    print(f"aggregate: {total:,} raw rows, {kept:,} kept; removed: {removed}")
    df = finalize(hourly, qual)
    df.to_parquet(TRIPS_HOURLY, index=False)
    return df


# ---------------------------------------------------------------- 4. finalize
def dst_hours(ds: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (spring_forward_nonexistent, fall_back_ambiguous) for tz-naive local hours."""
    spring = pd.Series(ds).dt.tz_localize(TZ, nonexistent="NaT", ambiguous=True).isna().to_numpy()
    fall = pd.Series(ds).dt.tz_localize(TZ, nonexistent="shift_forward", ambiguous="NaT").isna().to_numpy()
    return spring, fall


def flag_outages(y: pd.Series, ds: pd.Series) -> np.ndarray:
    """Runs of >= OUTAGE_MIN_RUN consecutive zero hours inside the daytime window of one day."""
    day = (ds.dt.hour >= DAY_START) & (ds.dt.hour < DAY_END)
    zero = (y == 0) & day
    # run id changes whenever the zero-daytime condition breaks or the calendar day changes
    key = (zero != zero.shift()).cumsum().astype(str) + "_" + ds.dt.date.astype(str)
    run_len = zero.groupby(key).transform("sum")
    return (zero & (run_len >= OUTAGE_MIN_RUN)).to_numpy()


def finalize(hourly: pd.DataFrame, qual: dict | None = None) -> pd.DataFrame:
    full = pd.DatetimeIndex(pd.date_range(START, END, freq="h"), name="ds")
    df = hourly.set_index("ds").reindex(full)
    missing_hours = int(df["y"].isna().sum())
    df = df.fillna(0).astype(float).reset_index()

    spring, fall = dst_hours(df["ds"])
    for c in TARGETS:  # fall-back hour holds two clock hours of trips -> halve
        df.loc[fall, c] = df.loc[fall, c] / 2
        df.loc[spring, c] = np.nan  # spring-forward hour does not exist -> interpolate
        df[c] = df[c].interpolate(method="linear", limit_area="inside")
    df["is_dst"] = (spring | fall).astype(int)

    df["is_outage"] = flag_outages(df["y"], df["ds"]).astype(int)
    # training-only imputation: seasonal naive (same hour last week), stepping back
    # further weeks if that hour was also an outage. Never use y_train for scoring.
    y_train = df["y"].where(df["is_outage"] == 0)
    for _ in range(4):
        y_train = y_train.fillna(y_train.shift(168))
    df["y_train"] = y_train.fillna(df["y"])

    outage_hours = int(df["is_outage"].sum())
    outage_days = sorted({str(d) for d in df.loc[df.is_outage == 1, "ds"].dt.date})
    if qual is not None:
        qual.update({"n_hours": len(df), "hours_missing_in_aggregate_set_to_0": missing_hours,
                     "dst_spring_hours_interpolated": int(spring.sum()), "dst_fall_hours_halved": int(fall.sum()),
                     "outage_hours": outage_hours, "outage_days": outage_days,
                     "y_nan": int(df["y"].isna().sum())})
        _save_quality({"aggregate": qual})
    print(f"finalize: {len(df):,} hours, {missing_hours} empty hours -> 0, "
          f"{int(spring.sum())} spring + {int(fall.sum())} fall DST hours, {outage_hours} outage hours")
    return df


# ------------------------------------------------------------------- 5. merge
def merge() -> pd.DataFrame:
    """Join external features from src/features.py (Devansh) onto the trip series."""
    from src.features import build_external_features  # owned by Devansh; do not edit here

    trips = pd.read_parquet(TRIPS_HOURLY)
    ext = build_external_features(pd.DatetimeIndex(trips["ds"]))
    ext = ext.reset_index() if "ds" not in ext.columns else ext
    ext = ext.drop(columns=[c for c in ext.columns if c in trips.columns and c != "ds"])
    df = trips.merge(ext, on="ds", how="left", validate="one_to_one")
    assert len(df) == len(trips), "merge changed row count"
    assert df["y"].notna().all(), "NaN in target"
    nan_ext = {c: int(v) for c, v in df.isna().sum().items() if v}
    df.to_parquet(HOURLY, index=False)
    _save_quality({"merge": {"rows": len(df), "columns": list(df.columns), "nan_by_column": nan_ext}})
    print(f"merge: {HOURLY} {df.shape}, NaN columns: {nan_ext or 'none'}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["download", "harmonize", "aggregate", "merge", "all"], default="all")
    ap.add_argument("--force", action="store_true", help="rebuild monthly parquet files")
    a = ap.parse_args()
    if a.step in ("download", "all"):
        download()
    if a.step in ("harmonize", "all"):
        harmonize(force=a.force)
    if a.step in ("aggregate", "all"):
        aggregate()
    if a.step in ("merge", "all"):
        try:
            merge()
        except ImportError as e:
            print(f"merge skipped: src.features not available yet ({e})")


if __name__ == "__main__":
    main()
