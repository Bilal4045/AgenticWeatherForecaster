"""
backfill.py - Step 2: build AND keep updated the historical dataset for EDA,
feature engineering and model training.

What it does (run it any time - every run brings the data up to date)
  1. Archive part: hourly weather + air history from the Open-Meteo archive APIs.
     The archive lags ~6 days, so it ends around 6 days ago. Re-runs only
     download what is new.                         -> data/raw_<city>.parquet
  2. Recent part: the last ~6 days the archive does not have yet are filled with
     PAST hours from the Open-Meteo forecast endpoint (observed/analysis values;
     future hours are dropped, so no forecast values are used).
     Each run refreshes it, and as the archive catches up its values replace these.
  3. Cleans everything into one regular hourly table (documented imputation)
                                                   -> data/clean_<city>.parquet
  4. Prints a quality report.

This file is self-contained: it does not need openmeteo_api.py.

Use in later steps (EDA, features):
    from backfill import load_clean
    df = load_clean()

Run / update:
    pip install requests pandas pyarrow
    python backfill.py
"""
import os
from datetime import date, timedelta

import pandas as pd

import time

import requests

# ------------------------------- CONFIG -------------------------------------
CITIES = {"Lahore": (31.5497, 74.3436), "Islamabad": (33.6844, 73.0479)}
CITY = "Islamabad"                     # <- change here to switch city
START = "2022-08-01"                # air-quality history starts ~2022-07-29
DATA_DIR = "data"

LAT, LON = CITIES[CITY]

RAW_PATH = f"{DATA_DIR}/raw_{CITY.lower()}.parquet"
CLEAN_PATH = f"{DATA_DIR}/clean_{CITY.lower()}.parquet"

# Imputation strategy (document this in your report)
CIRCULAR = ["wind_direction_10m"]            # angle: forward-fill short gaps only
ZERO_FILL = ["precipitation", "rain"]        # no data -> assume no rain (flagged)
MAX_INTERP_HOURS = 6                         # longest gap we will interpolate
MAX_FFILL_HOURS = 3
# Physically cannot be negative (model artefacts are clipped to 0)
NONNEGATIVE = ["precipitation", "rain", "pm2_5", "pm10", "carbon_monoxide",
               "nitrogen_dioxide", "sulphur_dioxide", "ozone", "dust",
               "aerosol_optical_depth", "uv_index"]

# Physically sensible ranges, used only to FLAG bad values
RANGES = {
    "temperature_2m": (-10, 55), "relative_humidity_2m": (0, 100),
    "precipitation": (0, 300), "wind_speed_10m": (0, 150),
    "wind_direction_10m": (0, 360), "pressure_msl": (950, 1070),
    "us_aqi": (0, 500), "pm2_5": (0, 1500), "pm10": (0, 2000),
    "uv_index": (0, 16), "ozone": (0, 600),
}


# ------------------------------ OPEN-METEO API ------------------------------
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"   # used ONLY for past hours
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
CHUNK_DAYS = 120

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
                "apparent_temperature", "precipitation", "rain",
                "pressure_msl", "cloud_cover",
                "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m"]
AIR_VARS = ["us_aqi", "pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
            "sulphur_dioxide", "ozone", "aerosol_optical_depth", "dust", "uv_index"]


def _get(url, params, retries=5):
    """GET with retry/backoff (handles rate limits and network errors)."""
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(10 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if i == retries - 1:
                raise RuntimeError(f"API failed: {url} -> {e}")
            time.sleep(3 * (i + 1))


def _fetch(url, variables, start, end):
    """Fetch [start, end] in chunks; returns one DataFrame indexed by UTC time."""
    start, end = pd.to_datetime(start).date(), pd.to_datetime(end).date()
    frames, cur = [], start
    while cur <= end:
        stop = min(cur + timedelta(days=CHUNK_DAYS - 1), end)
        print(f"  {url.split('//')[1].split('.')[0]}: {cur} -> {stop}")
        data = _get(url, {"latitude": LAT, "longitude": LON, "timezone": "UTC",
                          "start_date": cur.isoformat(), "end_date": stop.isoformat(),
                          "hourly": ",".join(variables)})
        frames.append(pd.DataFrame(data["hourly"]))
        cur = stop + timedelta(days=1)
        time.sleep(1)
    df = pd.concat(frames, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.drop_duplicates("time").set_index("time").sort_index()


def get_all(start, end):
    """Weather + air merged into one row per hour."""
    df = _fetch(WEATHER_URL, WEATHER_VARS, start, end).join(
        _fetch(AIR_URL, AIR_VARS, start, end), how="outer")
    df["city"] = CITY
    return df


def get_recent(past_days=14):
    """Past hours from the forecast endpoint (fills the archive lag).
    Future hours are dropped, so no forecast values are used."""
    p = {"latitude": LAT, "longitude": LON, "timezone": "UTC",
         "past_days": past_days, "forecast_days": 1}
    w = _get(FORECAST_URL, {**p, "hourly": ",".join(WEATHER_VARS)})
    a = _get(AIR_URL, {**p, "hourly": ",".join(AIR_VARS)})
    parts = []
    for payload in (w, a):
        d = pd.DataFrame(payload["hourly"])
        d["time"] = pd.to_datetime(d["time"], utc=True)
        parts.append(d.set_index("time"))
    df = parts[0].join(parts[1], how="outer")
    df["city"] = CITY
    return df[df.index <= pd.Timestamp.now(tz="UTC").floor("h")].sort_index()


# ------------------------------- DOWNLOAD -----------------------------------
def download_raw() -> pd.DataFrame:
    """Download history. If a raw file exists, only fetch what is new."""
    archive_end = date.today() - timedelta(days=6)
    old = None
    start = START
    if os.path.exists(RAW_PATH):
        old = pd.read_parquet(RAW_PATH)
        start = (old.index.max().date() - timedelta(days=1)).isoformat()
        print(f"Found {RAW_PATH} ({len(old)} rows). Fetching only {start} -> {archive_end}")
    else:
        print(f"Downloading {CITY}: {start} -> {archive_end} (first run, ~1-2 min)")

    new = get_all(start, archive_end)
    raw = new if old is None else pd.concat([old, new])
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    raw.index.name = "time"
    return raw


def fetch_tail(raw: pd.DataFrame) -> pd.DataFrame:
    """Hours after the end of the archive, up to now (the ~6 day gap)."""
    recent = get_recent(14)
    tail = recent[recent.index > raw.index.max()]
    if len(tail) and tail.index.min() > raw.index.max() + pd.Timedelta(hours=1):
        print("WARNING: gap between archive end and recent data; "
              "run again, or increase past_days in get_recent()")
    print(f"Recent hours added from the forecast endpoint (past hours only): {len(tail)}")
    return tail


# --------------------------------- CLEAN ------------------------------------
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Regular hourly index, documented imputation, clipping, leading-gap trim."""
    full = pd.date_range(raw.index.min(), raw.index.max(), freq="h", tz="UTC", name="time")
    df = raw.reindex(full)                      # missing hours become explicit NaN rows
    df["city"] = CITY
    num = [c for c in df.columns if c != "city"]
    before = df[num].isna()

    for c in CIRCULAR:                          # angles: never interpolate linearly
        df[c] = df[c].ffill(limit=MAX_FFILL_HOURS)
    for c in ZERO_FILL:
        df[c] = df[c].fillna(0.0)
    others = [c for c in num if c not in CIRCULAR + ZERO_FILL]
    df[others] = df[others].interpolate(method="time", limit=MAX_INTERP_HOURS,
                                        limit_area="inside")

    filled = before & ~df[num].isna()
    df["n_imputed"] = filled.sum(axis=1).astype("int8")   # imputed cells in this row

    # Air-quality history starts a few days after the weather history:
    # drop the leading rows where any column is still empty.
    ok = df[num].dropna().index
    first_ok, last_ok = ok.min(), ok.max()
    trimmed = int((df.index < first_ok).sum())
    trimmed_end = int((df.index > last_ok).sum())     # latest hour(s) not complete yet
    df = df.loc[first_ok:last_ok].copy()

    # Clip impossible negative values (e.g. ozone < 0 from the model)
    clipped = {}
    for c in NONNEGATIVE:
        n = int((df[c] < 0).sum())
        if n:
            clipped[c] = n
        df[c] = df[c].clip(lower=0)

    # plain dict/int values only, so parquet can store them
    df.attrs = {"imputed_per_col": {k: int(v) for k, v in filled.sum().items()},
                "trimmed_leading_hours": trimmed,
                "trimmed_trailing_hours": trimmed_end, "clipped": clipped}
    return df


# --------------------------------- REPORT -----------------------------------
def report(raw: pd.DataFrame, df: pd.DataFrame) -> None:
    num = [c for c in df.columns if c not in ("city", "n_imputed")]
    print("\n================ QUALITY REPORT ================")
    print(f"city: {CITY}")
    print(f"rows after cleaning: {len(df)} | columns: {df.shape[1]}")
    print(f"range: {df.index.min()} -> {df.index.max()}")
    print(f"duplicate timestamps in raw: {raw.index.duplicated().sum()}")
    print(f"raw rows: {len(raw)}")

    print("\nFirst valid timestamp per column (checks air-quality start date):")
    print(df[num].apply(lambda s: s.first_valid_index()).to_string())

    print(f"archive data up to: {df.attrs.get('archive_end')} | recent hours added from "
          f"forecast endpoint (past hours only): {df.attrs.get('recent_hours')}")
    print(f"\nLeading hours trimmed (air-quality data not available yet): {df.attrs['trimmed_leading_hours']}")
    print(f"Trailing hours trimmed (latest hour not complete yet): {df.attrs['trimmed_trailing_hours']}")
    print(f"Negative values clipped to 0: {df.attrs['clipped'] or 'none'}")

    imp = pd.Series(df.attrs["imputed_per_col"])
    print("\nCells imputed per column (only columns with imputation):")
    print(imp[imp > 0].to_string() if (imp > 0).any() else "  none")
    print(f"rows with at least one imputed cell: {(df['n_imputed'] > 0).sum()}")

    left = df[num].isna().sum()
    print("\nStill missing after cleaning (only columns with gaps):")
    print(left[left > 0].to_string() if (left > 0).any() else "  none")

    print("\nOut-of-range values (flagged, not changed):")
    found = False
    for col, (lo, hi) in RANGES.items():
        n = ((df[col] < lo) | (df[col] > hi)).sum()
        if n:
            found = True
            print(f"  {col}: {n} values outside [{lo}, {hi}]")
    if not found:
        print("  none")

    print("\nSummary (min / mean / max):")
    print(df[num].describe().T[["min", "mean", "max"]].round(2).to_string())


# --------------------------------- HELPERS ----------------------------------
def load_clean() -> pd.DataFrame:
    """Load the cleaned dataset for EDA / features / training."""
    if not os.path.exists(CLEAN_PATH):
        raise FileNotFoundError(f"{CLEAN_PATH} not found. Run: python backfill.py")
    return pd.read_parquet(CLEAN_PATH)


def update_data() -> pd.DataFrame:
    """Bring everything up to date: archive increment + recent hours + clean + save."""
    os.makedirs(DATA_DIR, exist_ok=True)

    raw = download_raw()                         # archive part (authoritative)
    raw.to_parquet(RAW_PATH)

    tail = fetch_tail(raw)                       # last ~6 days, past hours only
    combined = pd.concat([raw, tail])
    combined = combined[~combined.index.duplicated(keep="first")].sort_index()
    combined.index.name = "time"

    df = clean(combined)
    df.attrs["archive_end"] = str(raw.index.max())
    df.attrs["recent_hours"] = int((df.index > raw.index.max()).sum())
    report(combined, df)
    df.to_parquet(CLEAN_PATH)
    print(f"\nSaved: {RAW_PATH}  and  {CLEAN_PATH}")
    return df


if __name__ == "__main__":
    pd.set_option("display.max_columns", None, "display.width", 200)
    update_data()