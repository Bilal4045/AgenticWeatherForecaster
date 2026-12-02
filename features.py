
import json

import numpy as np
import pandas as pd

from Backfill import CITY, DATA_DIR, load_clean

# ------------------------------- CONFIG -------------------------------------
TZ = "Asia/Karachi"                 # local time for hour/day patterns (UTC+5)
HORIZON = 24                        # forecast 24 hours ahead
RAIN_THRESHOLD = 0.1                # mm/h above this = rain

LAGS = [1, 3, 6, 12, 24, 48, 168]   # hours back (168 = same hour one week ago)
ROLL_WINDOWS = [6, 24, 72]          # hours

TARGET_COLS = ["us_aqi", "temperature_2m", "precipitation",
               "relative_humidity_2m", "uv_index", "wind_speed_10m"]
LAG_VARS = TARGET_COLS + ["pm2_5", "pressure_msl", "cloud_cover", "dew_point_2m"]
ROLL_VARS = TARGET_COLS + ["pm2_5", "pressure_msl"]
DIFF_VARS = ["us_aqi", "temperature_2m", "relative_humidity_2m", "pressure_msl", "pm2_5"]

# not used directly as inputs: duplicate of precipitation, label, flag, raw angle
DROP_COLS = ["rain", "city", "n_imputed", "wind_direction_10m"]
MIN_HISTORY = max(LAGS) + 1         # rows needed to build one complete live feature row


# ------------------------------- FEATURES -----------------------------------
def _cyclical(f, name, values, period):
    """Encode a cycle as sin/cos so the end wraps to the start (hour 23 next to 0)."""
    angle = 2 * np.pi * values / period
    f[f"{name}_sin"] = np.sin(angle)
    f[f"{name}_cos"] = np.cos(angle)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features for every row, using ONLY that row and earlier rows.
    Needs a regular hourly UTC index (backfill.py guarantees it)."""
    f = {}

    # 1) current raw observations
    for c in df.columns:
        if c not in DROP_COLS:
            f[c] = df[c]

    # 2) time features, in LOCAL time
    local = df.index.tz_convert(TZ)
    idx = df.index
    _cyclical(f, "hour", pd.Series(local.hour, index=idx), 24)
    _cyclical(f, "dow", pd.Series(local.dayofweek, index=idx), 7)
    _cyclical(f, "month", pd.Series(local.month, index=idx), 12)
    _cyclical(f, "doy", pd.Series(local.dayofyear, index=idx), 365.25)

    # 3) wind direction is an angle -> sin/cos
    rad = np.deg2rad(df["wind_direction_10m"])
    f["wind_dir_sin"] = np.sin(rad)
    f["wind_dir_cos"] = np.cos(rad)

    # 4) lags: the value N hours ago
    for c in LAG_VARS:
        for lag in LAGS:
            f[f"{c}_lag{lag}"] = df[c].shift(lag)

    # 5) rolling statistics over the last N hours (window ends at the current row)
    for c in ROLL_VARS:
        for w in ROLL_WINDOWS:
            f[f"{c}_roll{w}_mean"] = df[c].rolling(w).mean()
        f[f"{c}_roll24_std"] = df[c].rolling(24).std()
    f["precip_sum24"] = df["precipitation"].rolling(24).sum()
    f["precip_sum72"] = df["precipitation"].rolling(72).sum()

    # 6) rate of change
    for c in DIFF_VARS:
        f[f"{c}_diff3"] = df[c].diff(3)
        f[f"{c}_diff24"] = df[c].diff(24)

    # 7) hours since it last rained (capped at one week)
    rain = df["precipitation"] > RAIN_THRESHOLD
    f["hours_since_rain"] = rain.groupby(rain.cumsum()).cumcount().clip(upper=168)

    # 8) derived
    f["temp_dew_spread"] = df["temperature_2m"] - df["dew_point_2m"]
    f["pm_ratio"] = df["pm2_5"] / df["pm10"].clip(lower=0.1)

    out = pd.DataFrame(f, index=df.index).astype("float64")
    out.index.name = "time"
    return out


# -------------------------------- TARGETS -----------------------------------
def make_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Value 24 hours AFTER each row (shift(-24)). The last 24 rows get NaN:
    they are used for forecasting only, never for training."""
    t = {}
    for c in TARGET_COLS:
        t[f"target_{c}_24h"] = df[c].shift(-HORIZON)

    future_dir = df["wind_direction_10m"].shift(-HORIZON)
    t["target_wind_dir_sin_24h"] = np.sin(np.deg2rad(future_dir))
    t["target_wind_dir_cos_24h"] = np.cos(np.deg2rad(future_dir))
    t["target_wind_direction_10m_24h"] = future_dir        # degrees: for scoring only

    future_p = df["precipitation"].shift(-HORIZON)
    t["target_rain_24h"] = (future_p > RAIN_THRESHOLD).astype(float).where(future_p.notna())

    out = pd.DataFrame(t, index=df.index)
    out.index.name = "time"
    return out


def make_dataset(df: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([build_features(df), make_targets(df)], axis=1)


def feature_columns(ds):
    return [c for c in ds.columns if not c.startswith("target_")]


def target_columns(ds):
    return [c for c in ds.columns if c.startswith("target_")]


def training_rows(ds):
    """Rows that have every feature (drops the first week) and every target
    (drops the newest 24 hours)."""
    return ds.dropna()


# --------------------------------- SPLIT ------------------------------------
def time_split(ds, val_days=180, gap_hours=24):
    """Train on the past, validate on the most recent val_days. A gap of 24h
    keeps training targets from reaching into the validation period."""
    val_start = ds.index.max() - pd.Timedelta(days=val_days)
    train = ds[ds.index < val_start - pd.Timedelta(hours=gap_hours)]
    val = ds[ds.index >= val_start]
    return train, val


# ----------------------------- LIVE (FORECAST AGENT) ------------------------
def latest_feature_row(df: pd.DataFrame) -> pd.DataFrame:
    """Features for the newest hour. Needs at least MIN_HISTORY rows of history."""
    if len(df) < MIN_HISTORY:
        raise ValueError(f"Need >= {MIN_HISTORY} hourly rows, got {len(df)}")
    row = build_features(df).iloc[[-1]]
    if row.isna().any(axis=None):
        raise ValueError("Latest feature row has missing values - check for gaps in the data")
    return row


# ------------------------------ LEAKAGE CHECK -------------------------------
def verify_no_leakage(df, n_checks=5, seed=0):
    """Cut the data at random points. Features for the last kept row must be
    identical whether or not the future rows exist. If not, a feature peeks ahead."""
    full = build_features(df)
    assert not any(c.startswith("target_") for c in full.columns), "target in features!"
    rng = np.random.default_rng(seed)
    bad = []
    for k in rng.integers(MIN_HISTORY + 50, len(df), n_checks):
        part = build_features(df.iloc[:k])
        if not np.allclose(part.iloc[-1].values, full.iloc[k - 1].values, equal_nan=True):
            bad.append(int(k))
    ok = not bad
    print(f"Leakage check ({n_checks} random cut points): {'PASSED' if ok else 'FAILED at rows ' + str(bad)}")
    return ok


# ---------------------------------- RUN -------------------------------------
def run(df):
    pd.set_option("display.width", 200, "display.max_columns", None)
    ds = make_dataset(df)
    feats, targs = feature_columns(ds), target_columns(ds)

    print("\n================ FEATURE REPORT ================")
    print(f"city: {CITY}")
    print(f"input rows: {len(df)} | features: {len(feats)} | targets: {len(targs)}")
    groups = {
        "raw observations": sum(1 for c in feats if c in df.columns),
        "time (sin/cos)": sum(1 for c in feats if c.split('_')[0] in ('hour', 'dow', 'month', 'doy')),
        "wind direction sin/cos": 2,
        "lags": sum('_lag' in c for c in feats),
        "rolling": sum('_roll' in c or c.startswith('precip_sum') for c in feats),
        "rate of change": sum('_diff' in c for c in feats),
    }
    print("feature groups:", groups)

    ok = verify_no_leakage(df)

    tr = training_rows(ds)
    print(f"\nrows usable for training: {len(tr)} (dropped {len(ds) - len(tr)}: "
          f"first {MIN_HISTORY - 1}h have no lags, last {HORIZON}h have no target)")
    train, val = time_split(tr)
    print(f"train: {len(train)} rows  {train.index.min()} -> {train.index.max()}")
    print(f"valid: {len(val)} rows  {val.index.min()} -> {val.index.max()}")
    print(f"gap between them: {HORIZON}h (prevents target overlap)")

    print("\nTop 5 features per target (|correlation|, training rows only):")
    for t in targs:
        if t == "target_wind_direction_10m_24h":
            continue
        with np.errstate(invalid="ignore", divide="ignore"):   # constant columns give NaN, ignore
            corr = train[feats].corrwith(train[t]).abs().sort_values(ascending=False).head(5)
        print(f"  {t}: " + ", ".join(f"{k} ({v:.2f})" for k, v in corr.items()))

    print("\nRain target balance (training): "
          f"{train['target_rain_24h'].mean() * 100:.1f}% of hours are rainy")

    ds.to_parquet(f"{DATA_DIR}/features_{CITY.lower()}.parquet")
    with open(f"{DATA_DIR}/feature_columns.json", "w") as fh:
        json.dump({"features": feats, "targets": targs, "lags": LAGS,
                   "roll_windows": ROLL_WINDOWS, "horizon_hours": HORIZON,
                   "timezone": TZ}, fh, indent=2)
    print(f"\nSaved: {DATA_DIR}/features_{CITY.lower()}.parquet and {DATA_DIR}/feature_columns.json")
    return ds, ok


if __name__ == "__main__":
    run(load_clean())