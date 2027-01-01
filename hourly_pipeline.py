"""
hourly_pipeline.py - fetch recent hours, build features, upsert into Hopsworks.
Needs no local data files, so it also runs on GitHub Actions.
"""
import hopsworks
import pandas as pd
from dotenv import load_dotenv

from Backfill import CITY, clean, get_recent
from features import build_features

FETCH_DAYS = 14      # enough history for the 7-day lags and rolling windows
UPLOAD_HOURS = 72    # re-sends 3 days, so a few missed runs are repaired
MAX_STALE_HOURS = 3  # warn if the newest observed row is older than this

TYPES = {"double": "float64", "float": "float32", "bigint": "int64", "int": "int32"}


def _log_data_quality(data: pd.DataFrame, feats: pd.DataFrame) -> None:
    """Log imputation, trimming, clipping, gaps, and staleness for each hourly run."""
    imputed = {k: v for k, v in data.attrs.get("imputed_per_col", {}).items() if v > 0}
    n_imp_rows = int((data["n_imputed"] > 0).sum()) if "n_imputed" in data.columns else 0
    clipped = data.attrs.get("clipped", {})
    trimmed_lead = data.attrs.get("trimmed_leading_hours", 0)
    trimmed_trail = data.attrs.get("trimmed_trailing_hours", 0)

    print(
        f"[quality] cleaned={len(data)} rows "
        f"({data.index.min()} -> {data.index.max()}) | "
        f"trimmed lead={trimmed_lead}h trail={trimmed_trail}h | "
        f"imputed_rows={n_imp_rows}"
    )
    if imputed:
        print(f"[quality] imputed cells per column: {imputed}")
    if clipped:
        print(f"[quality] negative values clipped to 0: {clipped}")

    # Check if any rows inside the recent upload window are dropped due to unfillable gaps
    recent = feats.tail(UPLOAD_HOURS)
    bad = recent[recent.isna().any(axis=1)]
    if not bad.empty:
        bad_cols = bad.columns[bad.isna().any(axis=0)].tolist()
        print(
            f"[WARNING] Dropping {len(bad)}/{len(recent)} incomplete row(s) in the last "
            f"{UPLOAD_HOURS}h ({bad.index.min()} -> {bad.index.max()}); "
            f"columns with NaN: {bad_cols[:10]}{'...' if len(bad_cols) > 10 else ''}"
        )


def prepare():
    data = clean(get_recent(FETCH_DAYS))
    df = build_features(data)
    df["wind_direction_10m"] = data["wind_direction_10m"]
    _log_data_quality(data, df)

    df = df.dropna().tail(UPLOAD_HOURS).reset_index()
    df.insert(0, "city", CITY)
    df.columns = df.columns.str.lower()

    if not df.empty:
        newest = pd.to_datetime(df["time"].max(), utc=True)
        age_hours = (pd.Timestamp.now(tz="UTC") - newest).total_seconds() / 3600
        if age_hours > MAX_STALE_HOURS:
            print(f"[WARNING] Newest complete row is {age_hours:.1f}h old ({newest}).")
    return df


def main():
    load_dotenv()
    df = prepare()
    if df.empty:
        raise RuntimeError("No complete rows to upload")

    fs = hopsworks.login().get_feature_store()
    fg = fs.get_feature_group("weather_hourly", version=2)

    # a short window can give different number types than the backfill did
    for feature in fg.features:
        if feature.name in df.columns and feature.type in TYPES:
            df[feature.name] = df[feature.name].astype(TYPES[feature.type])

    print(f"Uploading {len(df)} rows ({df['time'].min()} -> {df['time'].max()})")
    fg.insert(df, write_options={"kafka_producer_config": {
        "message.timeout.ms": 600000, "request.timeout.ms": 120000}})


if __name__ == "__main__":
    main()