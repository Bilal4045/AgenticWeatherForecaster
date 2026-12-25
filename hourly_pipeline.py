"""
hourly_pipeline.py - fetch recent hours, build features, upsert into Hopsworks.
Needs no local data files, so it also runs on GitHub Actions.
"""
import hopsworks
from dotenv import load_dotenv

from Backfill import CITY, clean, get_recent
from features import build_features

FETCH_DAYS = 14      # enough history for the 7-day lags and rolling windows
UPLOAD_HOURS = 72    # re-sends 3 days, so a few missed runs are repaired

TYPES = {"double": "float64", "float": "float32", "bigint": "int64", "int": "int32"}


def prepare():
    data = clean(get_recent(FETCH_DAYS))
    df = build_features(data)
    df["wind_direction_10m"] = data["wind_direction_10m"]
    df = df.dropna().tail(UPLOAD_HOURS).reset_index()
    df.insert(0, "city", CITY)
    df.columns = df.columns.str.lower()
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