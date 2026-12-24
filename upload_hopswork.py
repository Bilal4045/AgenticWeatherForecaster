"""
upload_hopsworks.py - upload engineered features to the Hopsworks feature store.

Run:
    python Backfill.py          # updates data/clean_<city>.parquet
    python upload_hopsworks.py
"""
import hopsworks
from dotenv import load_dotenv

from Backfill import CITY, load_clean
from features import build_features

FG_NAME = "weather_hourly"
FG_VERSION = 2


def prepare():
    clean = load_clean()                      # hourly UTC index named "time"
    df = build_features(clean)

    # not a model input, but needed later to build the wind direction targets
    df["wind_direction_10m"] = clean["wind_direction_10m"]

    df = df.dropna().reset_index()            # drops the first week (no lags yet)
    df.insert(0, "city", CITY)
    df.columns = df.columns.str.lower()
    return df


def main():
    load_dotenv()                             # reads HOPSWORKS_API_KEY from .env
    df = prepare()
    print(f"Uploading {len(df)} rows, {df.shape[1]} columns "
          f"({df['time'].min()} -> {df['time'].max()})")

    project = hopsworks.login()               # uses HOPSWORKS_API_KEY if set
    fs = project.get_feature_store()

    fg = fs.get_or_create_feature_group(
        name=FG_NAME,
        version=FG_VERSION,
        description="Hourly weather and air quality features",
        primary_key=["city", "time"],
        event_time="time",
        time_travel_format="HUDI",
        stream=True,
    )
    fg.insert(df)                             # same city + time is updated, not duplicated
    print("Upload submitted. Check the materialization job in the Hopsworks UI.")


if __name__ == "__main__":
    main()