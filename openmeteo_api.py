"""
openmeteo.py - Open-Meteo API client (weather + air quality) -> pandas DataFrames.

    import openmeteo as om
    df = om.get_all("2022-08-01", "2026-11-20")   # history, weather + air merged
    new = om.get_latest(past_days=2)              # most recent observed hours

Change city: edit CITY / LAT / LON below, or set them at runtime:
    om.CITY, om.LAT, om.LON = "Islamabad", 33.6844, 73.0479

Test:  python openmeteo.py
Needs: pip install requests pandas
"""
import time
from datetime import date, timedelta

import pandas as pd
import requests

# ------------------------------- CONFIG -------------------------------------
CITY, LAT, LON = "Islamabad", 33.6844, 73.0479
CHUNK_DAYS = 120          # history is requested in pieces of this many days

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"   # history (lags ~5 days)
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"         # used ONLY for past hours
AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
                "apparent_temperature", "precipitation", "rain",
                "pressure_msl", "cloud_cover",
                "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m"]
AIR_VARS = ["us_aqi", "pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
            "sulphur_dioxide", "ozone", "aerosol_optical_depth", "dust", "uv_index"]


# ------------------------------- HELPERS ------------------------------------
def _get(url, params, retries=5):
    """GET with retry/backoff (rate limits and network errors)."""
    for i in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60)
            if r.status_code == 429:               # too many requests: wait, retry
                time.sleep(10 * (i + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            if i == retries - 1:
                raise RuntimeError(f"API failed: {url} -> {e}")
            time.sleep(3 * (i + 1))


def _to_df(payload):
    df = pd.DataFrame(payload["hourly"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.drop_duplicates("time").set_index("time").sort_index()


def _fetch(url, variables, start, end):
    """Fetch [start, end] in chunks; one DataFrame indexed by UTC time."""
    start, end = pd.to_datetime(start).date(), pd.to_datetime(end).date()
    frames, cur = [], start
    while cur <= end:
        stop = min(cur + timedelta(days=CHUNK_DAYS - 1), end)
        print(f"  {url.split('//')[1].split('.')[0]}: {cur} -> {stop}")
        data = _get(url, {"latitude": LAT, "longitude": LON, "timezone": "UTC",
                          "start_date": cur.isoformat(), "end_date": stop.isoformat(),
                          "hourly": ",".join(variables)})
        frames.append(_to_df(data))
        cur = stop + timedelta(days=1)
        time.sleep(1)                              # be polite to the free API
    return pd.concat(frames).loc[lambda d: ~d.index.duplicated()].sort_index()


# ------------------------------ PUBLIC API ----------------------------------
def get_weather(start, end):
    """Historical weather (archive lags ~5 days behind today)."""
    return _fetch(ARCHIVE_URL, WEATHER_VARS, start, end)


def get_air(start, end):
    """Air pollutants + AQI + UV (history starts ~2022-07-29)."""
    return _fetch(AIR_URL, AIR_VARS, start, end)


def get_all(start, end):
    """Weather + air merged: one row per hour, plus a city column."""
    df = get_weather(start, end).join(get_air(start, end), how="outer")
    df["city"] = CITY
    return df


def get_latest(past_days=2):
    """Most recent OBSERVED hours, for hourly ingestion. Returns past hours
    only (future hours are dropped), so no forecast values are used."""
    p = {"latitude": LAT, "longitude": LON, "timezone": "UTC",
         "past_days": past_days, "forecast_days": 1}
    w = _to_df(_get(FORECAST_URL, {**p, "hourly": ",".join(WEATHER_VARS)}))
    a = _to_df(_get(AIR_URL, {**p, "hourly": ",".join(AIR_VARS)}))
    df = w.join(a, how="outer")
    df["city"] = CITY
    return df[df.index <= pd.Timestamp.now(tz="UTC")]


# --------------------------------- TEST -------------------------------------
if __name__ == "__main__":
    pd.set_option("display.max_columns", None, "display.width", 200)
    end = date.today() - timedelta(days=7)
    df = get_all(end - timedelta(days=30), end)
    print(f"\nHistory sample: {df.shape}")
    print(df.head(3))
    print("\nMissing % per column:\n", (df.drop(columns='city').isna().mean() * 100).round(1))
    print("\nLatest hours:\n", get_latest(1).tail(3))