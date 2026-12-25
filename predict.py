"""predict.py - forecast 24h ahead using the champions in the Hopsworks model registry."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from trains_models import LSTM, TARGETS, degrees

import hopsworks
from dotenv import load_dotenv

FILES = {"lightgbm": "lightgbm.joblib","ridge": "ridge.joblib", "prophet": "prophet.joblib", "lstm": "lstm.pt"}
TOP = {"humidity": 100, "aqi": 500}


def recent_features(fs):
    """Last 7 days of rows from the feature view, on a regular hourly index."""
    fv = fs.get_feature_view("weather_forecast_fv", version=1)
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=7)
    df = fv.get_batch_data(start_time=start.strftime("%Y-%m-%d %H:%M:%S"),
                           read_options={"arrow_flight_config": {"timeout": 900}})
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time").sort_index().asfreq("h")


def download_latest(registry, name):
    """Newest version of a model. (get_model without a version returns version 1.)"""
    model = max(registry.get_models(f"agentweather_{name}"), key=lambda m: m.version)
    return Path(model.download()), model.version


def champion(folder):
    for kind, file in FILES.items():
        if (folder / file).exists():
            return kind
    raise FileNotFoundError(f"No model file in {folder}")


def forecast_value(name, column, folder, data):
    cols = json.loads((folder / "feature_columns.json").read_text())
    row = data[cols].iloc[[-1]]
    if row.isna().any(axis=None):
        raise ValueError("Latest feature row has missing values")
    now = data[column].iloc[-1]
    kind = champion(folder)

    if kind in ("lightgbm", "ridge"):
        pred = joblib.load(folder / FILES[kind]).predict(row)[0]
        if name != "precipitation":          # others predict the change from now
            pred += now
    elif kind == "lstm":
        b = torch.load(folder / FILES[kind], weights_only=False)
        seq = data[b["columns"]].iloc[-b["seq"]:].values.astype("float32")
        if len(seq) < b["seq"] or np.isnan(seq).any():
            raise ValueError(f"Need {b['seq']} complete hours in a row")
        net = LSTM(len(b["columns"]), len(b["calendar_columns"]))
        net.load_state_dict(b["state"])
        net.eval()
        x = torch.tensor((seq - b["mean"]) / b["std"], dtype=torch.float32)[None]
        c = torch.tensor(row[b["calendar_columns"]].values, dtype=torch.float32)
        with torch.no_grad():
            pred = net(x, c).item() * b["y_std"] + b["y_mean"] + now
    else:
        from prophet.serialize import model_from_json
        b = joblib.load(folder / FILES[kind])
        model = model_from_json(b["prophet"])
        t = data.index[-1].tz_localize(None)
        yhat = model.predict(pd.DataFrame({"ds": [t, t + pd.Timedelta(hours=24)]}))["yhat"]
        pred = yhat.iloc[1] + b["phi"] * (now - yhat.iloc[0])

    low = None if name == "temperature" else 0
    return float(np.clip(pred, low, TOP.get(name))), kind, row


def make_forecast(data, registry):
    result = {}
    for name, column in TARGETS.items():
        folder, version = download_latest(registry, name)
        value, kind, row = forecast_value(name, column, folder, data)
        result[name] = {"value": round(value, 2), "model": kind, "version": version}

        if name == "precipitation":
            b = joblib.load(folder / "rain_probability.joblib")
            prob = float(b["model"].predict_proba(row)[0, 1])
            result["rain_probability"] = {"value": round(prob, 2),
                                          "rain_expected": bool(prob >= b["threshold"])}
        if name == "wind":
            b = joblib.load(folder / "wind_direction.joblib")
            angle = degrees(b["sin"].predict(row)[0], b["cos"].predict(row)[0])
            result["wind_direction"] = {"value": round(float(angle), 1)}
    return result


def main():
    load_dotenv()
    project = hopsworks.login()
    data = recent_features(project.get_feature_store())

    last = data.index[-1]
    age = (pd.Timestamp.now(tz="UTC") - last).total_seconds() / 3600
    if age > 3:
        print(f"WARNING: newest data is {age:.0f} hours old. Check the hourly pipeline.")

    result = make_forecast(data, project.get_model_registry())
    when = (last + pd.Timedelta(hours=24)).tz_convert("Asia/Karachi")
    print(f"\nForecast for {when:%d %b %Y, %H:%M} (Pakistan time)")
    for name, info in result.items():
        print(f"{name:18}{info}")


if __name__ == "__main__":
    main()