"""AgenticWeather: 24h-ahead models for 6 metrics, using PAST data only.
No weather forecasts from any provider are used as inputs.

Three models for every metric: Prophet (statistical), LightGBM (classical), LSTM (neural).

pip install pyarrow pandas numpy scikit-learn prophet lightgbm torch shap joblib
python trains_models.py
"""
import argparse, json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from prophet import Prophet
from prophet.serialize import model_to_json
from sklearn.metrics import (brier_score_loss, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from torch import nn

H, SEQ = 24, 72
TARGETS = {"aqi": "us_aqi", "temperature": "temperature_2m", "precipitation": "precipitation",
           "humidity": "relative_humidity_2m", "uv_index": "uv_index", "wind": "wind_speed_10m"}
WEATHER = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
           "pressure_msl", "cloud_cover", "dew_point_2m", "apparent_temperature",
           "wind_gusts_10m",
           "wind_u", "wind_v"]
AIR = ["us_aqi", "pm2_5", "pm10", "ozone", "nitrogen_dioxide", "uv_index",
       "carbon_monoxide", "sulphur_dioxide", "dust", "aerosol_optical_depth"]
OUT = Path("models")


# ---------- data: your local parquet ----------
def load_data(paths):
    """Read one or more .parquet files (e.g. weather + air quality) and join them on time."""
    frames = []
    for path in paths:
        f = pd.read_parquet(path)
        for name in ("time", "timestamp", "datetime", "date"):
            if name in f.columns:
                f = f.set_index(name)
                break
        f.index = pd.to_datetime(f.index)
        if "wind_direction_10m" in f.columns and "wind_speed_10m" in f.columns:
            angle = np.radians(f["wind_direction_10m"])   # 359 and 1 degrees are neighbours
            f["wind_u"] = f["wind_speed_10m"] * np.sin(angle)
            f["wind_v"] = f["wind_speed_10m"] * np.cos(angle)
        frames.append(f[[c for c in f.columns if c in WEATHER + AIR]])
    df = pd.concat(frames, axis=1)
    missing = set(WEATHER + AIR) - set(df.columns)
    if missing:
        raise SystemExit(f"parquet is missing columns: {sorted(missing)}")
    df = df.loc[:, ~df.columns.duplicated()][WEATHER + AIR].astype(float).sort_index()
    return df[~df.index.duplicated()].asfreq("h")


# ---------- features (only past values + calendar of the target hour) ----------
def calendar(index):
    t = index + pd.Timedelta(hours=H)
    out = {}
    for name, val, period in [("hour", t.hour, 24), ("doy", t.day_of_year, 365.25)]:
        out[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
        out[f"{name}_cos"] = np.cos(2 * np.pi * val / period)
    return pd.DataFrame(out, index=index)


def tabular(df, col):
    X = calendar(df.index)
    for c in df.columns:
        X[c] = df[c]
    for lag in (1, 3, 6, 24, 48, 168):
        X[f"{col}_lag{lag}"] = df[col].shift(lag)
    for w in (6, 24, 168):
        X[f"{col}_mean{w}"] = df[col].rolling(w).mean()
    X[f"{col}_std24"] = df[col].rolling(24).std()
    # same clock hour as the target, averaged over the last 7 days
    X[f"{col}_same_hour_7d"] = sum(df[col].shift(24 * k) for k in range(7)) / 7
    extra = {}                                  # recent trend of every variable
    for c in df.columns:
        extra[f"{c}_change3"] = df[c].diff(3)
        extra[f"{c}_change24"] = df[c].diff(24)
        extra[f"{c}_avg24"] = df[c].rolling(24).mean()
    return pd.concat([X, pd.DataFrame(extra, index=df.index)], axis=1)


def split(times):
    """Chronological 70/15/15 with a 24h gap so targets never leak across splits."""
    a, b = times[int(len(times) * .70)], times[int(len(times) * .85)]
    gap = pd.Timedelta(hours=H)
    return times < a - gap, (times >= a) & (times < b - gap), times >= b


# ---------- deep learning ----------
class LSTM(nn.Module):
    def __init__(self, n_seq, n_cal):
        super().__init__()
        self.rnn = nn.LSTM(n_seq, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64 + n_cal, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

    def forward(self, seq, cal):
        _, (h, _) = self.rnn(seq)
        return self.head(torch.cat([h[-1], cal], 1)).squeeze(1)


def train_lstm(df, cal, delta, pos, tr, va, epochs):
    torch.manual_seed(42)
    raw = df.values.astype("float32")
    train_rows = raw[: pos[tr][-1] + 1]                 # scaler fitted on train only
    mean, std = np.nanmean(train_rows, 0), np.nanstd(train_rows, 0) + 1e-6
    data = torch.tensor((raw - mean) / std, dtype=torch.float32)
    c = torch.tensor(cal.values[pos], dtype=torch.float32)
    y_mean, y_std = float(delta[tr].mean()), float(delta[tr].std()) + 1e-6
    y = torch.tensor((delta - y_mean) / y_std, dtype=torch.float32)
    offs, p = torch.arange(-SEQ + 1, 1), torch.tensor(pos)
    model = LSTM(raw.shape[1], c.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    def predict(idx):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(data[p[i, None] + offs], c[i]) for i in idx.split(1024)])

    i_tr, i_va = torch.tensor(np.flatnonzero(tr)), torch.tensor(np.flatnonzero(va))
    best, state, bad = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for i in i_tr[torch.randperm(len(i_tr))].split(256):
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(data[p[i, None] + offs], c[i]), y[i])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val = nn.functional.mse_loss(predict(i_va), y[i_va]).item()
        if val < best:
            best, bad = val, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad == 4:
                break
    model.load_state_dict(state)
    pred = predict(torch.arange(len(p))).numpy() * y_std + y_mean
    bundle = {"state": state, "mean": mean, "std": std, "y_mean": y_mean, "y_std": y_std,
              "columns": list(df.columns), "seq": SEQ}
    return pred, bundle


# ---------- statistical: Prophet ----------
def train_prophet(series, train_end):
    """Prophet learns daily/yearly patterns; phi carries today's error into tomorrow."""
    ds = series.index.tz_localize(None) if series.index.tz else series.index
    frame = pd.DataFrame({"ds": ds, "y": series.values})
    model = Prophet(growth="flat", daily_seasonality=True, weekly_seasonality=False,
                    yearly_seasonality=True, uncertainty_samples=0)
    model.fit(frame.iloc[:train_end].dropna())
    error = frame["y"].values - model.predict(frame[["ds"]])["yhat"].values
    now, later = error[: train_end - H], error[H:train_end]
    ok = np.isfinite(now) & np.isfinite(later)
    phi = float(now[ok] @ later[ok] / (now[ok] @ now[ok]))
    ahead = model.predict(pd.DataFrame({"ds": ds + pd.Timedelta(hours=H)}))["yhat"].values
    return ahead + phi * error, {"prophet": model_to_json(model), "phi": phi}


# ---------- training ----------
def scores(y, p):
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mae": float(mean_absolute_error(y, p)), "r2": float(r2_score(y, p))}


def train_metric(df, name, col, epochs):
    X, cal = tabular(df, col), calendar(df.index)
    target = df[col].shift(-H)
    seq_ok = df.notna().all(axis=1).rolling(SEQ).sum() == SEQ
    ok = X.notna().all(axis=1) & target.notna() & seq_ok
    pos = np.flatnonzero(ok.values)
    X, y, now = X[ok], target[ok].values, df[col][ok].values
    tr, va, te = split(X.index)
    delta = y - now
    preds, models = {"baseline_24h": now}, {}

    # 1. Statistical: Prophet
    train_end = pos[tr][-1] + H + 1                     # last row the training targets use
    full_pred, models["prophet"] = train_prophet(df[col], train_end)
    preds["prophet"] = full_pred[pos]

    # 2. Classical ML: LightGBM
    rain = name == "precipitation"                      # mostly zeros -> Tweedie on the level
    yy = y if rain else delta
    gbm = LGBMRegressor(objective="tweedie" if rain else "regression", n_estimators=4000,
                        learning_rate=.01, num_leaves=31, min_child_samples=100,
                        subsample=.8, subsample_freq=1, colsample_bytree=.7,
                        reg_lambda=1.0, verbosity=-1)
    gbm.fit(X[tr], yy[tr], eval_set=[(X[va], yy[va])], eval_metric="rmse",
            callbacks=[early_stopping(200, first_metric_only=False, verbose=False)])
    models["lightgbm"] = gbm
    preds["lightgbm"] = gbm.predict(X) + (0 if rain else now)

    # 3. Neural network: LSTM on the last 72 hours
    p, models["lstm"] = train_lstm(df, cal, delta, pos, tr, va, epochs)
    preds["lstm"] = p + now

    # physical limits
    top = {"humidity": 100, "aqi": 500}.get(name)
    for k in preds:
        preds[k] = np.clip(preds[k], None if name == "temperature" else 0, top)

    result = {k: {"val": scores(y[va], v[va]), "test": scores(y[te], v[te])} for k, v in preds.items()}
    best = min(models, key=lambda k: result[k]["val"]["rmse"])    # choose on val, never test
    base = result["baseline_24h"]["test"]["rmse"]
    skill = 100 * (1 - result[best]["test"]["rmse"] / base) if base else 0.0

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models["prophet"], folder / "prophet.joblib")
    joblib.dump(models["lightgbm"], folder / "lightgbm.joblib")
    torch.save(models["lstm"], folder / "lstm.pt")

    import shap                                         # explainability (LightGBM)
    sample = X[te].sample(min(1000, int(te.sum())), random_state=42)
    sv = shap.TreeExplainer(models["lightgbm"]).shap_values(sample)
    pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False) \
      .to_csv(folder / "shap_importance.csv", header=["mean_abs_shap"])

    print(f"\n=== {name} ===")
    print(pd.DataFrame({k: {"val_rmse": v["val"]["rmse"], **v["test"]}
                        for k, v in result.items()}).T.round(3))
    print(f"best (by validation): {best} | test RMSE vs baseline: {skill:+.1f}% better")
    return {"best_model": best, "improvement_pct": skill, "scores": result}


# ---------- extra targets ----------
RAIN_MM, CALM_KMH = 0.1, 5.0
PARAMS = dict(n_estimators=4000, learning_rate=.01, num_leaves=31, min_child_samples=100,
              subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1.0, verbosity=-1)


def train_rain_probability(df):
    """Chance of at least RAIN_MM in the hour 24h ahead."""
    X = tabular(df, "precipitation")
    future = df["precipitation"].shift(-H)
    ok = X.notna().all(axis=1) & future.notna()
    X, y = X[ok], (future[ok] >= RAIN_MM).astype(int).values
    tr, va, te = split(X.index)
    clf = LGBMClassifier(**PARAMS)
    clf.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="binary_logloss",
            callbacks=[early_stopping(200, first_metric_only=False, verbose=False)])
    prob = clf.predict_proba(X)[:, 1]
    # yes/no threshold chosen on validation only
    threshold = max(np.linspace(.05, .6, 56),
                    key=lambda t: f1_score(y[va], prob[va] >= t, zero_division=0))
    yes = prob[te] >= threshold
    usual = np.full(int(te.sum()), y[tr].mean())
    result = {
        "brier": float(brier_score_loss(y[te], prob[te])),
        "brier_usual_chance": float(brier_score_loss(y[te], usual)),
        "roc_auc": float(roc_auc_score(y[te], prob[te])),
        "threshold": float(threshold),
        "precision": float(precision_score(y[te], yes, zero_division=0)),
        "recall": float(recall_score(y[te], yes, zero_division=0)),
        "rainy_hours_pct": float(100 * y[te].mean()),
    }
    folder = OUT / "precipitation"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "threshold": float(threshold), "rain_mm": RAIN_MM},
                folder / "rain_probability.joblib")
    return result


def degrees(u, v):
    return np.degrees(np.arctan2(u, v)) % 360


def angle_error(a, b):
    """Smallest difference between two directions, in degrees."""
    d = np.abs(a - b) % 360
    return np.minimum(d, 360 - d)


def train_wind_direction(df):
    """Predict the two wind components 24h ahead, then turn them into an angle."""
    X = tabular(df, "wind_speed_10m")
    for c in ("wind_u", "wind_v"):
        for lag in (1, 3, 24, 48):
            X[f"{c}_lag{lag}"] = df[c].shift(lag)
        X[f"{c}_samehour7d"] = sum(df[c].shift(24 * k) for k in range(7)) / 7
    future = df[["wind_u", "wind_v"]].shift(-H)
    ok = X.notna().all(axis=1) & future.notna().all(axis=1)
    X, future, now = X[ok], future[ok], df[ok]
    speed = df["wind_speed_10m"].shift(-H)[ok].values
    tr, va, te = split(X.index)
    models, pred = {}, {}
    for c in ("wind_u", "wind_v"):
        m = LGBMRegressor(**PARAMS)
        m.fit(X[tr], future[c][tr], eval_set=[(X[va], future[c][va])], eval_metric="rmse",
              callbacks=[early_stopping(200, first_metric_only=False, verbose=False)])
        models[c], pred[c] = m, m.predict(X)
    true = degrees(future["wind_u"].values, future["wind_v"].values)
    score = te & (speed >= CALM_KMH)                    # direction is noise in calm air
    model_error = angle_error(degrees(pred["wind_u"], pred["wind_v"]), true)[score]
    base_error = angle_error(degrees(now["wind_u"].values, now["wind_v"].values), true)[score]
    result = {"mean_angle_error": float(model_error.mean()),
              "baseline_24h_angle_error": float(base_error.mean()),
              "within_45_degrees_pct": float(100 * (model_error <= 45).mean()),
              "hours_scored": int(score.sum())}
    folder = OUT / "wind"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, folder / "wind_direction.joblib")
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--data", nargs="+", default=["data/clean_islamabad.parquet"], help="your .parquet file(s)")
    args = ap.parse_args()
    df = load_data(args.data)
    print(df.shape, df.index.min(), df.index.max())
    print("missing %:\n", (df.isna().mean() * 100).round(2))
    OUT.mkdir(exist_ok=True)
    report = {n: train_metric(df, n, c, args.epochs) for n, c in TARGETS.items()}
    for key, train in [("rain_probability", train_rain_probability),
                       ("wind_direction", train_wind_direction)]:
        report[key] = train(df)
        print(f"\n=== {key} (test) ===")
        print(pd.Series(report[key]).round(3).to_string())
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()