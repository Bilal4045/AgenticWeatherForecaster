"""AgenticWeather: 24h-ahead models for 6 metrics, using PAST data only.

All model inputs and targets come from features.py, so training and live
forecasting share one recipe. (Prophet is univariate: it uses the raw series.)

Three models per metric: Prophet (statistical), LightGBM (classical), LSTM (neural).

    python Backfill.py          # creates/updates data/clean_<city>.parquet
    python trains_models.py
"""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import argparse, json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor, early_stopping
from prophet import Prophet
from prophet.serialize import model_to_json
import hopsworks
from dotenv import load_dotenv
from sklearn.metrics import (brier_score_loss, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from torch import nn

from Backfill import AIR_VARS, WEATHER_VARS, load_clean
from features import HORIZON as H, build_features, make_targets

SEQ = 72
TARGETS = {"aqi": "us_aqi", "temperature": "temperature_2m", "precipitation": "precipitation",
           "humidity": "relative_humidity_2m", "uv_index": "uv_index", "wind": "wind_speed_10m"}
CALM_KMH = 5.0
PARAMS = dict(n_estimators=4000, learning_rate=.01, num_leaves=31, min_child_samples=100,
              subsample=.8, subsample_freq=1, colsample_bytree=.7, reg_lambda=1.0,
              random_state=42, verbosity=-1)
OUT = Path("models")


def split(times):
    """Chronological 70/15/15 with a 24h gap so targets never leak across splits."""
    a, b = times[int(len(times) * .70)], times[int(len(times) * .85)]
    gap = pd.Timedelta(hours=H)
    return times < a - gap, (times >= a) & (times < b - gap), times >= b


def fit_lgbm(model, X, y, tr, va, metric="rmse"):
    model.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric=metric,
              callbacks=[early_stopping(200, verbose=False)])
    return model


# ---------- neural network ----------
def lstm_columns(feats):
    """LSTM inputs, all taken from features.py: hourly observations + calendar."""
    observed = [c for c in WEATHER_VARS + AIR_VARS if c in feats.columns]
    seq = observed + ["wind_dir_sin", "wind_dir_cos"]
    cal = [c for c in feats.columns if c.startswith(("hour_", "dow_", "month_", "doy_"))]
    return seq, cal


class LSTM(nn.Module):
    def __init__(self, n_seq, n_cal):
        super().__init__()
        self.rnn = nn.LSTM(n_seq, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64 + n_cal, 64), nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))

    def forward(self, seq, cal):
        _, (h, _) = self.rnn(seq)
        return self.head(torch.cat([h[-1], cal], 1)).squeeze(1)


def train_lstm(feats, delta, pos, tr, va, epochs):
    torch.manual_seed(42)
    seq_cols, cal_cols = lstm_columns(feats)
    raw = feats[seq_cols].values.astype("float32")
    train_rows = raw[: pos[tr][-1] + 1]                 # scaler fitted on train only
    mean, std = np.nanmean(train_rows, 0), np.nanstd(train_rows, 0) + 1e-6
    data = torch.tensor((raw - mean) / std, dtype=torch.float32)
    c = torch.tensor(feats[cal_cols].values[pos], dtype=torch.float32)
    y_mean, y_std = float(delta[tr].mean()), float(delta[tr].std()) + 1e-6
    y = torch.tensor((delta - y_mean) / y_std, dtype=torch.float32)
    offs, p = torch.arange(-SEQ + 1, 1), torch.tensor(pos)
    model = LSTM(len(seq_cols), len(cal_cols))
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
              "columns": seq_cols, "calendar_columns": cal_cols, "seq": SEQ}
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


def train_metric(df, feats, targets, name, col, epochs):
    target = targets[f"target_{col}_24h"]
    seq_cols, _ = lstm_columns(feats)
    seq_ok = feats[seq_cols].notna().all(axis=1).astype(int).rolling(SEQ).sum() == SEQ
    ok = feats.notna().all(axis=1) & target.notna() & seq_ok
    pos = np.flatnonzero(ok.values)
    X, y, now = feats[ok], target[ok].values, df[col][ok].values
    tr, va, te = split(X.index)
    delta = y - now
    preds, models = {"baseline_24h": now}, {}

    # 1. Statistical: Prophet
    train_end = pos[tr][-1] + H + 1                     # last row the training targets use
    full_pred, models["prophet"] = train_prophet(df[col], train_end)
    preds["prophet"] = full_pred[pos]

    # 2. Classical ML: LightGBM
    rain = name == "precipitation"                      # mostly zeros -> Tweedie on the level
    gbm = LGBMRegressor(objective="tweedie" if rain else "regression", **PARAMS)
    models["lightgbm"] = fit_lgbm(gbm, X, y if rain else delta, tr, va)
    preds["lightgbm"] = gbm.predict(X) + (0 if rain else now)

    # 3. Classical ML: Ridge regression
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(X[tr], (y if rain else delta)[tr])
    models["ridge"] = ridge
    preds["ridge"] = ridge.predict(X) + (0 if rain else now)

    # 4. Neural network: LSTM on the last 72 hours
    p, models["lstm"] = train_lstm(feats, delta, pos, tr, va, epochs)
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
    joblib.dump(models["ridge"], folder / "ridge.joblib")
    torch.save(models["lstm"], folder / "lstm.pt")

    # Explainability: exact linear attribution if Ridge wins, else LightGBM SHAP
    sample = X[te].sample(min(1000, int(te.sum())), random_state=42)
    if best == "ridge":
        x_scaled = ridge.named_steps["standardscaler"].transform(sample)
        sv = x_scaled * ridge.named_steps["ridge"].coef_
    else:
        import shap
        sv = shap.TreeExplainer(gbm).shap_values(sample)
    pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False) \
      .to_csv(folder / "shap_importance.csv", header=["mean_abs_shap"])

    print(f"\n=== {name} ===")
    print(pd.DataFrame({k: {"val_rmse": v["val"]["rmse"], **v["test"]}
                        for k, v in result.items()}).T.round(3))
    print(f"best (by validation): {best} | test RMSE vs baseline: {skill:+.1f}% better")
    return {"best_model": best, "improvement_pct": skill, "scores": result}


# ---------- extra targets ----------
def train_rain_probability(feats, targets):
    """Chance of rain (features.RAIN_THRESHOLD) in the hour 24h ahead."""
    ok = feats.notna().all(axis=1) & targets["target_rain_24h"].notna()
    X, y = feats[ok], targets["target_rain_24h"][ok].astype(int).values
    tr, va, te = split(X.index)
    clf = fit_lgbm(LGBMClassifier(**PARAMS), X, y, tr, va, "binary_logloss")
    prob = clf.predict_proba(X)[:, 1]
    # yes/no threshold chosen on validation only
    threshold = float(max(np.linspace(.05, .6, 56),
                          key=lambda t: f1_score(y[va], prob[va] >= t, zero_division=0)))
    yes = prob[te] >= threshold
    usual = np.full(int(te.sum()), y[tr].mean())
    result = {
        "brier": float(brier_score_loss(y[te], prob[te])),
        "brier_usual_chance": float(brier_score_loss(y[te], usual)),
        "roc_auc": float(roc_auc_score(y[te], prob[te])),
        "threshold": threshold,
        "precision": float(precision_score(y[te], yes, zero_division=0)),
        "recall": float(recall_score(y[te], yes, zero_division=0)),
        "rainy_hours_pct": float(100 * y[te].mean()),
    }
    folder = OUT / "precipitation"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "threshold": threshold}, folder / "rain_probability.joblib")
    return result


def degrees(sin, cos):
    return np.degrees(np.arctan2(sin, cos)) % 360


def angle_error(a, b):
    """Smallest difference between two directions, in degrees."""
    d = np.abs(a - b) % 360
    return np.minimum(d, 360 - d)


def train_wind_direction(df, feats, targets):
    """Predict sin and cos of the direction 24h ahead, then turn them into an angle."""
    names = {"sin": "target_wind_dir_sin_24h", "cos": "target_wind_dir_cos_24h"}
    ok = (feats.notna().all(axis=1) & targets[list(names.values())].notna().all(axis=1)
          & targets["target_wind_speed_10m_24h"].notna())
    X, t = feats[ok], targets[ok]
    tr, va, te = split(X.index)
    models = {k: fit_lgbm(LGBMRegressor(**PARAMS), X, t[col].values, tr, va)
              for k, col in names.items()}
    pred = degrees(models["sin"].predict(X), models["cos"].predict(X))
    true = t["target_wind_direction_10m_24h"].values
    score = te & (t["target_wind_speed_10m_24h"].values >= CALM_KMH)   # direction is noise in calm air
    model_error = angle_error(pred, true)[score]
    base_error = angle_error(df["wind_direction_10m"][ok].values, true)[score]
    result = {"mean_angle_error": float(model_error.mean()),
              "baseline_24h_angle_error": float(base_error.mean()),
              "within_45_degrees_pct": float(100 * (model_error <= 45).mean()),
              "hours_scored": int(score.sum())}
    folder = OUT / "wind"
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, folder / "wind_direction.joblib")
    return result


def load_from_hopsworks():
    """Hourly data and features from the Hopsworks feature view."""
    load_dotenv()
    fs = hopsworks.login().get_feature_store()
    fv = fs.get_feature_view("weather_forecast_fv", version=1)
    df = fv.get_batch_data(read_options={"arrow_flight_config": {"timeout": 900}})
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("time").sort_index().asfreq("h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    df = load_from_hopsworks()
    fc_path = OUT / "feature_columns.json"
    if not fc_path.exists():
        fc_path = Path("data") / "feature_columns.json"
    saved = json.loads(fc_path.read_text())
    cols = saved["features"] if isinstance(saved, dict) else saved   # same order as features.py
    feats, targets = df[cols], make_targets(df)
    print(f"rows: {len(df)} | features: {feats.shape[1]} | {df.index.min()} -> {df.index.max()}")

    OUT.mkdir(exist_ok=True)
    (OUT / "feature_columns.json").write_text(json.dumps(list(feats.columns), indent=2))
    report = {n: train_metric(df, feats, targets, n, c, args.epochs) for n, c in TARGETS.items()}
    report["rain_probability"] = train_rain_probability(feats, targets)
    report["wind_direction"] = train_wind_direction(df, feats, targets)
    for key in ("rain_probability", "wind_direction"):
        print(f"\n=== {key} (test) ===")
        print(pd.Series(report[key]).round(3).to_string())
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()