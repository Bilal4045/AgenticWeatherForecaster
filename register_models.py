"""register_models.py - promote a new champion only if it beats the current one on validation."""
import json
import shutil
import tempfile
from pathlib import Path

import hopsworks
from dotenv import load_dotenv

OUT = Path("models")
NAMES = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind"]
FILES = {
    "lightgbm": "lightgbm.joblib",
    "ridge": "ridge.joblib",
    "prophet": "prophet.joblib",
    "lstm": "lstm.pt",
}
EXTRA = {
    "precipitation": "rain_probability.joblib",
    "wind": "wind_direction.joblib",
}


def get_current_val_rmse(registry, model_name):
    """Return the latest registered champion's validation RMSE, or None if not found."""
    try:
        models = registry.get_models(model_name)
    except Exception:
        return None
    if not models:
        return None
    latest = max(models, key=lambda m: m.version)
    metrics = latest.training_metrics or {}
    val_rmse = metrics.get("val_rmse")
    return float(val_rmse) if val_rmse is not None else None


def main():
    load_dotenv()
    report = json.loads((OUT / "metrics.json").read_text())
    registry = hopsworks.login().get_model_registry()

    for name in NAMES:
        best = report[name]["best_model"]                   # chosen on validation
        val_scores = report[name]["scores"][best]["val"]
        test_scores = report[name]["scores"][best]["test"]
        new_val_rmse = float(val_scores["rmse"])

        model_name = f"agentweather_{name}"
        old_val_rmse = get_current_val_rmse(registry, model_name)

        # Section 5.3: replace only if strictly better on validation (or no champion yet)
        if old_val_rmse is not None and new_val_rmse >= old_val_rmse:
            print(
                f"Skipped {name} ({best}): new val_rmse={new_val_rmse:.4f} "
                f">= current val_rmse={old_val_rmse:.4f}"
            )
            continue

        # Store validation (for promotion & drift checks), test, and baseline metrics
        base_test_rmse = report[name]["scores"]["baseline_24h"]["test"]["rmse"]
        metrics_to_save = {
            "val_rmse": float(val_scores["rmse"]),
            "val_mae": float(val_scores["mae"]),
            "val_r2": float(val_scores["r2"]),
            "rmse": float(test_scores["rmse"]),
            "mae": float(test_scores["mae"]),
            "r2": float(test_scores["r2"]),
            "baseline_rmse": float(base_test_rmse),
            "improvement_pct": float(report[name]["improvement_pct"]),
        }
        if name == "precipitation" and "rain_probability" in report:
            rp = report["rain_probability"]
            metrics_to_save["rain_roc_auc"] = float(rp["roc_auc"])
            metrics_to_save["rain_brier"] = float(rp["brier"])
        if name == "wind" and "wind_direction" in report:
            wd = report["wind_direction"]
            metrics_to_save["wind_angle_error"] = float(wd["mean_angle_error"])

        files = [OUT / name / FILES[best], OUT / "feature_columns.json"]
        shap_file = OUT / name / "shap_importance.csv"
        if shap_file.exists():
            files.append(shap_file)
        if name in EXTRA:
            files.append(OUT / name / EXTRA[name])

        with tempfile.TemporaryDirectory() as folder:
            for file in files:
                shutil.copy(file, folder)
            model = registry.python.create_model(
                name=model_name,
                metrics=metrics_to_save,
                description=f"24h {name} forecast. Champion: {best}",
            )
            model.save(folder)                              # creates a new version

        if old_val_rmse is None:
            print(f"Registered {name} ({best}): val_rmse={new_val_rmse:.4f} (initial champion)")
        else:
            print(
                f"Promoted {name} ({best}): val_rmse={new_val_rmse:.4f} "
                f"< previous={old_val_rmse:.4f}"
            )


if __name__ == "__main__":
    main()