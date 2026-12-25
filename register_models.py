"""register_models.py - save each forecast's champion model to the Hopsworks model registry."""
import json
import shutil
import tempfile
from pathlib import Path

import hopsworks
from dotenv import load_dotenv

OUT = Path("models")
NAMES = ["aqi", "temperature", "precipitation", "humidity", "uv_index", "wind"]
FILES = {"lightgbm": "lightgbm.joblib", "ridge": "ridge.joblib", "prophet": "prophet.joblib", "lstm": "lstm.pt"}
EXTRA = {"precipitation": "rain_probability.joblib", "wind": "wind_direction.joblib"}


def main():
    load_dotenv()
    report = json.loads((OUT / "metrics.json").read_text())
    registry = hopsworks.login().get_model_registry()

    for name in NAMES:
        best = report[name]["best_model"]                   # chosen on validation
        files = [OUT / name / FILES[best], OUT / "feature_columns.json"]
        if name in EXTRA:
            files.append(OUT / name / EXTRA[name])

        with tempfile.TemporaryDirectory() as folder:
            for file in files:
                shutil.copy(file, folder)
            model = registry.python.create_model(
                name=f"agentweather_{name}",
                metrics=report[name]["scores"][best]["test"],   # rmse, mae, r2
                description=f"24h {name} forecast. Champion: {best}",
            )
            model.save(folder)                              # creates a new version
        print(f"Registered {name} ({best})")


if __name__ == "__main__":
    main()