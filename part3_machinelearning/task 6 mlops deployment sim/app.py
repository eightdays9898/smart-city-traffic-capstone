
import logging, json, math
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)
BASE = Path(__file__).resolve().parent.parent
model = joblib.load(BASE / "models/task4_best_regressor.joblib")
meta = json.loads((BASE / "results/release.json").read_text())
features = meta["features"]
app = FastAPI(title="Traffic prediction mock-up")

class Request(BaseModel):
    features: dict[str, float | str]

@app.get("/health")
def health():
    return {"status": "ok", "version": meta["version"]}

@app.post("/predict")
def predict(request: Request):
    row = request.features
    if set(row) != set(features):
        logger.warning("Invalid feature schema")
        raise HTTPException(422, "Feature names must match model schema")
    for key in features:
        value = row[key]
        if key == "weather_main":
            if not isinstance(value, str) or not value.strip():
                raise HTTPException(422, "Invalid weather category")
        elif not isinstance(value, (int, float)) or not math.isfinite(value):
            raise HTTPException(422, "Invalid numeric feature: " + key)
    try:
        prediction = float(model.predict(pd.DataFrame([row])[features])[0])
        if not math.isfinite(prediction):
            raise ValueError("Nonfinite prediction")
    except (ValueError, TypeError) as exc:
        logger.warning("Rejected prediction input: %s", exc)
        raise HTTPException(422, "Invalid model input") from exc
    logger.info("Prediction served for %s", meta["version"])
    return {"predicted_traffic_volume": prediction,
            "model_version": meta["version"]}
