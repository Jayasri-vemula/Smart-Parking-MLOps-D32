"""FastAPI service for Smart Parking Capacity Risk Prediction."""
from pathlib import Path
import sys
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from feature_engineering import create_features  # noqa: E402

MODEL_PATH = ROOT / "models" / "Parking_Model_V2.joblib"
model = joblib.load(MODEL_PATH)
app = FastAPI(title="Smart Parking Capacity Risk Prediction", version="1.0.0")


class ParkingInput(BaseModel):
    occupancy: int = Field(ge=0, le=100, description="Current occupancy percentage")
    arrivals: int = Field(ge=0)
    visitors: int = Field(ge=0)
    departures: int = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "healthy", "model": "Parking_Model_V2"}


@app.post("/predict")
def predict(data: ParkingInput):
    input_frame = pd.DataFrame([data.model_dump()])
    prediction = int(model.predict(create_features(input_frame))[0])
    probability = float(model.predict_proba(create_features(input_frame))[0][1])
    return {
        "prediction": "At Risk" if prediction == 1 else "Normal",
        "risk_value": prediction,
        "risk_probability": round(probability, 4),
    }
