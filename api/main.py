"""FastAPI Backend for AirCast Delhi"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

try:
    from src.config import DATA_PROCESSED, ARTIFACTS, TARGET_COL
    from src.aqi import pm25_to_aqi, get_aqi_category, get_health_advice
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import DATA_PROCESSED, ARTIFACTS, TARGET_COL
    from src.aqi import pm25_to_aqi, get_aqi_category, get_health_advice

app = FastAPI(title="AirCast Delhi API")

# Load data and models once when server starts
print("Loading data and models...")
df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")

# Load the 3 models into a dictionary
models = {}
for horizon in [6, 24, 72]:
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS / f"xgboost_{horizon}h.json")
    models[horizon] = model
    
# Define the expected request format
class ForecastRequest(BaseModel):
    station_id: str
    date: str  # Format: "2020-01-01"

@app.get("/")
def read_root():
    return {"message": "Welcome to AirCast Delhi API"}

@app.post("/forecast")
def get_forecast(req: ForecastRequest):
    # 1. Filter data for the requested station and date
    station_df = df[
        (df['station'] == req.station_id) & 
        (df['timestamp'].dt.date.astype(str) == req.date)
    ].sort_values('timestamp')
    
    if station_df.empty:
        raise HTTPException(status_code=404, detail="No data found for this station/date.")
    
    # 2. Predict
    features = [
        'hour', 'day_of_week', 'month', 'is_winter',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_24h', 'pm25_lag_48h',
        'pm25_roll_mean_6h', 'pm25_roll_max_6h', 
        'pm25_roll_mean_24h', 'pm25_roll_max_24h'
    ]
    
    X = station_df[features]
    predictions = model.predict(X)
    
    # 3. Format the output with AQI
    results = []
    for i, (index, row) in enumerate(station_df.iterrows()):
        pred_pm25 = float(predictions[i])
        results.append({
            "timestamp": row['timestamp'].isoformat(),
            "actual_pm25": float(row[TARGET_COL]) if not pd.isna(row[TARGET_COL]) else None,
            "predicted_pm25": round(pred_pm25, 2),
            "predicted_aqi": pm25_to_aqi(pred_pm25),
            "category": get_aqi_category(pred_pm25),
            "advice": get_health_advice(get_aqi_category(pred_pm25))
        })
        
    return {
        "station": req.station_id,
        "date": req.date,
        "forecasts": results
    }

class BestTimeRequest(BaseModel):
    station_id: str
    date: str

@app.get("/hotspots")
def get_hotspots():
    """Returns the ranked list of pollution hotspots."""
    hotspots_path = DATA_PROCESSED / "hotspots.parquet"
    if not hotspots_path.exists():
        raise HTTPException(status_code=404, detail="Hotspot data not generated yet.")
    
    df = pd.read_parquet(hotspots_path)
    # Return as a list of dictionaries for the frontend
    return df.to_dict(orient="records")

@app.post("/best-time")
def get_best_time(req: BestTimeRequest):
    """Finds the cleanest hour of the day for a station."""
    station_df = df[
        (df['station'] == req.station_id) & 
        (df['timestamp'].dt.date.astype(str) == req.date)
    ].sort_values('timestamp')
    
    if station_df.empty:
        raise HTTPException(status_code=404, detail="No data found for this date.")
        
    best_row = station_df.loc[station_df[TARGET_COL].idxmin()]
    worst_row = station_df.loc[station_df[TARGET_COL].idxmax()]
    
    best_pm25 = float(best_row[TARGET_COL])
    worst_pm25 = float(worst_row[TARGET_COL])
    
    improvement = 0.0
    if worst_pm25 > 0:
        improvement = ((worst_pm25 - best_pm25) / worst_pm25) * 100
        
    return {
        "station_id": req.station_id,
        "date": req.date,
        "best_hour": best_row['timestamp'].strftime('%I:%M %p'),
        "best_pm25": round(best_pm25, 2),
        "worst_hour": worst_row['timestamp'].strftime('%I:%M %p'),
        "worst_pm25": round(worst_pm25, 2),
        "exposure_reduction_percent": round(improvement, 1)
    }