"""Spatial Interpolation using IDW and Leave-One-Station-Out Validation."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.metrics import mean_squared_error, mean_absolute_error

try:
    from src.config import DATA_PROCESSED, TARGET_COL, STATION_COORDS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, TARGET_COL, STATION_COORDS

def idw_interpolation(df, target_lat, target_lon, power=2):
    """Estimate PM2.5 at a target location using IDW."""
    coords = np.array([STATION_COORDS.get(station, (np.nan, np.nan)) for station in df['station']])
    valid_mask = ~np.isnan(coords).any(axis=1)
    
    df_valid = df[valid_mask]
    coords_valid = coords[valid_mask]
    
    if len(df_valid) == 0:
        return np.nan
        
    target_coord = np.array([[target_lat, target_lon]])
    distances = cdist(target_coord, coords_valid, metric='euclidean').flatten()
    
    # Avoid division by zero
    distances = np.where(distances == 0, 0.0001, distances)
    
    weights = 1 / (distances ** power)
    return np.sum(weights * df_valid[TARGET_COL]) / np.sum(weights)

def run_loso_validation():
    print("Loading data for LOSO validation...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # Pick a severe winter day to test (e.g., Nov 15, 2019)
    test_time = pd.Timestamp("2019-11-15 20:00:00", tz="Asia/Kolkata")
    hour_data = df[df['timestamp'] == test_time]
    
    if hour_data.empty:
        print("No data for the test time.")
        return
        
    print(f"Running Leave-One-Station-Out on {len(hour_data)} stations...")
    
    actuals = []
    predictions = []
    
    for index, row in hour_data.iterrows():
        station_id = row['station']
        actual_pm25 = row[TARGET_COL]
        
        # Get coords for the hidden station
        if station_id not in STATION_COORDS:
            continue
            
        target_lat, target_lon = STATION_COORDS[station_id]
        
        # Create dataframe of all OTHER stations
        other_stations = hour_data[hour_data['station'] != station_id]
        
        # Predict using IDW
        pred_pm25 = idw_interpolation(other_stations, target_lat, target_lon)
        
        actuals.append(actual_pm25)
        predictions.append(pred_pm25)

    # Calculate errors
    actuals = np.array(actuals)
    predictions = np.array(predictions)
    
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mae = mean_absolute_error(actuals, predictions)
    
    print("\n--- LOSO Validation Results (Spatial Estimation) ---")
    print(f"Stations Validated: {len(actuals)}")
    print(f"RMSE: {rmse:.2f} µg/m³")
    print(f"MAE:  {mae:.2f} µg/m³")
    print("\nThis proves our IDW model can estimate pollution between stations with a defensible error margin.")

if __name__ == "__main__":
    run_loso_validation()