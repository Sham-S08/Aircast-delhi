"""Spatial Interpolation using Inverse Distance Weighting (IDW)"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist

try:
    from src.config import DATA_PROCESSED, TARGET_COL, STATION_COORDS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, TARGET_COL, STATION_COORDS

def idw_interpolation(df, target_lat, target_lon, power=2):
    """
    Estimate PM2.5 at a target location using IDW.
    Power=2 is standard (inverse square law).
    """
    # Get station coordinates for the stations present in this hour
    coords = np.array([STATION_COORDS.get(station, (np.nan, np.nan)) for station in df['station']])
    
    # Filter out missing coords
    valid_mask = ~np.isnan(coords).any(axis=1)
    df_valid = df[valid_mask]
    coords_valid = coords[valid_mask]
    
    # Calculate distances
    target_coord = np.array([[target_lat, target_lon]])
    distances = cdist(target_coord, coords_valid, metric='euclidean').flatten()
    
    # Avoid division by zero if target is exactly at a station
    distances = np.where(distances == 0, 0.0001, distances)
    
    weights = 1 / (distances ** power)
    estimated_pm25 = np.sum(weights * df_valid[TARGET_COL]) / np.sum(weights)
    
    return estimated_pm25

def test_idw():
    print("Loading data...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # Let's estimate AQI for a famous location: India Gate
    # India Gate is at approx (28.6129, 77.2295)
    india_gate_lat, india_gate_lon = 28.6129, 77.2295
    
    # Pick a severe winter hour (e.g., Nov 15, 2019 at 8 PM)
    target_time = pd.Timestamp("2019-11-15 20:00:00", tz="Asia/Kolkata")
    
    print(f"\nEstimating PM2.5 for India Gate at {target_time}...")
    
    # Get all station readings for that specific hour
    hour_data = df[df['timestamp'] == target_time]
    
    if len(hour_data) == 0:
        print("No data for that hour.")
        return
        
    print(f"Reading from {len(hour_data)} stations in that hour.")
    
    estimated_pm25 = idw_interpolation(hour_data, india_gate_lat, india_gate_lon, power=2)
    print(f"Estimated PM2.5 at India Gate: {estimated_pm25:.2f} µg/m³")
    
    # Find nearest actual station to compare
    coords = np.array([STATION_COORDS.get(s, (np.nan, np.nan)) for s in hour_data['station']])
    valid_mask = ~np.isnan(coords).any(axis=1)
    coords_valid = coords[valid_mask]
    
    if len(coords_valid) > 0:
        dists = cdist([[india_gate_lat, india_gate_lon]], coords_valid).flatten()
        nearest_idx = np.argmin(dists)
        nearest_station = hour_data['station_name'].values[valid_mask][nearest_idx]
        nearest_pm25 = hour_data[TARGET_COL].values[valid_mask][nearest_idx]
        
        print(f"Nearest actual station: {nearest_station} ({nearest_pm25:.2f} µg/m³)")

if __name__ == "__main__":
    test_idw()