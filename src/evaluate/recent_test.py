"""Backtest the 24h model on recent 2025-2026 winter data."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from src.config import DATA_RAW, ARTIFACTS, TIMEZONE
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_RAW, ARTIFACTS, TIMEZONE

def run_backtest():
    print("1. Loading recent Kaggle data...")
    # Load the new data
    df = pd.read_csv(DATA_RAW / "recent_caaqms_hourly.csv",low_memory=False)
    stations = pd.read_csv(DATA_RAW / "recent_stations.csv",low_memory=False)
    
    # Standardize column names
    df.columns = [c.lower().strip() for c in df.columns]
    
    # Convert timestamps and map station names
    # Convert timestamps and ensure they are in IST
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    if df['timestamp'].dt.tz is None:
        df['timestamp'] = df['timestamp'].dt.tz_localize(TIMEZONE, ambiguous='NaT', nonexistent='NaT')
    else:
        df['timestamp'] = df['timestamp'].dt.tz_convert(TIMEZONE)
    
    # Map station_id to station_name
    id_to_name = dict(zip(stations['station_id'], stations['station_name']))
    df['station_name'] = df['station_id'].map(id_to_name)
    
    # Rename to match our pipeline
    df = df.rename(columns={'pm25': 'pm25', 'wind_speed': 'wind_speed', 'wind_direction': 'wind_dir', 'temperature': 'temp'})
    
    print("2. Filtering for Winter 2025-2026 (Nov 1 - Jan 31)...")
    df = df[(df['timestamp'] >= '2025-11-01') & (df['timestamp'] <= '2026-01-31')].copy()
    df = df.sort_values(['station_id', 'timestamp']).reset_index(drop=True)

    print("3. Creating features (Lags, Rolling, Calendar)...")
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.day_of_week
    df['month'] = df['timestamp'].dt.month
    df['is_winter'] = 1
    df['is_diwali'] = df['timestamp'].dt.date.astype(str).isin(['2025-10-20']).astype(int) # Approx 2025 Diwali
    df['is_burning_season'] = ((df['month'] == 11) | ((df['month'] == 10) & (df['timestamp'].dt.day >= 15))).astype(int)
    
    # Wind encoding
    df['wind_sin'] = np.sin(np.radians(df['wind_dir']))
    df['wind_cos'] = np.cos(np.radians(df['wind_dir']))

    # Lags and rolling (grouped by station)
    df['pm25_lag_1h'] = df.groupby('station_id')['pm25'].shift(1)
    df['pm25_lag_3h'] = df.groupby('station_id')['pm25'].shift(3)
    df['pm25_lag_24h'] = df.groupby('station_id')['pm25'].shift(24)
    df['pm25_lag_48h'] = df.groupby('station_id')['pm25'].shift(48)
    
    df['pm25_roll_mean_6h'] = df.groupby('station_id')['pm25'].transform(lambda x: x.shift(1).rolling(6).mean())
    df['pm25_roll_max_6h'] = df.groupby('station_id')['pm25'].transform(lambda x: x.shift(1).rolling(6).max())
    df['pm25_roll_mean_24h'] = df.groupby('station_id')['pm25'].transform(lambda x: x.shift(1).rolling(24).mean())
    df['pm25_roll_max_24h'] = df.groupby('station_id')['pm25'].transform(lambda x: x.shift(1).rolling(24).max())

    # Target (24 hours ahead)
    df['target_pm25_24h'] = df.groupby('station_id')['pm25'].shift(-24)

    # Add static feature (we don't have fire/road for recent, so we assume 0 or use average)
    df['fire_count_24h'] = 100.0 # Average assumption for recent years
    df['road_density_km_per_sqkm'] = 20.0 # Average assumption

    # Drop rows without lags/target
    df = df.dropna(subset=['pm25_lag_48h', 'target_pm25_24h']).reset_index(drop=True)

    print(f"4. Loaded {len(df)} rows across {df['station_id'].nunique()} stations for testing.")

    print("5. Loading trained 24h model and predicting...")
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS / "xgboost_24h.json")
    
    features = [
        'hour', 'day_of_week', 'month', 'is_winter',
        'is_diwali', 'is_burning_season',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_24h', 'pm25_lag_48h',
        'pm25_roll_mean_6h', 'pm25_roll_max_6h', 
        'pm25_roll_mean_24h', 'pm25_roll_max_24h',
        'temp', 'humidity', 'wind_speed', 'wind_sin', 'wind_cos',
        'fire_count_24h', 'road_density_km_per_sqkm'
    ]
    
    # Ensure all features exist (in case some weather columns are missing in recent data)
    for f in features:
        if f not in df.columns:
            print(f"Warning: {f} missing, filling with 0")
            df[f] = 0

    X = df[features]
    y = df['target_pm25_24h']
    
    preds = model.predict(X)
    
    rmse = np.sqrt(mean_squared_error(y, preds))
    mae = mean_absolute_error(y, preds)
    r2 = r2_score(y, preds)
    
    print("\n--- Backtest Results (Recent Winter 2025-2026) ---")
    print(f"RMSE: {rmse:.2f} µg/m³")
    print(f"MAE:  {mae:.2f} µg/m³")
    print(f"R²:   {r2:.4f}")
    
    # Show one severe day example
    print("\nSample Predictions on a Severe Day:")
    sample = df[df['timestamp'].dt.date == pd.to_datetime('2025-12-15').date()].head(5)
    if len(sample) > 0:
        preds_sample = model.predict(sample[features])
        for i, (idx, row) in enumerate(sample.iterrows()):
            print(f"Time: {row['timestamp']} | Actual: {row['target_pm25_24h']:.1f} | Pred: {preds_sample[i]:.1f}")

if __name__ == "__main__":
    run_backtest()