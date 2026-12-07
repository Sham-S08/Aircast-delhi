"""LightGBM Forecasting Model (24h Horizon)"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from src.config import DATA_PROCESSED, ARTIFACTS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, ARTIFACTS

def train_lightgbm():
    print("Loading feature data...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    train_df = df[df['timestamp'] < '2019-11-01']
    test_df = df[(df['timestamp'] >= '2019-11-01') & (df['timestamp'] < '2020-03-01')].copy()
    
    features = [
        'hour', 'day_of_week', 'month', 'is_winter',
        'is_diwali', 'is_burning_season',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_24h', 'pm25_lag_48h',
        'pm25_roll_mean_6h', 'pm25_roll_max_6h', 
        'pm25_roll_mean_24h', 'pm25_roll_max_24h',
        'temp', 'humidity', 'wind_speed', 'wind_sin', 'wind_cos',
        'fire_count_24h', 'road_density_km_per_sqkm'
    ]
    
    X_train = train_df[features]
    y_train = train_df['target_pm25_24h']
    X_test = test_df[features]
    y_test = test_df['target_pm25_24h']

    print(f"Training LightGBM on {len(X_train)} rows...")
    model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- LightGBM Results (24h Horizon) ---")
    print(f"RMSE: {rmse:.2f} µg/m³")
    print(f"MAE:  {mae:.2f} µg/m³")
    print(f"R²:   {r2:.4f}")
    
    model.booster_.save_model(str(ARTIFACTS / "lightgbm_24h.txt"))
    print(f"Model saved to {ARTIFACTS / 'lightgbm_24h.txt'}")

if __name__ == "__main__":
    train_lightgbm()