"""Train XGBoost models for 6h, 24h, and 72h horizons."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from src.config import DATA_PROCESSED, TARGET_COL, ARTIFACTS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, TARGET_COL, ARTIFACTS

def train_models():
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

    # Loop through horizons
    for horizon in [6, 24, 72]:
        print(f"\n" + "="*50)
        print(f"Training Model for {horizon}-Hour Horizon")
        print("="*50)
        
        target_col = f'target_pm25_{horizon}h'
        
        # Drop rows where the specific target is missing (e.g., at the end of the dataset)
        horizon_train = train_df.dropna(subset=[target_col])
        horizon_test = test_df.dropna(subset=[target_col])
        
        X_train = horizon_train[features]
        y_train = horizon_train[target_col]
        X_test = horizon_test[features]
        y_test = horizon_test[target_col]

        model = xgb.XGBRegressor(
            n_estimators=200, learning_rate=0.05, max_depth=6, random_state=42, n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        print(f"Results for {horizon}h Horizon:")
        print(f"RMSE: {rmse:.2f} µg/m³")
        print(f"MAE:  {mae:.2f} µg/m³")
        print(f"R²:   {r2:.4f}")
        
        model_path = ARTIFACTS / f"xgboost_{horizon}h.json"
        model.save_model(model_path)
        print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_models()