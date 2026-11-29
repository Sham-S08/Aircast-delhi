"""Persistence Baseline Model"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

try:
    from src.config import DATA_PROCESSED, TARGET_COL
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, TARGET_COL

def evaluate_baseline():
    print("Loading feature data...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # 1. Time-based split (Train: 2018-2019, Test: 2020)
    print("Splitting data by time (no random shuffling)...")
    train_df = df[df['timestamp'] < '2020-01-01']
    test_df = df[df['timestamp'] >= '2020-01-01'].copy()
    
    print(f"Train size: {len(train_df)} rows, Test size: {len(test_df)} rows")
    
    # 2. Make Predictions
    # Persistence baseline for 24h horizon = PM2.5 from 24 hours ago
    # We already created this feature in Step 4! It's called 'pm25_lag_24h'
    test_df['predicted_pm25'] = test_df['pm25_lag_24h']
    
    # Drop any rows where actual or predicted is NaN just in case
    eval_df = test_df.dropna(subset=[TARGET_COL, 'predicted_pm25'])
    
    y_true = eval_df[TARGET_COL]
    y_pred = eval_df['predicted_pm25']
    
    # 3. Calculate Metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print("\n--- Baseline Results (24h Horizon) ---")
    print(f"RMSE: {rmse:.2f} µg/m³")
    print(f"MAE:  {mae:.2f} µg/m³")
    print(f"R²:   {r2:.4f}")
    
    # 4. Quick check on a severe winter day (e.g., Diwali 2020 or late Dec 2020)
    print("\n--- Sample Predictions (First 5 rows of 2020) ---")
    print(eval_df[['timestamp', 'station_name', TARGET_COL, 'predicted_pm25']].head())

if __name__ == "__main__":
    evaluate_baseline()