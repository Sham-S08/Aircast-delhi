"""XGBoost Forecasting Model"""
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

def train_xgboost():
    print("Loading feature data...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # 1. Time-based split
    train_df = df[df['timestamp'] < '2020-01-01']
    test_df = df[df['timestamp'] >= '2020-01-01'].copy()
    
    # 2. Define features to use (Everything except the target and text columns)
    features = [
        'hour', 'day_of_week', 'month', 'is_winter',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_24h', 'pm25_lag_48h',
        'pm25_roll_mean_6h', 'pm25_roll_max_6h', 
        'pm25_roll_mean_24h', 'pm25_roll_max_24h'
    ]
    
    X_train = train_df[features]
    y_train = train_df[TARGET_COL]
    X_test = test_df[features]
    y_test = test_df[TARGET_COL]

    print(f"Training on {len(X_train)} rows...")
    
    # 3. Train XGBoost
    model = xgb.XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )
    
    # 4. Evaluate
    print("Evaluating on 2020 test data...")
    y_pred = model.predict(X_test)
    test_df['predicted_pm25_xgb'] = y_pred
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n--- XGBoost Results (24h Horizon) ---")
    print(f"RMSE: {rmse:.2f} µg/m³")
    print(f"MAE:  {mae:.2f} µg/m³")
    print(f"R²:   {r2:.4f}")
    
    print("\n--- Sample Predictions (First 5 rows of 2020) ---")
    print(test_df[['timestamp', 'station_name', TARGET_COL, 'predicted_pm25_xgb']].head())
    
    # 5. Save the model
    model_path = ARTIFACTS / "xgboost_v1.json"
    model.save_model(model_path)
    print(f"\nModel saved to {model_path}")

if __name__ == "__main__":
    train_xgboost()