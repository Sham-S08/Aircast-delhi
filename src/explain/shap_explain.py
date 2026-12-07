"""SHAP Explainability for the 24h XGBoost model."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
import shap

try:
    from src.config import DATA_PROCESSED, ARTIFACTS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, ARTIFACTS

def explain_model():
    print("Loading data and trained 24h model...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # We will explain a sample of 1000 rows to keep it fast
    test_df = df[df['timestamp'] >= '2020-01-01'].sample(n=1000, random_state=42).copy()
    
    features = [
        'hour', 'day_of_week', 'month', 'is_winter',
        'is_diwali', 'is_burning_season',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_24h', 'pm25_lag_48h',
        'pm25_roll_mean_6h', 'pm25_roll_max_6h', 
        'pm25_roll_mean_24h', 'pm25_roll_max_24h',
        'temp', 'humidity', 'wind_speed', 'wind_sin', 'wind_cos',
        'fire_count_24h', 'road_density_km_per_sqkm'
    ]
    
    X_sample = test_df[features]
    
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS / "xgboost_24h.json")
    
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    
    # Calculate global feature importance
    mean_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'Feature': features,
        'Mean_SHAP_Impact': mean_shap
    }).sort_values(by='Mean_SHAP_Impact', ascending=False)
    
    print("\n--- Global Feature Importance (What drives pollution?) ---")
    print(importance_df.head(5).to_string(index=False))
    
    # Save SHAP values for the API/Dashboard
    shap_df = pd.DataFrame(shap_values, columns=features)
    shap_df['timestamp'] = test_df['timestamp'].values
    shap_df['station'] = test_df['station'].values
    
    output_path = DATA_PROCESSED / "shap_values.parquet"
    shap_df.to_parquet(output_path)
    print(f"\nSaved SHAP explanations to {output_path}")

if __name__ == "__main__":
    explain_model()