"""SHAP Explainability for XGBoost Model"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
import shap

try:
    from src.config import DATA_PROCESSED, TARGET_COL, ARTIFACTS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, TARGET_COL, ARTIFACTS

def explain_model():
    print("1. Loading data and trained model...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # We just need a sample for SHAP (it's computationally heavy)
    test_df = df[df['timestamp'] >= '2020-01-01'].sample(n=1000, random_state=42)
    
    features = [
        'hour', 'day_of_week', 'month', 'is_winter',
        'pm25_lag_1h', 'pm25_lag_3h', 'pm25_lag_24h', 'pm25_lag_48h',
        'pm25_roll_mean_6h', 'pm25_roll_max_6h', 
        'pm25_roll_mean_24h', 'pm25_roll_max_24h'
    ]
    
    X_test = test_df[features]
    
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS / "xgboost_v1.json")
    
    print("2. Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    print("3. Top 5 most important features globally:")
    # Calculate mean absolute SHAP value for each feature
    mean_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'Feature': features,
        'Mean SHAP Impact': mean_shap
    }).sort_values(by='Mean SHAP Impact', ascending=False)
    
    print(importance_df.head(5).to_string(index=False))
    
    # Save SHAP values for dashboard later
    shap_df = pd.DataFrame(shap_values, columns=features)
    shap_df['timestamp'] = test_df['timestamp'].values
    shap_df['station'] = test_df['station'].values
    shap_df.to_parquet(DATA_PROCESSED / "shap_values.parquet")
    
    print("\nSHAP values saved to data/processed/shap_values.parquet")

if __name__ == "__main__":
    explain_model()