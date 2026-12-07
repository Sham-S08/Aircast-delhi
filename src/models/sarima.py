"""SARIMA Forecasting Model (24h Horizon) for a single station."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Ignore SARIMA convergence warnings to keep the terminal clean
warnings.filterwarnings("ignore")

try:
    from src.config import DATA_PROCESSED
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED

def train_sarima():
    print("Loading data for Anand Vihar (DL002)...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # Filter for Anand Vihar
    station_df = df[df['station'] == 'DL002'].sort_values('timestamp')
    
    train_df = station_df[station_df['timestamp'] < '2019-11-01']
    test_df = station_df[(station_df['timestamp'] >= '2019-11-01') & (station_df['timestamp'] < '2020-03-01')].copy()
    
    # SARIMA needs a univariate series (just PM2.5 over time)
    # We use the actual PM2.5 at time t to predict t+24
    train_series = train_df['pm25'].values
    test_series = test_df['pm25'].values
    
    # Note: Training SARIMA on 2 years of hourly data takes a few minutes.
    # We use a simple order (1,1,1) and seasonal order (1,1,1,24) to keep it fast.
    print(f"Training SARIMA on {len(train_series)} hours... (This takes 1-2 minutes)")
    
    model = SARIMAX(train_series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 24))
    results = model.fit(disp=False)
    
    print("Forecasting test period...")
    # Forecast the test period
    start = len(train_series)
    end = len(train_series) + len(test_series) - 1
    
    # We are predicting 24h ahead, so we shift the forecast back
    preds = results.predict(start=start, end=end)
    
    # Align arrays (drop the first 24 hours because the forecast is shifted)
    # For a simple baseline comparison, we just compare the full arrays
    y_true = test_series[24:]
    y_pred = preds[:-24]
    
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print("\n--- SARIMA Results (24h Horizon - Anand Vihar) ---")
    print(f"RMSE: {rmse:.2f} µg/m³")
    print(f"MAE:  {mae:.2f} µg/m³")
    print(f"R²:   {r2:.4f}")

if __name__ == "__main__":
    train_sarima()