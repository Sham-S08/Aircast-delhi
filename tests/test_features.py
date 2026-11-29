"""Test feature engineering to ensure no data leakage."""
import pandas as pd
import numpy as np
from src.features.build_features import create_features

def test_no_leakage_extended():
    """Prove that lags pull the exact past values, not future ones."""
    # Create 100 hours of data
    dates = pd.date_range(start="2020-01-01", periods=100, freq="h", tz="Asia/Kolkata")
    df = pd.DataFrame({
        'timestamp': dates,
        'station': ['DL001'] * 100,
        'station_name': ['Test Station'] * 100,
        'pm25': np.arange(1, 101) # Values 1 to 100
    })
    
    df_feat = create_features(df)
    
    # The first valid row should be at index 48 (the 49th hour, value 49)
    first_row = df_feat.iloc[0]
    
    # If the current value is 49:
    # Lag 1h should be 48
    # Lag 24h should be 25 (49 - 24 = 25)
    # Lag 48h should be 1 (49 - 48 = 1)
    
    assert first_row['pm25'] == 49
    assert first_row['pm25_lag_1h'] == 48
    assert first_row['pm25_lag_24h'] == 25
    assert first_row['pm25_lag_48h'] == 1
    
    # Ensure that rolling means are also looking backward
    # Mean of the 6 hours before index 48 (values 43, 44, 45, 46, 47, 48) = 45.5
    assert first_row['pm25_roll_mean_6h'] == 45.5