import pandas as pd
import numpy as np
from src.features.build_features import create_features

def test_no_leakage_extended():
    """Prove that lags pull the exact past values, not future ones."""
    # Create 200 hours of data (to account for 48h lag + 72h target)
    dates = pd.date_range(start="2020-01-01", periods=200, freq="h", tz="Asia/Kolkata")
    df = pd.DataFrame({
        'timestamp': dates,
        'station': ['DL001'] * 200,
        'station_name': ['Test Station'] * 200,
        'pm25': np.arange(1, 201) # Values 1 to 200
    })
    
    df_feat = create_features(df)
    
    # The first valid row should be at index 48 (value 49)
    first_row = df_feat.iloc[0]
    
    assert first_row['pm25'] == 49
    assert first_row['pm25_lag_1h'] == 48
    assert first_row['pm25_lag_24h'] == 25
    assert first_row['pm25_lag_48h'] == 1
    assert first_row['pm25_roll_mean_6h'] == 45.5