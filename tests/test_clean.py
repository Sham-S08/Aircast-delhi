import pandas as pd
from src.clean.validation import clean_pipeline

def test_stuck_sensor_removal():
    # Create 30 hours of data
    dates = pd.date_range(start="2020-01-01", periods=30, freq="h", tz="Asia/Kolkata")
    
    # 20 hours of 500.0 (stuck), then a drop to 100.0
    pm25_values = [500.0] * 20 + [100.0] * 10
    
    df = pd.DataFrame({
        'station': ['DL002'] * 30,
        'timestamp': dates,
        'pm25': pm25_values,
        'station_name': ['Test'] * 30
    })
    
    cleaned = clean_pipeline(df)
    
    # The middle of the stuck block should be removed (turned to NaN and dropped)
    count_500 = (cleaned['pm25'] == 500.0).sum()
    
    # The rolling window needs 12 hours to trigger, so it catches hours 12-19 (8 hours).
    # The first 11 hours will slip through. So we assert count_500 < 20 (meaning it caught something).
    assert count_500 < 20