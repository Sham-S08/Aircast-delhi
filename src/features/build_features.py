"""Build features for forecasting models."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from src.config import DATA_INTERIM, DATA_PROCESSED, TARGET_COL
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_INTERIM, DATA_PROCESSED, TARGET_COL

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    print("1. Sorting data by station and time...")
    # Crucial: Lags only work if the data is perfectly sorted
    df = df.sort_values(['station', 'timestamp']).reset_index(drop=True)
    
    print("2. Creating time-based features...")
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.day_of_week
    df['month'] = df['timestamp'].dt.month
    
    # Is it winter? (Oct, Nov, Dec, Jan, Feb) -> High pollution season
    df['is_winter'] = df['month'].isin([10, 11, 12, 1, 2]).astype(int)

    print("3. Creating lag features (t-1, t-3, t-24)...")
    # Group by station so we don't mix Anand Vihar's past with Alipur's past
    for lag in [1, 3, 24, 48]:
        df[f'pm25_lag_{lag}h'] = df.groupby('station')[TARGET_COL].shift(lag)

    print("4. Creating rolling means (last 6h, 24h)...")
    # Shift by 1 first so the current hour's PM2.5 doesn't leak into its own feature
    for window in [6, 24]:
        df[f'pm25_roll_mean_{window}h'] = df.groupby('station')[TARGET_COL].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )
        df[f'pm25_roll_max_{window}h'] = df.groupby('station')[TARGET_COL].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).max()
        )

    print("5. Dropping rows that don't have enough history...")
    # The first 48 hours of every station won't have lags, so we drop them
    df = df.dropna(subset=['pm25_lag_48h']).reset_index(drop=True)
    
    print(f"   Final feature shape: {df.shape}")
    return df

if __name__ == "__main__":
    print("Loading cleaned data...")
    df_clean = pd.read_parquet(DATA_INTERIM / "delhi_cleaned.parquet")
    
    df_features = create_features(df_clean)
    
    # Save to processed folder (ready for modeling)
    output_path = DATA_PROCESSED / "delhi_features.parquet"
    df_features.to_parquet(output_path)
    print(f"\nSaved feature dataset to {output_path}")
    
    # Show a quick preview of what we built
    print("\nPreview of new columns:")
    cols_to_show = ['timestamp', 'station', TARGET_COL, 'pm25_lag_1h', 'pm25_roll_mean_24h', 'is_winter']
    print(df_features[cols_to_show].head())