"""Clean and validate station data."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from src.config import DATA_INTERIM, TARGET_COL
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_INTERIM, TARGET_COL


def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    print("1. Creating continuous hourly timeline for all stations...")
    # Get the global min and max time
    min_time = df['timestamp'].min()
    max_time = df['timestamp'].max()
    
    # Create a complete grid of all stations and all hours
    stations = df['station'].unique()
    full_idx = pd.MultiIndex.from_product(
        [stations, pd.date_range(start=min_time, end=max_time, freq='h', tz=min_time.tz)],
        names=['station', 'timestamp']
    )
    
    # Reindex the dataframe to this full grid
    df_full = df.set_index(['station', 'timestamp']).reindex(full_idx).reset_index()
    
    # Forward fill the station_name (since reindexing drops it for new rows)
    df_full['station_name'] = df_full.groupby('station')['station_name'].ffill().bfill()
    
    print("2. Removing impossible values and flatlines...")
    # Drop negatives (already done in ingest, but double-checking)
    df_full.loc[df_full[TARGET_COL] < 0, TARGET_COL] = np.nan
    
    # Drop physically impossible spikes (e.g., > 1500)
    df_full.loc[df_full[TARGET_COL] > 1500, TARGET_COL] = np.nan
    
    # Flag stuck sensors: if a value is exactly the same for 12+ hours straight
    # We use rolling standard deviation. If std == 0 for 12 hours, it's stuck.
    df_full['rolling_std'] = df_full.groupby('station')[TARGET_COL].transform(
        lambda x: x.rolling(window=12, min_periods=12).std()
    )
    
    stuck_mask = df_full['rolling_std'] == 0
    print(f"   Found {stuck_mask.sum()} hours of stuck sensor data. Marking as NaN.")
    df_full.loc[stuck_mask, TARGET_COL] = np.nan
    
    # Drop the helper column
    df_full = df_full.drop(columns=['rolling_std'])
    
    print("3. Filling short gaps (up to 3 hours)...")
    # Limit=3 means if there are 1-3 missing hours, fill them. If more, leave as NaN.
    df_full[TARGET_COL] = df_full.groupby('station')[TARGET_COL].transform(
        lambda x: x.interpolate(method='linear', limit=3, limit_direction='both')
    )
    
    # Drop rows that still have no target value (long gaps)
    # Models can't train on missing targets
    initial_len = len(df_full)
    df_full = df_full.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    dropped = initial_len - len(df_full)
    
    print(f"4. Dropped {dropped} rows with long gaps (no target value).")
    print(f"   Final clean shape: {df_full.shape}")
    
    return df_full

if __name__ == "__main__":
    print("Loading interim Parquet data...")
    input_path = DATA_INTERIM / "delhi_hourly.parquet"
    df = pd.read_parquet(input_path)
    
    df_clean = clean_pipeline(df)
    
    # Save to interim with a new name
    output_path = DATA_INTERIM / "delhi_cleaned.parquet"
    df_clean.to_parquet(output_path)
    print(f"\nSaved cleaned data to {output_path}")