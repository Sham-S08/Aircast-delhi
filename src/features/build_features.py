"""Build features for forecasting models (24h horizon + Weather + Fire + Calendar)."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from src.config import (DATA_INTERIM, DATA_PROCESSED, DATA_RAW, TARGET_COL, 
                            BURNING_SEASON_START, BURNING_SEASON_END, DIWALI_DATES)
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import (DATA_INTERIM, DATA_PROCESSED, DATA_RAW, TARGET_COL, 
                            BURNING_SEASON_START, BURNING_SEASON_END, DIWALI_DATES)

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    print("1. Sorting data by station and time...")
    df = df.sort_values(['station', 'timestamp']).reset_index(drop=True)
    
    print("2. Creating time-based features...")
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.day_of_week
    df['month'] = df['timestamp'].dt.month
    df['is_winter'] = df['month'].isin([10, 11, 12, 1, 2]).astype(int)
    
    # Calendar Flags
    df['is_diwali'] = df['timestamp'].dt.date.astype(str).isin(DIWALI_DATES).astype(int)
    
    # Burning season (Oct 15 to Nov 30)
    start_month, start_day = BURNING_SEASON_START
    end_month, end_day = BURNING_SEASON_END
    is_burning = ((df['month'] == start_month) & (df['timestamp'].dt.day >= start_day)) | \
                 ((df['month'] == end_month) & (df['timestamp'].dt.day <= end_day))
    df['is_burning_season'] = is_burning.astype(int)

    print("3. Creating lag features...")
    for lag in [1, 3, 24, 48]:
        df[f'pm25_lag_{lag}h'] = df.groupby('station')[TARGET_COL].shift(lag)

    print("4. Creating rolling means...")
    for window in [6, 24]:
        df[f'pm25_roll_mean_{window}h'] = df.groupby('station')[TARGET_COL].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).mean()
        )
        df[f'pm25_roll_max_{window}h'] = df.groupby('station')[TARGET_COL].transform(
            lambda x: x.shift(1).rolling(window=window, min_periods=1).max()
        )

    print("5. Creating target variables for 6h, 24h, and 72h...")
    df['target_pm25_6h'] = df.groupby('station')[TARGET_COL].shift(-6)
    df['target_pm25_24h'] = df.groupby('station')[TARGET_COL].shift(-24)
    df['target_pm25_72h'] = df.groupby('station')[TARGET_COL].shift(-72)

    print("6. Merging weather data...")
    weather_df = pd.read_parquet(DATA_RAW / "delhi_weather.parquet")
    df = df.merge(weather_df, on="timestamp", how="left")
    df['wind_sin'] = np.sin(np.radians(df['wind_dir']))
    df['wind_cos'] = np.cos(np.radians(df['wind_dir']))
    
    print("7. Merging fire data...")
    fire_df = pd.read_parquet(DATA_RAW / "fire_hotspots.parquet")
    fire_counts = fire_df.set_index('timestamp').resample('h').size().reset_index(name='fire_count')
    fire_counts['fire_count_24h'] = fire_counts['fire_count'].rolling(window=24, min_periods=1).sum()
    df = df.merge(fire_counts[['timestamp', 'fire_count_24h']], on="timestamp", how="left")
    df['fire_count_24h'] = df['fire_count_24h'].fillna(0)

    print("7.5 Merging road density data...")
    road_df = pd.read_parquet(DATA_RAW / "delhi_road_features.parquet")
    df = df.merge(road_df[['station', 'road_density_km_per_sqkm']], on="station", how="left")
    # Some stations (like DL001) had 0.0 density, fill any missing with 0
    df['road_density_km_per_sqkm'] = df['road_density_km_per_sqkm'].fillna(0)
    
    print("8. Dropping rows that don't have enough history...")
    df = df.dropna(subset=['pm25_lag_48h', 'target_pm25_72h']).reset_index(drop=True)
    
    print(f"   Final feature shape: {df.shape}")
    return df

if __name__ == "__main__":
    df_clean = pd.read_parquet(DATA_INTERIM / "delhi_cleaned.parquet")
    df_features = create_features(df_clean)
    output_path = DATA_PROCESSED / "delhi_features.parquet"
    df_features.to_parquet(output_path)
    print(f"\nSaved feature dataset to {output_path}")