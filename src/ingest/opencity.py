"""Ingest Delhi station CSV files (Kaggle standard format)."""
import sys
from pathlib import Path
import pandas as pd

try:
    from src.config import DATA_RAW, DATA_INTERIM, TIMEZONE, TARGET_COL
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_RAW, DATA_INTERIM, TIMEZONE, TARGET_COL

def load_delhi_stations() -> pd.DataFrame:
    print("1. Loading stations metadata...")
    stations_df = pd.read_csv(DATA_RAW / "stations.csv")
    
    # Capitalized columns fix
    delhi_stations = stations_df[stations_df['City'] == 'Delhi']['StationId'].tolist()
    print(f"   Found {len(delhi_stations)} stations in Delhi.")

    print("2. Loading hourly station data (this takes a moment, file is large)...")
    # Using capitalized 'StationId' and 'Datetime'
    df = pd.read_csv(DATA_RAW / "station_hour.csv", usecols=["StationId", "Datetime", "PM2.5"])
    
    print("3. Filtering for Delhi stations...")
    df = df[df["StationId"].isin(delhi_stations)].copy()
    
    # Rename columns
    df.columns = ["station", "timestamp", TARGET_COL]
    
    print("4. Cleaning timestamps and values...")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["timestamp"] = df["timestamp"].dt.tz_localize(TIMEZONE, ambiguous='NaT', nonexistent='NaT')
    
    df = df.dropna(subset=["timestamp", "station"]).sort_values(["station", "timestamp"])
    
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df.loc[df[TARGET_COL] < 0, TARGET_COL] = pd.NA
    
    # Resample to hourly grouped by station
    df = df.set_index("timestamp").groupby("station").resample("h").mean().reset_index()
    
    # Map Station IDs to actual names for the dashboard later
    id_to_name = dict(zip(stations_df['StationId'], stations_df['StationName']))
    df['station_name'] = df['station'].map(id_to_name)
    
    return df

if __name__ == "__main__":
    print("Testing Delhi data...")
    df = load_delhi_stations()
    
    print("\nShape:", df.shape)
    print("\nUnique stations:", df['station'].nunique())
    print("\nFirst 5 rows:\n", df.head())
    print("\nDescribe PM2.5:\n", df[TARGET_COL].describe())
    
    output_path = DATA_INTERIM / "delhi_hourly.parquet"
    df.to_parquet(output_path)
    print(f"\nSaved to {output_path}")