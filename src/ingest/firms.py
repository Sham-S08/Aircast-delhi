"""Ingest crop-burning fire hotspots from NASA FIRMS CSV."""
import sys
from pathlib import Path
import pandas as pd

try:
    from src.config import DATA_RAW, TIMEZONE
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_RAW, TIMEZONE

def process_fire_data():
    print("Loading raw fire data from NASA FIRMS...")
    filepath = DATA_RAW / "fire_data.csv"
    
    if not filepath.exists():
        print(f"ERROR: {filepath} not found.")
        return
        
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} raw fire records.")
    
    # 1. Filter for ONLY Punjab and Haryana (Bounding Box)
    # Punjab/Haryana roughly: Lat 28.0 to 32.5, Lon 73.5 to 77.5
    df = df[
        (df['latitude'] >= 28.0) & (df['latitude'] <= 32.5) & 
        (df['longitude'] >= 73.5) & (df['longitude'] <= 77.5)
    ].copy()
    print(f"Filtered to {len(df)} fires in Punjab/Haryana region.")

    # 2. Filter for high confidence (handling both string and numeric types)
    if 'confidence' in df.columns:
        # Convert to string, lower case, just in case
        df['confidence'] = df['confidence'].astype(str).str.lower()
        # Keep 'n' (nominal), 'h' (high), or numeric >= 50
        mask = df['confidence'].isin(['n', 'h', 'nominal', 'high'])
        # If it's a numeric string, check if >= 50
        numeric_mask = pd.to_numeric(df['confidence'], errors='coerce') >= 50
        df = df[mask | numeric_mask].copy()
        print(f"Filtered to {len(df)} high-confidence fires.")

    # 3. Create a proper datetime column
    print("Converting timestamps to IST...")
    df['timestamp'] = pd.to_datetime(
        df['acq_date'] + ' ' + df['acq_time'].astype(str).str.zfill(4), 
        format='%Y-%m-%d %H%M', errors='coerce'
    )
    df = df.dropna(subset=['timestamp'])
    df['timestamp'] = df['timestamp'].dt.tz_localize('UTC').dt.tz_convert(TIMEZONE)
    
    # 4. Keep only what we need
    df_final = df[['timestamp', 'latitude', 'longitude', 'frp']].copy()
    df_final = df_final.sort_values('timestamp')
    
    output_path = DATA_RAW / "fire_hotspots.parquet"
    df_final.to_parquet(output_path)
    print(f"\nSaved {len(df_final)} filtered fire records to {output_path}")

if __name__ == "__main__":
    process_fire_data()