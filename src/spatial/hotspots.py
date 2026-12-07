"""Detect persistent pollution hotspots."""
import sys
from pathlib import Path
import pandas as pd

try:
    from src.config import DATA_PROCESSED, TARGET_COL
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, TARGET_COL

def find_hotspots():
    print("Loading feature data...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    print("Calculating station averages...")
    # Group by station and calculate the mean PM2.5
    station_means = df.groupby(['station', 'station_name'])[TARGET_COL].mean().reset_index()
    
    # Calculate the city-wide average across all stations
    city_mean = station_means[TARGET_COL].mean()
    print(f"City-wide average PM2.5: {city_mean:.2f} µg/m³")
    
    # Flag hotspots (e.g., > 15% higher than city average)
    threshold = city_mean * 1.15
    station_means['is_hotspot'] = station_means[TARGET_COL] > threshold
    
    # Sort by worst pollution
    station_means = station_means.sort_values(by=TARGET_COL, ascending=False)
    
    print("\n--- Top 5 Pollution Hotspots ---")
    print(station_means.head(5).to_string(index=False))
    
    # Save for the dashboard
    output_path = DATA_PROCESSED / "hotspots.parquet"
    station_means.to_parquet(output_path)
    print(f"\nSaved hotspot data to {output_path}")

if __name__ == "__main__":
    find_hotspots()