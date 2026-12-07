"""Find the cleanest hour of the day for outdoor activities."""
import sys
from pathlib import Path
import pandas as pd

try:
    from src.config import DATA_PROCESSED, ARTIFACTS, TARGET_COL
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, ARTIFACTS, TARGET_COL

def get_best_time(station_id: str, date_str: str):
    print(f"Finding best time to go outside for {station_id} on {date_str}...")
    df = pd.read_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # Filter for the specific station and date
    day_df = df[(df['station'] == station_id) & (df['timestamp'].dt.date.astype(str) == date_str)]
    
    if day_df.empty:
        print("No data found for that date.")
        return
        
    # Find the cleanest hour (minimum actual PM2.5 for this demo)
    best_hour_row = day_df.loc[day_df[TARGET_COL].idxmin()]
    worst_hour_row = day_df.loc[day_df[TARGET_COL].idxmax()]
    
    best_time = best_hour_row['timestamp'].strftime('%I:%M %p')
    best_pm25 = best_hour_row[TARGET_COL]
    
    worst_time = worst_hour_row['timestamp'].strftime('%I:%M %p')
    worst_pm25 = worst_hour_row[TARGET_COL]
    
    # Calculate percent improvement
    improvement = ((worst_pm25 - best_pm25) / worst_pm25) * 100
    
    print(f"\n--- Best Time to Go Outside ---")
    print(f"Best Hour:  {best_time} (PM2.5: {best_pm25:.1f})")
    print(f"Worst Hour: {worst_time} (PM2.5: {worst_pm25:.1f})")
    print(f"Going out at {best_time} reduces your exposure by {improvement:.1f}% compared to the worst hour.")

if __name__ == "__main__":
    # Test with a severe winter day
    get_best_time(station_id="DL002", date_str="2020-01-01") # Anand Vihar