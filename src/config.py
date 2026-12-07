"""Central config: paths, target, timezone, CPCB breakpoints, seeds."""
from pathlib import Path
import pandas as pd

# --- Paths ---
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
DB_PATH = DATA_PROCESSED / "aircast.db"
PARQUET_PATH = DATA_PROCESSED / "forecasts.parquet"

# --- Target & time ---
TARGET_COL = "pm25"
TIMEZONE = "Asia/Kolkata"
FREQ = "h"
HORIZONS = [6, 24, 72]          # hours ahead

# --- Date range (finalise after EDA) ---
TRAIN_START = "2017-01-01"
TRAIN_END   = "2020-06-30"

# --- CPCB PM2.5 breakpoints (µg/m³) -> AQI category ---
# (low, high, category, aqi_low, aqi_high)
CPCB_PM25_BREAKPOINTS = [
    (0,   30,   "Good",         0,   50),
    (31,  60,   "Satisfactory", 51,  100),
    (61,  90,   "Moderate",     101, 200),
    (91,  120,  "Poor",         201, 300),
    (121, 250,  "Very Poor",    301, 400),
    (251, 1000, "Severe",       401, 500),
]

# --- Reproducibility ---
RANDOM_SEED = 42

# --- Env var names (keys live in .env) ---
ENV_FIRMS_KEY = "FIRMS_MAP_KEY"
ENV_OPENAQ_KEY = "OPENAQ_API_KEY"

# --- Station Coordinates (Lat, Lon) for Delhi ---
def get_station_coords():
    """Load verified coordinates from the reference CSV."""
    # Use Path(__file__).resolve().parent.parent to get the project root
    root_dir = Path(__file__).resolve().parent.parent
    coords_path = root_dir / "data" / "reference" / "station_coords.csv"
    
    if not coords_path.exists():
        print(f"WARNING: Coordinate file not found at {coords_path}")
        return {}
        
    df = pd.read_csv(coords_path)
    # Return a dictionary: {'DL001': (lat, lon), ...}
    return {row['station_id']: (row['lat'], row['lon']) for _, row in df.iterrows()}

STATION_COORDS = get_station_coords()


# --- Calendar Flags ---
# Approximate start/end of crop-burning season (Oct 15 - Nov 30)
BURNING_SEASON_START = (10, 15)  # (Month, Day)
BURNING_SEASON_END = (11, 30)    # (Month, Day)

# Diwali Dates (2015-2020)
DIWALI_DATES = [
    "2015-11-11",
    "2016-10-30",
    "2017-10-19",
    "2018-11-07",
    "2019-10-27",
    "2020-11-14"
]