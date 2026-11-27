@'
"""Central config: paths, target, timezone, CPCB breakpoints, seeds."""
from pathlib import Path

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
TRAIN_START = "2022-01-01"
TRAIN_END   = "2024-12-31"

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
'@ | Out-File -Encoding utf8 src\config.py