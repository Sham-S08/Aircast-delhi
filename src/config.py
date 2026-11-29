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
STATION_COORDS = {
    'DL001': (28.8126, 77.1700),  # Alipur
    'DL002': (28.7300, 77.1200),  # Anand Vihar
    'DL003': (28.6900, 77.1100),  # Ashok Vihar
    'DL004': (28.6300, 77.0600),  # Aya Nagar
    'DL005': (28.5600, 77.0600),  # Bawana
    'DL006': (28.5700, 77.0800),  # Burari Crossing
    'DL007': (28.6400, 77.1800),  # Chandni Chowk
    'DL008': (28.7100, 77.1000),  # DTU
    'DL009': (28.7400, 77.2800),  # Dilshad Garden
    'DL010': (28.6500, 77.2900),  # Dr. Karni Singh Shooting Range
    'DL011': (28.6200, 77.0900),  # Dwarka Sector 8
    'DL012': (28.7400, 77.1500),  # IGI Airport T3
    'DL013': (28.6900, 77.1100),  # ITO
    'DL014': (28.6600, 77.1100),  # IHBAS
    'DL015': (28.5800, 77.2200),  # Jawaharlal Nehru Stadium
    'DL016': (28.5900, 77.2500),  # Lodhi Road
    'DL017': (28.6800, 77.1800),  # Mandir Marg
    'DL018': (28.5500, 77.1700),  # Mathura Road
    'DL019': (28.7200, 77.2000),  # Majlis Park
    'DL020': (28.6600, 77.1200),  # Mundka
    'DL021': (28.6700, 77.1400),  # Narela
    'DL022': (28.5900, 77.1900),  # NSIT Dwarka
    'DL023': (28.7000, 77.1500),  # Okhla Phase 2
    'DL024': (28.6800, 77.2200),  # Patparganj
    'DL025': (28.6500, 77.1200),  # Punjabi Bagh
    'DL026': (28.6100, 77.0800),  # Pusa
    'DL027': (28.7000, 77.2000),  # R K Puram
    'DL028': (28.6900, 77.1500),  # Rohini
    'DL029': (28.6400, 77.1300),  # Siri Fort
    'DL030': (28.6800, 77.1700),  # Shadipur
    'DL031': (28.7100, 77.2000),  # Shakur Basti
    'DL032': (28.6600, 77.2600),  # Shastri Park
    'DL033': (28.6100, 77.1200),  # Sirifort
    'DL034': (28.6800, 77.1200),  # Sonia Vihar
    'DL035': (28.6900, 77.1000),  # Sri Aurobindo Marg
    'DL036': (28.6100, 77.2100),  # Talkatora Garden
    'DL037': (28.6500, 77.2200),  # Vivek Vihar
    'DL038': (28.6700, 77.1000),  # Wazirpur
}