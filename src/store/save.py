"""Store forecasts and API outputs to SQLite for the History page."""
import sys
from pathlib import Path
import sqlite3
import pandas as pd
from datetime import datetime

try:
    from src.config import DATA_PROCESSED
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED

DB_PATH = DATA_PROCESSED / "aircast_history.db"

def init_db():
    """Create the database and table if it doesn't exist."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS forecast_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_requested TEXT,
            station_id TEXT,
            horizon_hours INTEGER,
            predicted_pm25 REAL,
            predicted_aqi INTEGER,
            category TEXT
        )
    """)
    conn.commit()
    conn.close()

def log_forecast(station_id, horizon, predicted_pm25, predicted_aqi, category):
    """Save a single forecast request to the database."""
    init_db() # Ensure table exists
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    timestamp_requested = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute("""
        INSERT INTO forecast_history 
        (timestamp_requested, station_id, horizon_hours, predicted_pm25, predicted_aqi, category)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (timestamp_requested, station_id, horizon, predicted_pm25, predicted_aqi, category))
    
    conn.commit()
    conn.close()

def get_history():
    """Retrieve the last 50 forecasts for the dashboard."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM forecast_history ORDER BY id DESC LIMIT 50", conn)
    conn.close()
    return df

if __name__ == "__main__":
    print("Testing DB...")
    log_forecast("DL002", 24, 250.5, 400, "Severe")
    print(get_history().head())