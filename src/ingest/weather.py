"""Ingest historical weather data from Open-Meteo using official SDK."""
import sys
from pathlib import Path
import pandas as pd
import openmeteo_requests
import requests_cache
from retry_requests import retry

try:
    from src.config import DATA_RAW, DATA_INTERIM, TIMEZONE
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_RAW, DATA_INTERIM, TIMEZONE

def fetch_weather():
    # 1. Get exact date range from cleaned station data
    print("Reading station data to match date range...")
    df_station = pd.read_parquet(DATA_INTERIM / "delhi_cleaned.parquet")
    start_date = df_station['timestamp'].min().strftime('%Y-%m-%d')
    end_date = df_station['timestamp'].max().strftime('%Y-%m-%d')
    print(f"Station data range: {start_date} to {end_date}")

    # 2. Setup the Open-Meteo API client with cache and retry
    cache_session = requests_cache.CachedSession('.cache', expire_after=-1)
    retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
    openmeteo = openmeteo_requests.Client(session=retry_session)

    # 3. API Request (Delhi Coordinates)
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": 28.6139,
        "longitude": 77.2090,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m"],
        "timezone": "Asia/Kolkata"
    }
    
    print("Fetching weather data from Open-Meteo...")
    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]

    # 4. Process hourly data (Order must match the request)
    hourly = response.Hourly()
    hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()
    hourly_humidity = hourly.Variables(1).ValuesAsNumpy()
    hourly_wind_speed = hourly.Variables(2).ValuesAsNumpy()
    hourly_wind_dir = hourly.Variables(3).ValuesAsNumpy()

    # 5. Create DataFrame with proper timestamps
    hourly_data = {
        "timestamp": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
    }
    
    # Shift from UTC to IST
    hourly_data["timestamp"] = hourly_data["timestamp"].tz_convert(TIMEZONE)

    hourly_data["temp"] = hourly_temperature_2m
    hourly_data["humidity"] = hourly_humidity
    hourly_data["wind_speed"] = hourly_wind_speed
    hourly_data["wind_dir"] = hourly_wind_dir

    df_weather = pd.DataFrame(data=hourly_data)
    
    # 6. Save to Parquet
    output_path = DATA_RAW / "delhi_weather.parquet"
    df_weather.to_parquet(output_path)
    print(f"\nSaved {len(df_weather)} rows to {output_path}")
    print(df_weather.head())

if __name__ == "__main__":
    fetch_weather()