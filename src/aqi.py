"""AQI Calculation based on CPCB breakpoints for PM2.5"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from src.config import CPCB_PM25_BREAKPOINTS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import CPCB_PM25_BREAKPOINTS


def pm25_to_aqi(pm25_val):
    """Convert PM2.5 (µg/m³) to AQI using CPCB breakpoints."""
    if pd.isna(pm25_val):
        return np.nan
    
    # Cap PM2.5 at 500 for AQI calculation (anything above is just 500)
    val = min(max(float(pm25_val), 0), 500)
    
    for low, high, category, aqi_low, aqi_high in CPCB_PM25_BREAKPOINTS:
        if low <= val <= high:
            # Linear interpolation formula
            # AQI = (AQI_high - AQI_low) / (High - Low) * (val - Low) + AQI_low
            aqi = ((aqi_high - aqi_low) / (high - low)) * (val - low) + aqi_low
            return round(aqi)
    
    return 500 # If it somehow bypasses the loop


def get_aqi_category(pm25_val):
    """Get the AQI string category (e.g., 'Severe') from PM2.5."""
    if pd.isna(pm25_val):
        return "Unknown"
    
    val = min(max(float(pm25_val), 0), 500)
    for low, high, category, aqi_low, aqi_high in CPCB_PM25_BREAKPOINTS:
        if low <= val <= high:
            return category
            
    return "Severe"


def get_health_advice(category):
    """Return health advice based on AQI category."""
    advice = {
        "Good": "Air quality is considered satisfactory. Enjoy your usual outdoor activities.",
        "Satisfactory": "Minor breathing discomfort to sensitive people. Sensitive groups should reduce outdoor exertion.",
        "Moderate": "Breathing discomfort to people with lungs, asthma, and heart diseases. Reduce outdoor exertion.",
        "Poor": "Breathing discomfort to most people on prolonged exposure. Avoid prolonged outdoor exertion.",
        "Very Poor": "Respiratory illness on prolonged exposure. Avoid outdoor physical activities.",
        "Severe": "Health alert: Everyone may experience serious health effects. Avoid all outdoor physical activities."
    }
    return advice.get(category, "No advice available.")


def process_forecast_aqi(df):
    """Add AQI, Category, and Health Advice columns to a dataframe with a 'pm25' or 'predicted' column."""
    # Find the target column
    col = 'pm25' if 'pm25' in df.columns else 'predicted'
    
    df[f'{col}_aqi'] = df[col].apply(pm25_to_aqi)
    df[f'{col}_category'] = df[col].apply(get_aqi_category)
    df[f'{col}_advice'] = df[f'{col}_category'].apply(get_health_advice)
    
    return df


if __name__ == "__main__":
    # Test it!
    print("Testing AQI Conversion:")
    test_values = [25, 45, 75, 105, 200, 300, 450, 800]
    for v in test_values:
        aqi = pm25_to_aqi(v)
        cat = get_aqi_category(v)
        print(f"PM2.5: {v:>3} µg/m³ -> AQI: {aqi:>3} ({cat})")