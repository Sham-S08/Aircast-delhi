"""Calculate uncertainty and confidence levels for forecasts."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

try:
    from src.config import DATA_PROCESSED, STATION_COORDS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_PROCESSED, STATION_COORDS

def calculate_confidence(station_id: str):
    """
    In a real system, we would calculate the variance across an ensemble of models.
    Here, we use a heuristic based on distance to the nearest station and the model's known MAE.
    """
    # Base margin of error from our 24h XGBoost model evaluation (MAE was ~63)
    base_margin = 63.0 
    
    # If the station is an actual station, confidence is high (no interpolation error)
    if station_id in STATION_COORDS:
        confidence_level = "High"
        margin = base_margin
        reason = "Actual station forecast (no interpolation error)"
    else:
        # If it's an estimated location, we add spatial interpolation error (MAE was ~40)
        confidence_level = "Low"
        margin = base_margin + 40.0
        reason = "Estimated location (includes interpolation error)"
        
    return confidence_level, margin, reason

def apply_uncertainty(df: pd.DataFrame) -> pd.DataFrame:
    """Adds confidence columns to a dataframe of forecasts."""
    for index, row in df.iterrows():
        level, margin, reason = calculate_confidence(row['station'])
        
        # Add the margin of error to the prediction
        pred = row['predicted_pm25']
        df.at[index, 'confidence_level'] = level
        df.at[index, 'margin_of_error'] = margin
        df.at[index, 'pm25_lower_bound'] = max(0, pred - margin)
        df.at[index, 'pm25_upper_bound'] = pred + margin
        df.at[index, 'confidence_reason'] = reason
        
    return df

if __name__ == "__main__":
    print("Testing Uncertainty Module...")
    # Mock a DataFrame with a forecast
    mock_df = pd.DataFrame([
        {'station': 'DL002', 'predicted_pm25': 250.0}, # Anand Vihar (Actual Station)
        {'station': 'ESTIMATED_1', 'predicted_pm25': 250.0} # Mock estimated location
    ])
    
    result = apply_uncertainty(mock_df)
    print(result[['station', 'predicted_pm25', 'confidence_level', 'pm25_lower_bound', 'pm25_upper_bound']].to_string(index=False))