"""Test AQI calculation logic against CPCB breakpoints."""
import pytest
from src.aqi import pm25_to_aqi, get_aqi_category

def test_aqi_breakpoints():
    # Test known values from CPCB table
    assert pm25_to_aqi(25) == 42       # Good
    assert pm25_to_aqi(45) == 75       # Satisfactory
    assert pm25_to_aqi(75) == 149      # Moderate
    assert pm25_to_aqi(105) == 249     # Poor
    assert pm25_to_aqi(200) == 362     # Very Poor
    assert pm25_to_aqi(300) == 407     # Severe
    
def test_aqi_categories():
    assert get_aqi_category(25) == "Good"
    assert get_aqi_category(45) == "Satisfactory"
    assert get_aqi_category(75) == "Moderate"
    assert get_aqi_category(105) == "Poor"
    assert get_aqi_category(200) == "Very Poor"
    assert get_aqi_category(300) == "Severe"