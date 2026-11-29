"""AirCast Delhi Streamlit Frontend (Calls FastAPI)"""
import streamlit as st
import pandas as pd
import requests
import folium
from streamlit_folium import st_folium
import sys
from pathlib import Path

# Add root to sys.path for config
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.config import STATION_COORDS

st.set_page_config(page_title="AirCast Delhi", page_icon="🌍", layout="wide")

st.title("🌍 AirCast Delhi: Hyperlocal AQI Forecasting")
st.markdown("*Predicting where and when air will be worst.*")

# Sidebar settings
st.sidebar.header("Settings")

# Hardcoded station list for the demo (since Streamlit doesn't load the CSV anymore)
STATIONS = {
    "DL001": "Alipur, Delhi - DPCC",
    "DL002": "Anand Vihar, Delhi - DPCC",
    "DL003": "Ashok Vihar, Delhi - DPCC",
    "DL004": "Aya Nagar, Delhi - DPCC",
    "DL005": "Bawana, Delhi - DPCC",
    "DL006": "Burari Crossing, Delhi - DPCC",
}

selected_station_name = st.sidebar.selectbox("Select a Station", list(STATIONS.values()))
station_id = [k for k, v in STATIONS.items() if v == selected_station_name][0]
selected_date = st.sidebar.date_input("Select Date", pd.to_datetime("2020-01-01"))

# Call the API
API_URL = "http://127.0.0.1:8000/forecast"

payload = {
    "station_id": station_id,
    "date": str(selected_date)
}

with st.spinner("Fetching forecast from API..."):
    try:
        response = requests.post(API_URL, json=payload)
        if response.status_code == 200:
            data = response.json()
        else:
            st.error(f"API Error: {response.json().get('detail')}")
            data = None
    except requests.exceptions.ConnectionError:
        st.error("Could not connect to the API. Is the FastAPI server running?")
        data = None

if data:
    forecasts = data["forecasts"]
    df = pd.DataFrame(forecasts)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader(f"Forecast for {selected_station_name}")
        
        # Plot Actual vs Predicted
        chart_data = df[['timestamp', 'actual_pm25', 'predicted_pm25']].set_index('timestamp')
        chart_data.columns = ['Actual PM2.5', 'Predicted PM2.5']
        st.line_chart(chart_data)
        
    with col2:
        st.subheader("Station Location & AQI")
        
        # Show current AQI
        latest = df.iloc[0]
        color = "red" if latest['category'] == "Severe" else "orange" if latest['category'] == "Very Poor" else "green"
        st.markdown(f"### <span style='color:{color}'>AQI: {latest['predicted_aqi']} ({latest['category']})</span>", unsafe_allow_html=True)
        st.info(f"**Health Advice:** {latest['advice']}")
        
        # Map
        coords = STATION_COORDS.get(station_id, (28.6139, 77.2090))
        m = folium.Map(location=coords, zoom_start=12)
        folium.Marker(
            location=coords,
            popup=selected_station_name,
            icon=folium.Icon(color='red', icon='info-sign')
        ).add_to(m)
        st_folium(m, width=400, height=300)

    # Show raw data table
    st.subheader("Raw Data Preview with AQI")
    display_df = df[['timestamp', 'actual_pm25', 'predicted_pm25', 'predicted_aqi', 'category']]
    st.dataframe(display_df.head(10))