"""Fetch verified station coordinates from OpenAQ API."""
import sys
from pathlib import Path
import pandas as pd
import requests
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

try:
    from src.config import DATA_RAW
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_RAW

def fetch_coords():
    API_KEY = os.getenv("OPENAQ_API_KEY")
    
    # Delhi Bounding Box (approx)
    bbox = "76.8,28.4,77.5,28.9"
    url = f"https://api.openaq.org/v3/locations?bbox={bbox}&limit=100"
    
    headers = {"X-API-Key": API_KEY}
    print("Fetching Delhi station metadata from OpenAQ...")
    response = requests.get(url, headers=headers)
    
    if response.status_code != 200:
        print(f"Error: {response.status_code} - {response.text}")
        return
        
    data = response.json()
    results = data.get("results", [])
    print(f"Found {len(results)} stations in Delhi region.")
    
    # We need to map these to our Kaggle station names (e.g., "Alipur, Delhi - DPCC")
    stations_df = pd.read_csv(DATA_RAW / "stations.csv")
    delhi_kaggle = stations_df[stations_df['City'] == 'Delhi']
    
    coords_list = []
    for _, row in delhi_kaggle.iterrows():
        kaggle_name = row['StationName'].split(',')[0].strip().lower()
        
        # Try to find a match in OpenAQ results
        match = None
        for loc in results:
            op_name = loc['name'].lower()
            if kaggle_name in op_name or op_name in kaggle_name:
                match = loc
                break
                
        if match:
            coords_list.append({
                "station_id": row['StationId'],
                "name": row['StationName'],
                "lat": match['coordinates']['latitude'],
                "lon": match['coordinates']['longitude'],
                "source": "OpenAQ",
                "source_url": f"https://explore.openaq.org/locations/{match['id']}",
                "checked_on": datetime.now().strftime("%Y-%m-%d"),
                "status": "verified"
            })
        else:
            # If not found, mark as approx
            coords_list.append({
                "station_id": row['StationId'],
                "name": row['StationName'],
                "lat": None,
                "lon": None,
                "source": "Unmatched",
                "source_url": "",
                "checked_on": datetime.now().strftime("%Y-%m-%d"),
                "status": "approx"
            })
            
    # Save to reference folder
    ref_dir = Path(__file__).resolve().parents[2] / "data" / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    df_out = pd.DataFrame(coords_list)
    
    output_file = ref_dir / "station_coords.csv"
    df_out.to_csv(output_file, index=False)
    
    print(f"\nSaved coordinate reference to {output_file}")
    print(f"Matched {len(df_out[df_out['status']=='verified'])} stations via OpenAQ.")
    print(f"{len(df_out[df_out['status']=='approx'])} stations need manual checking.")

if __name__ == "__main__":
    fetch_coords()