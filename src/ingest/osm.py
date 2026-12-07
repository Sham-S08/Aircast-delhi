"""Ingest OpenStreetMap roads and calculate road density per station."""
import sys
from pathlib import Path
import time
import pandas as pd
import geopandas as gpd
import osmnx as ox
from shapely.geometry import Point

try:
    from src.config import DATA_RAW, STATION_COORDS
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[2]))
    from src.config import DATA_RAW, STATION_COORDS

def get_road_features():
    print("Fetching Delhi road network from OpenStreetMap...")
    
    # Fetching a smaller area to avoid server timeout
    for attempt in range(3):
        try:
            G = ox.graph_from_point((28.6139, 77.2090), dist=15000, network_type='drive')
            break
        except Exception as e:
            print(f"OSM Server busy, retrying ({attempt+1}/3)...")
            time.sleep(10)
    else:
        print("OSM Server is completely down right now. Try again later.")
        return

    print("Converting graph to GeoDataFrame...")
    nodes, edges = ox.graph_to_gdfs(G)
    
    print("Calculating road density for each station...")
    results = []
    edges_utm = edges.to_crs(epsg=32643)
    
    for station_id, (lat, lon) in STATION_COORDS.items():
        station_point = Point(lon, lat)
        station_gdf = gpd.GeoDataFrame([{'geometry': station_point}], crs="EPSG:4326").to_crs(epsg=32643)
        buffer_2km = station_gdf.geometry.buffer(2000).iloc[0]
        
        roads_in_buffer = edges_utm[edges_utm.intersects(buffer_2km)]
        total_length_km = roads_in_buffer.geometry.length.sum() / 1000.0
        density = total_length_km / 12.56
        
        results.append({
            'station': station_id,
            'road_density_km_per_sqkm': round(density, 2),
            'total_road_length_km': round(total_length_km, 2)
        })
        
    df_osm = pd.DataFrame(results)
    output_path = DATA_RAW / "delhi_road_features.parquet"
    df_osm.to_parquet(output_path)
    print(f"\nSaved road features for {len(df_osm)} stations to {output_path}")
    print(df_osm.head())

if __name__ == "__main__":
    get_road_features()