"""Master Pipeline: Run the entire backend from scratch."""
import sys
from pathlib import Path
import pandas as pd

# Import all our custom modules
try:
    from src.config import DATA_INTERIM, DATA_PROCESSED
    from src.clean.validation import clean_pipeline
    from src.features.build_features import create_features
    from src.models.xgboost_model import train_models
    from src.spatial.hotspots import find_hotspots
    from src.spatial.idw import run_loso_validation
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from src.config import DATA_INTERIM, DATA_PROCESSED
    from src.clean.validation import clean_pipeline
    from src.features.build_features import create_features
    from src.models.xgboost_model import train_models
    from src.spatial.hotspots import find_hotspots
    from src.spatial.idw import run_loso_validation

def run_pipeline():
    print("="*60)
    print("STARTING AIRCAST DELHI MASTER PIPELINE")
    print("="*60)
    
    # Step 1: Clean
    print("\n[STEP 1] Cleaning Data...")
    df_raw = pd.read_parquet(DATA_INTERIM / "delhi_hourly.parquet")
    df_clean = clean_pipeline(df_raw)
    df_clean.to_parquet(DATA_INTERIM / "delhi_cleaned.parquet")
    
    # Step 2: Features
    print("\n[STEP 2] Building Features...")
    df_features = create_features(df_clean)
    df_features.to_parquet(DATA_PROCESSED / "delhi_features.parquet")
    
    # Step 3: Train Models
    print("\n[STEP 3] Training Models...")
    train_models()
    
    # Step 4: Generate Hotspots
    print("\n[STEP 4] Detecting Hotspots...")
    find_hotspots()
    
    # Step 5: Run Spatial Validation
    print("\n[STEP 5] Running Spatial LOSO Validation...")
    run_loso_validation()
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETE. ALL MODELS AND DATA ARE READY.")
    print("="*60)

if __name__ == "__main__":
    run_pipeline()