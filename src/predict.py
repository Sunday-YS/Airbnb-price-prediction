import joblib
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "rf_paris.joblib"

REQUIRED_FIELDS = [
    "room_type", "property_type", "accommodates", "bedrooms",
    "latitude", "longitude", "minimum_nights", "maximum_nights"
]

def validate_listing(listing: dict) -> pd.DataFrame:
    missing = [f for f in REQUIRED_FIELDS if f not in listing or listing[f] is None]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    if listing["accommodates"] < 1:
        raise ValueError("accommodates must be at least 1.")
    if listing["bedrooms"] < 0:
        raise ValueError("bedrooms cannot be negative.")
    if not (-90 <= listing["latitude"] <= 90 and -180 <= listing["longitude"] <= 180):
        raise ValueError("Invalid latitude or longitude coordinates.")
    return pd.DataFrame([listing])

def predict_price(listing: dict, model_path: str | Path = DEFAULT_MODEL_PATH) -> float:
    df = validate_listing(listing)
    model_path = Path(model_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    model = joblib.load(model_path)
    
    # Inspecting the preprocessor inside the saved pipeline to get exact numeric vs. categorical columns
    preprocessor = model.named_steps.get("preprocessor") or model.named_steps.get("prep")
    if preprocessor is None:
        raise ValueError("The saved model does not contain a recognized preprocessing step.")
    num_cols = preprocessor.transformers_[0][2]
    cat_cols = preprocessor.transformers_[1][2]
    
    # Add missing optional columns with the right dtype (float for numeric, object for categorical)
    for col in num_cols:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    for col in cat_cols:
        if col not in df.columns:
            df[col] = None
        df[col] = df[col].astype("object")
        
    df = df[model.feature_names_in_]
    pred_price = float(np.expm1(model.predict(df)[0]))
    return round(pred_price, 2)

if __name__ == "__main__":
    sample_paris_listing = {
        "room_type": "Entire place",
        "property_type": "Entire apartment",
        "neighbourhood": "Hôtel-de-Ville",
        "latitude": 48.8566,
        "longitude": 2.3522,
        "accommodates": 4,
        "bedrooms": 2.0,
        "minimum_nights": 2,
        "maximum_nights": 30,
        "instant_bookable": "True",          
        "host_is_superhost": "True",         
        "host_has_profile_pic": "True",      
        "host_identity_verified": "True",    
        "host_total_listings_count": 1.0,
        "host_response_time": "within an hour",
        "host_response_rate": 100.0,
        "host_acceptance_rate": 95.0,
        "review_scores_rating": 96.0,
    }
    price = predict_price(sample_paris_listing)
    print(f"Estimated advertised nightly price (Paris): {price:.2f} €")
    print("Disclaimer: Market intelligence estimate only; not a guaranteed pricing recommendation or revenue forecast.")