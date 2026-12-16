import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pytest
from src.predict import predict_price, validate_listing

def test_valid_prediction():
    sample = {
        "room_type": "Entire place",
        "property_type": "Entire apartment",
        "accommodates": 2,
        "bedrooms": 1.0,
        "latitude": 48.8566,
        "longitude": 2.3522,
        "minimum_nights": 1,
        "maximum_nights": 30,
    }
    price = predict_price(sample)
    assert isinstance(price, float)
    assert price > 0

def test_invalid_accommodates():
    bad_sample = {
        "room_type": "Entire place",
        "property_type": "Entire apartment",
        "accommodates": 0,
        "bedrooms": 1.0,
        "latitude": 48.8566,
        "longitude": 2.3522,
        "minimum_nights": 1,
        "maximum_nights": 30,
    }
    with pytest.raises(ValueError, match="accommodates"):
        validate_listing(bad_sample)