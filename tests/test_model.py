from src.data import load_data, FEATURE_NAMES, _synthetic_housing
from src.model import ModelService, ModelNotLoadedError

import pytest


# ---- data ----
def test_load_data_schema():
    X, y, source = load_data()
    assert list(X.columns) == FEATURE_NAMES
    assert len(X) == len(y)
    assert len(X) > 0
    assert isinstance(source, str)


def test_synthetic_has_correct_shape_and_signal():
    X, y = _synthetic_housing(n=1000)
    assert list(X.columns) == FEATURE_NAMES
    assert len(X) == 1000 == len(y)
    # income should correlate positively with price (we built it that way)
    assert X["MedInc"].corr(y) > 0.3


# ---- model service ----
def test_predict_before_load_raises():
    svc = ModelService(model_dir="does-not-exist")
    with pytest.raises(ModelNotLoadedError):
        svc.predict({name: 1.0 for name in FEATURE_NAMES})


def test_load_missing_model_raises():
    svc = ModelService(model_dir="does-not-exist")
    with pytest.raises(ModelNotLoadedError):
        svc.load()


def test_loaded_model_predicts_a_number(trained_model_dir):
    svc = ModelService(model_dir=trained_model_dir).load()
    assert svc.is_loaded
    features = {
        "MedInc": 8.0, "HouseAge": 20, "AveRooms": 6.0, "AveBedrms": 1.0,
        "Population": 1000, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.0,
    }
    value = svc.predict(features)
    assert isinstance(value, float)
    assert 0 < value < 10          # plausible range for this target


def test_higher_income_predicts_higher_price(trained_model_dir):
    svc = ModelService(model_dir=trained_model_dir).load()
    base = {
        "MedInc": 2.0, "HouseAge": 20, "AveRooms": 5.0, "AveBedrms": 1.0,
        "Population": 1000, "AveOccup": 3.0, "Latitude": 34.0, "Longitude": -118.0,
    }
    rich = {**base, "MedInc": 12.0}
    assert svc.predict(rich) > svc.predict(base)


def test_metadata_loaded(trained_model_dir):
    svc = ModelService(model_dir=trained_model_dir).load()
    assert svc.metadata["features"] == FEATURE_NAMES
    assert "metrics" in svc.metadata
    assert "r2" in svc.metadata["metrics"]
