"""API tests — hit the real routes with FastAPI's TestClient."""

VALID = {
    "MedInc": 5.0, "HouseAge": 25, "AveRooms": 6.0, "AveBedrms": 1.0,
    "Population": 1500, "AveOccup": 3.0, "Latitude": 34.2, "Longitude": -118.4,
}


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["service"] == "house-price-predictor"


def test_health_reports_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["model_loaded"] is True


def test_model_info(client):
    r = client.get("/model/info")
    assert r.status_code == 200
    body = r.json()
    assert "metrics" in body
    assert body["model_type"] == "RandomForestRegressor"


def test_predict_returns_prediction(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert "predicted_value" in body
    assert body["predicted_price_usd"] == round(body["predicted_value"] * 100_000, 2)
    assert body["predicted_value"] > 0


def test_predict_validation_error_on_out_of_range(client):
    bad = {**VALID, "MedInc": -5}      # below the ge=0 bound
    r = client.post("/predict", json=bad)
    assert r.status_code == 422        # FastAPI/Pydantic validation


def test_predict_missing_field_is_422(client):
    incomplete = {k: v for k, v in VALID.items() if k != "Latitude"}
    r = client.post("/predict", json=incomplete)
    assert r.status_code == 422


def test_batch_prediction(client):
    r = client.post("/predict/batch", json={"items": [VALID, VALID]})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2
    assert all(p["predicted_value"] > 0 for p in preds)
