"""
data.py — load the California Housing dataset.

Tries the real scikit-learn dataset first. If it can't be downloaded (offline
or a restricted network), it falls back to a SYNTHETIC dataset with the exact
same 8-feature schema, so the whole pipeline stays runnable and testable
anywhere. The fallback is always flagged in the returned `source` string and
recorded in the model metadata, so there's never any ambiguity about what the
model was trained on.
"""

import numpy as np
import pandas as pd

# Single source of truth for the feature schema. train.py, the API schema,
# and the model service all import this so column order can never drift.
FEATURE_NAMES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET_NAME = "MedHouseVal"  # median house value, in units of $100,000


def load_data():
    """Return (X: DataFrame, y: Series, source: str)."""
    try:
        from sklearn.datasets import fetch_california_housing
        bunch = fetch_california_housing()
        X = pd.DataFrame(bunch.data, columns=FEATURE_NAMES)
        y = pd.Series(bunch.target, name=TARGET_NAME)
        return X, y, "california_housing (real)"
    except Exception:
        X, y = _synthetic_housing()
        return X, y, "synthetic (offline fallback)"


def _synthetic_housing(n=20000, seed=42):
    """
    A realistic stand-in with the California Housing schema. The target is
    driven mostly by median income and location (as in the real data), so a
    model actually has signal to learn.
    """
    rng = np.random.default_rng(seed)
    med_inc = rng.gamma(shape=2.0, scale=1.8, size=n).clip(0.5, 15)
    house_age = rng.uniform(1, 52, n)
    ave_rooms = rng.normal(5.4, 1.5, n).clip(2, 12)
    ave_bedrms = rng.normal(1.1, 0.15, n).clip(0.8, 2.0)
    population = rng.gamma(shape=2.0, scale=700, size=n).clip(3, 35000)
    ave_occup = rng.normal(3.0, 1.0, n).clip(1, 8)
    latitude = rng.uniform(32.5, 42.0, n)
    longitude = rng.uniform(-124.3, -114.3, n)

    noise = rng.normal(0, 0.25, n)
    target = (
        0.45 * med_inc
        + 0.045 * (42 - latitude)        # rough "more southern = pricier" proxy
        + 0.05 * ave_rooms
        - 0.02 * ave_occup
        + 0.3
        + noise
    ).clip(0.15, 5.0)

    X = pd.DataFrame({
        "MedInc": med_inc, "HouseAge": house_age, "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrms, "Population": population,
        "AveOccup": ave_occup, "Latitude": latitude, "Longitude": longitude,
    })
    y = pd.Series(target, name=TARGET_NAME)
    return X, y
