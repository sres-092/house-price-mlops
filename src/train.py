"""
train.py — the OFFLINE half of the pipeline.

Loads data, trains a regression model, evaluates it on a held-out test set,
and saves two artifacts:
  - model.joblib    : the serialized model
  - metadata.json   : metrics, feature list, data source, timestamp, importances

This is deliberately separate from the serving code (app.py). That separation
is the core MLOps idea: you train occasionally and produce a versioned
artifact; the API just loads that artifact and serves it. You never retrain on
a request.

    python -m src.train                 # full training
    python -m src.train --quick         # small/fast (used by tests)
"""

import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from src.data import load_data, FEATURE_NAMES, TARGET_NAME

MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"


def train_and_save(model_dir="models", n_estimators=200, random_state=42, quick=False):
    """Train, evaluate, and persist the model. Returns the metadata dict."""
    X, y, source = load_data()
    if quick:                         # fast path for tests
        X, y = X.iloc[:2000], y.iloc[:2000]
        n_estimators = 30

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators, random_state=random_state, n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    metrics = {
        "rmse": round(float(np.sqrt(mean_squared_error(y_test, preds))), 4),
        "mae": round(float(mean_absolute_error(y_test, preds)), 4),
        "r2": round(float(r2_score(y_test, preds)), 4),
    }

    importances = {
        name: round(float(v), 4)
        for name, v in zip(FEATURE_NAMES, model.feature_importances_)
    }

    metadata = {
        "model_type": "RandomForestRegressor",
        "n_estimators": n_estimators,
        "features": FEATURE_NAMES,
        "target": TARGET_NAME,
        "target_units": "median house value in units of $100,000",
        "data_source": source,
        "metrics": metrics,
        "feature_importances": importances,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, MODEL_FILENAME))
    with open(os.path.join(model_dir, METADATA_FILENAME), "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main():
    p = argparse.ArgumentParser(description="train the house price model")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--n-estimators", type=int, default=200)
    p.add_argument("--quick", action="store_true", help="fast training (tests)")
    args = p.parse_args()

    print("Loading data and training...")
    meta = train_and_save(args.model_dir, args.n_estimators, quick=args.quick)
    m = meta["metrics"]
    print(f"Data source : {meta['data_source']}")
    print(f"Metrics     : RMSE={m['rmse']}  MAE={m['mae']}  R2={m['r2']}")
    print(f"Saved       : {args.model_dir}/{MODEL_FILENAME} (+ {METADATA_FILENAME})")


if __name__ == "__main__":
    main()
