"""
model.py — the model service.

Loads the trained artifact + metadata ONCE (at app startup) and answers
predictions. Keeping this in its own class makes it easy to test in isolation
and keeps the FastAPI routes thin.
"""

import json
import os

import joblib
import pandas as pd

from src.data import FEATURE_NAMES


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is requested before the model is loaded."""


class ModelService:
    def __init__(self, model_dir=None):
        # Configurable via env so Docker/tests can point at a different path.
        self.model_dir = model_dir or os.environ.get("MODEL_DIR", "models")
        self.model = None
        self.metadata = {}

    def load(self):
        model_path = os.path.join(self.model_dir, "model.joblib")
        meta_path = os.path.join(self.model_dir, "metadata.json")
        if not os.path.exists(model_path):
            raise ModelNotLoadedError(
                f"No model at {model_path}. Run `python -m src.train` first."
            )
        self.model = joblib.load(model_path)
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                self.metadata = json.load(f)
        return self

    @property
    def is_loaded(self):
        return self.model is not None

    @property
    def version(self):
        return self.metadata.get("trained_at", "unknown")

    def predict(self, features: dict) -> float:
        if self.model is None:
            raise ModelNotLoadedError("Model not loaded.")
        # Build the row in the exact training column order — guarding against
        # silent feature-misalignment, a classic production ML bug.
        row = pd.DataFrame(
            [[features[name] for name in FEATURE_NAMES]], columns=FEATURE_NAMES
        )
        return float(self.model.predict(row)[0])
