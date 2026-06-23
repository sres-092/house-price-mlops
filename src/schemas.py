"""
schemas.py — Pydantic models for request validation and response shape.

These are a big part of why FastAPI is nice: the input is validated against
these types automatically. A request with a missing field or an out-of-range
value gets a clean 422 with a precise error, before our code ever runs.
"""

from pydantic import BaseModel, Field


class HouseFeatures(BaseModel):
    """One house's features (California Housing schema), with sane bounds."""
    MedInc: float = Field(..., ge=0, le=20, description="Median income (in $10,000s)")
    HouseAge: float = Field(..., ge=0, le=60, description="Median house age (years)")
    AveRooms: float = Field(..., gt=0, le=50, description="Average rooms per household")
    AveBedrms: float = Field(..., gt=0, le=10, description="Average bedrooms per household")
    Population: float = Field(..., ge=0, le=50000, description="Block-group population")
    AveOccup: float = Field(..., gt=0, le=100, description="Average household occupancy")
    Latitude: float = Field(..., ge=32, le=42, description="Latitude")
    Longitude: float = Field(..., ge=-125, le=-113, description="Longitude")

    model_config = {
        "json_schema_extra": {
            "example": {
                "MedInc": 5.0, "HouseAge": 25, "AveRooms": 6.0, "AveBedrms": 1.0,
                "Population": 1500, "AveOccup": 3.0, "Latitude": 34.2,
                "Longitude": -118.4,
            }
        }
    }


class PredictionResponse(BaseModel):
    predicted_value: float = Field(..., description="Predicted value (units of $100,000)")
    predicted_price_usd: float = Field(..., description="Predicted value in USD")
    version: str = Field(..., description="Model version (training timestamp)")


class BatchRequest(BaseModel):
    items: list[HouseFeatures]


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
