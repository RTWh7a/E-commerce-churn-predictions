"""FastAPI churn-risk prediction API — powered by churn_model_bundle.joblib.

The bundle is a dict produced by E_commerce_v2.ipynb:
    {
        "model_name":        str,          # e.g. "CatBoost"
        "pipeline":          sklearn.Pipeline,  # preprocessor + classifier
        "optimal_threshold": float,
        "features":          list[str],    # ordered feature names the pipeline expects
    }

The pipeline performs its own imputation, encoding, and scaling internally, so
this API applies engineer_bundle_features() first, then feeds the resulting
DataFrame directly into pipeline.predict_proba().
"""

from contextlib import asynccontextmanager
import math
from pathlib import Path
import sys
from typing import Any, AsyncGenerator

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

try:
    from app.model_features import (
        engineer_bundle_features,
        BUNDLE_ENGINEERED_FEATURES,
    )
except ModuleNotFoundError:
    from model_features import (
        engineer_bundle_features,
        BUNDLE_ENGINEERED_FEATURES,
    )

_MODEL_PATH = _PROJECT_ROOT / "Models" / "churn_model_bundle.joblib"

# Required numeric fields that must not be null
_REQUIRED_NUMERIC_INPUTS: set[str] = {
    "return_count",
    "total_purchases",
    "complaint_count",
    "tenure_months",
    "total_spent_usd",
    "email_open_rate",
    "click_through_rate",
    "conversion_rate",
    "days_since_last_purchase",
    "satisfaction_score",
}


class PredictionRequest(BaseModel):
    customer: dict[str, Any]


class BatchPredictionRequest(BaseModel):
    customers: list[dict[str, Any]] = Field(min_length=1, max_length=100)


def _validate_customer(customer: dict[str, Any], feature_names: list[str]) -> None:
    """Validate a raw customer dict against the pipeline's expected feature set."""
    # Required features = pipeline features minus the engineered ones
    # (which are computed by engineer_bundle_features, not supplied by the caller)
    raw_required = [f for f in feature_names if f not in BUNDLE_ENGINEERED_FEATURES]
    missing = sorted(set(raw_required) - customer.keys())
    if missing:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing},
        )

    # Null-check required numeric inputs
    for field in _REQUIRED_NUMERIC_INPUTS:
        if field in customer and customer[field] is None:
            raise HTTPException(
                status_code=422,
                detail=f"'{field}' must be a finite number, not null.",
            )

    # Type-check numeric fields that are present
    for field in _REQUIRED_NUMERIC_INPUTS:
        if field not in customer:
            continue
        value = customer[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise HTTPException(
                status_code=422,
                detail=f"'{field}' must be a finite number.",
            )
        if not math.isfinite(float(value)):
            raise HTTPException(
                status_code=422,
                detail=f"'{field}' must be a finite number (got {value}).",
            )

    # social_media_presence must be a string or null
    smp = customer.get("social_media_presence")
    if smp is not None and not isinstance(smp, str):
        raise HTTPException(
            status_code=422,
            detail="'social_media_presence' must be a string or null.",
        )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    if not _MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model bundle not found at: {_MODEL_PATH}")

    bundle = joblib.load(_MODEL_PATH)
    if not isinstance(bundle, dict):
        raise TypeError(
            f"Expected a dict bundle from {_MODEL_PATH}, got {type(bundle).__name__}"
        )

    required_keys = {"pipeline", "optimal_threshold", "features"}
    missing_keys = required_keys - bundle.keys()
    if missing_keys:
        raise ValueError(f"Model bundle is missing keys: {missing_keys}")

    pipeline = bundle["pipeline"]
    feature_names: list[str] = bundle["features"]
    threshold: float = float(bundle["optimal_threshold"])
    model_name: str = bundle.get("model_name", "unknown")

    # Determine churn class index from the final estimator
    clf = pipeline.named_steps.get("clf", None)
    if clf is None:
        # Try last step
        clf = pipeline[-1]
    classes = list(getattr(clf, "classes_", [0, 1]))
    if 1 not in classes:
        raise ValueError("Pipeline classifier does not expose class '1'.")
    high_risk_class_index = classes.index(1)

    app.state.pipeline = pipeline
    app.state.feature_names = feature_names
    app.state.threshold = threshold
    app.state.model_name = model_name
    app.state.high_risk_class_index = high_risk_class_index
    yield


app = FastAPI(
    title="E-Commerce Customer Churn Risk API",
    description=(
        "Predict high churn risk with the v2 production-grade sklearn Pipeline "
        "bundle (churn_model_bundle.joblib).  The pipeline handles its own "
        "preprocessing; this API applies behavioral feature engineering, then "
        "passes the result to the pipeline."
    ),
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/schema")
def schema() -> dict[str, Any]:
    feature_names: list[str] = app.state.feature_names
    raw_features = [f for f in feature_names if f not in BUNDLE_ENGINEERED_FEATURES]
    engineered = [f for f in feature_names if f in BUNDLE_ENGINEERED_FEATURES]
    return {
        "model_name": app.state.model_name,
        "target": "Target_Churn (1 = high churn risk, 0 = lower churn risk)",
        "classification_threshold": app.state.threshold,
        "required_input_features": raw_features,
        "auto_engineered_features": engineered,
        "total_pipeline_features": len(feature_names),
        "max_batch_size": 100,
        "note": (
            "Supply only the 'required_input_features'. "
            "Engineered features are computed automatically from raw inputs."
        ),
    }


def _predict(customers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pipeline = app.state.pipeline
    feature_names: list[str] = app.state.feature_names
    threshold: float = app.state.threshold
    high_risk_class_index: int = app.state.high_risk_class_index

    # Validate each customer
    for idx, customer in enumerate(customers):
        try:
            _validate_customer(customer, feature_names)
        except HTTPException as exc:
            raise HTTPException(
                status_code=exc.status_code,
                detail={"customer_index": idx, "error": exc.detail},
            ) from exc

    # Build raw DataFrame, apply feature engineering, then reorder columns
    raw_df = pd.DataFrame(customers)
    engineered_df = engineer_bundle_features(raw_df)

    # Keep only the columns the pipeline was trained on (in training order)
    available = set(engineered_df.columns)
    missing_cols = [f for f in feature_names if f not in available]
    if missing_cols:
        raise HTTPException(
            status_code=422,
            detail={
                "error": "Feature engineering produced fewer columns than expected.",
                "missing": missing_cols,
            },
        )
    input_frame = engineered_df[feature_names]

    probabilities = pipeline.predict_proba(input_frame)[:, high_risk_class_index]
    preds = (probabilities >= threshold).astype(int)

    return [
        {
            "prediction": int(pred),
            "risk_label": "high_churn_risk" if int(pred) == 1 else "lower_churn_risk",
            "high_risk_probability": float(prob),
            "threshold": threshold,
        }
        for pred, prob in zip(preds, probabilities)
    ]


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, Any]:
    return {"result": _predict([request.customer])[0]}


@app.post("/predict/batch")
def predict_batch(request: BatchPredictionRequest) -> dict[str, Any]:
    return {"results": _predict(request.customers)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host="127.0.0.1", port=8000, reload=True)
