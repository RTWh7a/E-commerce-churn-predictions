"""Gradio Churn Prediction App — powered by churn_model_bundle.joblib.

The bundle format (produced by E_commerce_v2.ipynb):
    {
        "model_name":        str,
        "pipeline":          sklearn.Pipeline,  # handles its own preprocessing
        "optimal_threshold": float,
        "features":          list[str],
    }

Usage (from project root):
    python -m app.customer_segmentation_gradio
    # or:
    python app/customer_segmentation_gradio.py
"""

from pathlib import Path
import sys
from typing import Any

# Ensure project root is in sys.path so 'app' can be resolved when run directly
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_APP_DIR = Path(__file__).resolve().parent
for _path in (str(_PROJECT_ROOT), str(_APP_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gradio as gr
import joblib
import pandas as pd

try:
    from app.model_features import (
        BUNDLE_ENGINEERED_FEATURES,
        engineer_bundle_features,
    )
except ModuleNotFoundError:
    from model_features import (
        BUNDLE_ENGINEERED_FEATURES,
        engineer_bundle_features,
    )

_MODEL_PATH = _PROJECT_ROOT / "Models" / "churn_model_bundle.joblib"
_DATA_PATH = _PROJECT_ROOT / "data" / "row" / "E-commerce_Customer_Segmentation_2026.csv"
_MISSING_CHOICE = "__MISSING_CATEGORY__"


def load_resources() -> tuple:
    """Load the model bundle and reference dataset.

    Returns
    -------
    pipeline, reference_data, feature_names, threshold, model_name
    """
    if not _MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model bundle not found at: {_MODEL_PATH}")

    bundle = joblib.load(_MODEL_PATH)
    if not isinstance(bundle, dict):
        raise TypeError(f"Expected a dict bundle, got {type(bundle).__name__}")

    required_keys = {"pipeline", "optimal_threshold", "features"}
    missing_keys = required_keys - bundle.keys()
    if missing_keys:
        raise ValueError(f"Model bundle is missing keys: {missing_keys}")

    pipeline = bundle["pipeline"]
    feature_names: list[str] = bundle["features"]
    threshold: float = float(bundle["optimal_threshold"])
    model_name: str = bundle.get("model_name", "Pipeline")

    if not _DATA_PATH.is_file():
        raise FileNotFoundError(f"Reference dataset not found at: {_DATA_PATH}")
    reference_data = pd.read_csv(_DATA_PATH)

    return pipeline, reference_data, feature_names, threshold, model_name


def predict_customer(
    customer: dict[str, Any],
    pipeline: Any,
    feature_names: list[str],
    threshold: float,
) -> dict[str, Any]:
    """Run the pipeline on a single raw customer dict.

    Steps:
        1. Build a single-row DataFrame from the raw customer inputs.
        2. Call engineer_bundle_features() to add behavioral derived columns.
        3. Slice to the ordered feature list the pipeline expects.
        4. Call pipeline.predict_proba() — the pipeline's internal preprocessor
           handles imputation, encoding, and scaling.
        5. Apply the optimal threshold.
    """
    df_raw = pd.DataFrame([customer])
    df_engineered = engineer_bundle_features(df_raw)

    missing_cols = [f for f in feature_names if f not in df_engineered.columns]
    if missing_cols:
        raise ValueError(
            f"Feature engineering did not produce expected columns: {missing_cols}"
        )

    input_frame = df_engineered[feature_names]

    # Determine the index of class=1 (high churn risk)
    clf = pipeline.named_steps.get("clf", pipeline[-1])
    classes = list(getattr(clf, "classes_", [0, 1]))
    high_risk_idx = classes.index(1) if 1 in classes else 1

    proba = pipeline.predict_proba(input_frame)[0, high_risk_idx]
    prediction = int(proba >= threshold)

    return {
        "prediction": prediction,
        "risk_label": "high_churn_risk" if prediction == 1 else "lower_churn_risk",
        "high_risk_probability": float(proba),
        "threshold": threshold,
    }


def build_app() -> gr.Blocks:
    """Construct and return the Gradio Blocks UI."""
    pipeline, reference_data, feature_names, threshold, model_name = load_resources()

    # Raw features the user must supply (exclude auto-engineered features)
    raw_features = [f for f in feature_names if f not in BUNDLE_ENGINEERED_FEATURES]

    # Classify raw features by dtype from reference dataset
    numeric_features = [
        f for f in raw_features
        if f in reference_data.columns
        and pd.api.types.is_numeric_dtype(reference_data[f])
    ]
    categorical_features = [
        f for f in raw_features
        if f in reference_data.columns
        and not pd.api.types.is_numeric_dtype(reference_data[f])
        and f != "social_media_presence"
    ]

    # Ordered list of input fields that maps positionally to Gradio components
    input_fields = numeric_features + categorical_features + ["social_media_presence"]
    components: list[Any] = []
    missing_choices: dict[str, str] = {}  # sentinel → actual None later

    with gr.Blocks(title="E-Commerce Churn Risk Prediction") as demo:
        gr.Markdown(
            f"# 🛒 E-Commerce Customer Churn Risk Prediction\n"
            f"Powered by the **{model_name}** pipeline bundle (`{_MODEL_PATH.name}`).  \n"
            f"Decision threshold: **{threshold:.1%}** (OOF F1-optimal)."
        )

        # ── Numeric tab ───────────────────────────────────────────────────────
        with gr.Tab("📊 Numeric Features"):
            for start in range(0, len(numeric_features), 3):
                with gr.Row():
                    for feature in numeric_features[start: start + 3]:
                        series = pd.to_numeric(
                            reference_data[feature], errors="coerce"
                        ).dropna()
                        default_value = float(series.median()) if not series.empty else 0.0
                        components.append(
                            gr.Number(
                                label=feature,
                                value=default_value,
                                precision=4,
                            )
                        )

        # ── Categorical tab ───────────────────────────────────────────────────
        with gr.Tab("🏷️ Categorical Features"):
            for start in range(0, len(categorical_features), 3):
                with gr.Row():
                    for feature in categorical_features[start: start + 3]:
                        values = sorted(
                            reference_data[feature].dropna().astype(str).unique()
                        )
                        # Build a unique sentinel that cannot collide with real values
                        missing_choice = _MISSING_CHOICE
                        while missing_choice in values:
                            missing_choice += "_"
                        missing_choices[feature] = missing_choice

                        choices = [("Missing / Unknown", missing_choice)] + [
                            (v, v) for v in values
                        ]
                        mode = reference_data[feature].dropna().astype(str).mode()
                        default_value = (
                            mode.iloc[0]
                            if not mode.empty and mode.iloc[0] in values
                            else missing_choice
                        )
                        components.append(
                            gr.Dropdown(
                                choices=choices,
                                value=default_value,
                                label=feature,
                                allow_custom_value=True,
                            )
                        )

        # ── Social media tab ──────────────────────────────────────────────────
        with gr.Tab("📱 Social Media"):
            social_series = (
                reference_data["social_media_presence"].dropna().astype(str)
                if "social_media_presence" in reference_data.columns
                else pd.Series(dtype=str)
            )
            social_default = social_series.mode().iloc[0] if not social_series.empty else ""
            components.append(
                gr.Textbox(
                    label="social_media_presence",
                    value=social_default,
                    info=(
                        "Comma-separated platforms active for this customer "
                        "(e.g. 'Facebook, Instagram, TikTok'). Leave blank if none."
                    ),
                )
            )

        # ── Output + predict button ───────────────────────────────────────────
        result = gr.JSON(label="Prediction Result")
        predict_button = gr.Button("🔮 Predict Churn Risk", variant="primary")

        def run_prediction(*values: Any) -> dict[str, Any]:
            customer: dict[str, Any] = dict(zip(input_fields, values, strict=True))

            # Map categorical sentinels back to None (missing)
            for feature in categorical_features:
                if customer.get(feature) == missing_choices.get(feature):
                    customer[feature] = None

            # Treat blank social media as missing
            social_val = customer.get("social_media_presence", "")
            customer["social_media_presence"] = (
                social_val.strip() if isinstance(social_val, str) and social_val.strip()
                else None
            )

            try:
                return predict_customer(customer, pipeline, feature_names, threshold)
            except Exception as exc:  # noqa: BLE001
                raise gr.Error(f"Prediction failed: {exc}") from exc

        predict_button.click(
            fn=run_prediction,
            inputs=components,
            outputs=result,
        )

    return demo


if __name__ == "__main__":
    build_app().launch()
