"""Streamlit Churn Prediction App — powered by churn_model_bundle.joblib.

The bundle format (produced by E_commerce_v2.ipynb):
    {
        "model_name":        str,
        "pipeline":          sklearn.Pipeline,  # handles its own preprocessing
        "optimal_threshold": float,
        "features":          list[str],
    }

Usage (from project root):
    streamlit run app/customer_segmentation_app.py
"""

from pathlib import Path
import sys
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_APP_DIR = Path(__file__).resolve().parent
for _path in (str(_PROJECT_ROOT), str(_APP_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import joblib
import pandas as pd
import streamlit as st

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
_MISSING_CHOICE = "Missing / Unknown"


@st.cache_resource
def load_resources() -> tuple:
    """Load the model bundle and reference dataset."""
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

    return pipeline, feature_names, threshold, model_name, reference_data


def predict_customer(
    customer: dict[str, Any],
    pipeline: Any,
    feature_names: list[str],
    threshold: float,
) -> dict[str, Any]:
    """Run the pipeline on a single raw customer dict."""
    df_raw = pd.DataFrame([customer])
    df_engineered = engineer_bundle_features(df_raw)

    missing_cols = [f for f in feature_names if f not in df_engineered.columns]
    if missing_cols:
        raise ValueError(
            f"Feature engineering did not produce expected columns: {missing_cols}"
        )

    input_frame = df_engineered[feature_names]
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


def main() -> None:
    st.set_page_config(page_title="E-Commerce Churn Prediction", layout="wide")
    st.title("🛒 E-Commerce Customer Churn Risk Prediction")
    st.caption(
        "Powered by the v2 production-grade sklearn Pipeline bundle "
        f"(`{_MODEL_PATH.name}`)."
    )

    try:
        pipeline, feature_names, threshold, model_name, reference_data = load_resources()
    except Exception as exc:
        st.error(f"Failed to load model resources: {exc}")
        st.stop()

    # Determine which raw inputs to show (exclude auto-engineered features)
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

    customer_inputs: dict[str, Any] = {}

    st.sidebar.header(f"🤖 Model: {model_name}")
    st.sidebar.metric("Decision Threshold", f"{threshold:.1%}")
    st.sidebar.caption(
        "The threshold was selected on out-of-fold training predictions "
        "to maximise F1-score without touching the holdout test set."
    )

    tab_num, tab_cat, tab_social = st.tabs(
        ["📊 Numeric Features", "🏷️ Categorical Features", "📱 Social Media"]
    )

    with tab_num:
        st.subheader("Numeric Customer Attributes")
        cols = st.columns(3)
        for i, feature in enumerate(numeric_features):
            series = pd.to_numeric(reference_data[feature], errors="coerce").dropna()
            default_val = float(series.median()) if not series.empty else 0.0
            with cols[i % 3]:
                customer_inputs[feature] = st.number_input(
                    label=feature,
                    value=default_val,
                    format="%.4f" if default_val < 10 else "%.2f",
                    key=f"num_{feature}",
                )

    with tab_cat:
        st.subheader("Categorical Customer Attributes")
        cols = st.columns(3)
        for i, feature in enumerate(categorical_features):
            unique_vals = sorted(
                reference_data[feature].dropna().astype(str).unique()
            )
            choices = [_MISSING_CHOICE] + unique_vals
            mode_series = reference_data[feature].dropna().astype(str).mode()
            default_choice = (
                mode_series.iloc[0]
                if not mode_series.empty and mode_series.iloc[0] in unique_vals
                else _MISSING_CHOICE
            )
            with cols[i % 3]:
                selected = st.selectbox(
                    label=feature,
                    options=choices,
                    index=choices.index(default_choice),
                    key=f"cat_{feature}",
                )
                customer_inputs[feature] = (
                    None if selected == _MISSING_CHOICE else selected
                )

    with tab_social:
        st.subheader("Social Media Presence")
        social_series = (
            reference_data["social_media_presence"].dropna().astype(str)
            if "social_media_presence" in reference_data.columns
            else pd.Series(dtype=str)
        )
        social_default = social_series.mode().iloc[0] if not social_series.empty else ""
        social_val = st.text_input(
            "social_media_presence",
            value=social_default,
            help="Comma-separated platforms active for this customer "
                 "(e.g. 'Facebook, Instagram, TikTok'). Leave blank if none.",
            key="social_input",
        )
        customer_inputs["social_media_presence"] = (
            social_val.strip() if social_val.strip() else None
        )
        st.info(
            "Supported platforms: **Facebook**, **Instagram**, **Twitter**, "
            "**TikTok**, **YouTube**, **LinkedIn**"
        )

    st.markdown("---")

    if st.button("🔮 Predict Churn Risk", type="primary", use_container_width=True):
        try:
            result = predict_customer(customer_inputs, pipeline, feature_names, threshold)
            prediction = result["prediction"]
            prob = result["high_risk_probability"]

            res_cols = st.columns(3)
            with res_cols[0]:
                if prediction == 1:
                    st.error("## ⚠️ HIGH CHURN RISK")
                else:
                    st.success("## ✅ LOWER CHURN RISK")
            with res_cols[1]:
                st.metric("Churn Probability", f"{prob:.1%}")
            with res_cols[2]:
                st.metric("Decision Threshold", f"{threshold:.1%}")

            st.progress(min(max(prob, 0.0), 1.0))
            with st.expander("📋 Full Prediction Details"):
                st.json(result)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


if __name__ == "__main__":
    main()
