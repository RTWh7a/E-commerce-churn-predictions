"""Shared feature definitions and engineering helpers for the churn model bundle.

The new model bundle (churn_model_bundle.joblib) wraps a sklearn Pipeline that
performs its own preprocessing internally.  This module exposes:

  - BUNDLE_RAW_FEATURES : ordered list of raw columns the pipeline expects as
    input (mirrors X_strict from E_commerce_v2.ipynb).
  - engineer_bundle_features : applies the same behavioral feature engineering
    as v2's engineer_behavioral_features() so that the pipeline receives every
    derived column it was trained on.

The old MODEL_DERIVED_FEATURES / MODEL_DERIVED_INPUTS / engineer_model_features
symbols are kept for backward-compatibility but marked deprecated.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# New bundle feature contract
# ---------------------------------------------------------------------------

# Columns dropped during training (leakage / id / post-hoc financial)
_DIRECT_LEAK_AND_NOISE_COLS: set[str] = {
    "customer_id", "dataset_year", "city", "social_media_presence",
    "loyalty_tier_clean",
    "churn_risk_score", "churn_risk_category",
    "customer_health_score", "health_status",
    "rfm_score", "rfm_category", "recency_score", "activity_status",
    "purchase_frequency", "satisfaction_level", "Target_Churn",
}

_POST_HOC_FINANCIAL_COLS: set[str] = {
    "customer_lifetime_value_usd", "clv_category",
    "customer_profitability_usd", "profitability_category",
}

# Features engineered *inside* engineer_bundle_features (derived from raw cols)
BUNDLE_ENGINEERED_FEATURES: set[str] = {
    "has_loyalty_tier",
    "num_preferred_categories",
    "social_facebook",
    "social_instagram",
    "social_twitter",
    "social_tiktok",
    "social_youtube",
    "social_linkedin",
    "social_platform_count",
    "return_rate",
    "complaint_rate",
    "friction_index",
    "purchases_per_month",
    "spend_per_month",
    "avg_days_between_orders",
    "recency_to_cycle_ratio",
    "engagement_funnel_score",
}

# Raw columns required from the user before feature engineering
# (everything the pipeline sees that is NOT an engineered feature)
BUNDLE_REQUIRED_RAW_INPUTS: set[str] = {
    # demographics & account
    "age", "age_group", "gender", "country",
    "income_bracket", "education_level", "employment_type", "marital_status",
    "tenure_months",
    # purchase behaviour
    "total_purchases", "avg_order_value_usd", "total_spent_usd",
    "days_since_last_purchase",
    # preferred categories
    "preferred_category_1", "preferred_category_2", "preferred_category_3",
    # channel / device / payment
    "shopping_channel", "device_used", "payment_method",
    # service friction
    "return_count", "complaint_count",
    # satisfaction & loyalty
    "satisfaction_score", "loyalty_tier",
    # engagement metrics
    "email_open_rate", "click_through_rate", "conversion_rate",
    # social (raw string — split into platform flags by engineer_bundle_features)
    "social_media_presence",
    # scoring columns retained as numeric features (not post-hoc)
    "segment_category",
    "customer_value_category",
    "behavior_segment",
    "device_preference",
    "clv_category",           # NOTE: excluded from X_strict in v2; kept for reference
}

# Platforms supported by the social media flag extraction
_SOCIAL_PLATFORMS: tuple[str, ...] = (
    "Facebook", "Instagram", "Twitter", "TikTok", "YouTube", "LinkedIn",
)

_PREFERRED_CATEGORIES: tuple[str, ...] = (
    "preferred_category_1",
    "preferred_category_2",
    "preferred_category_3",
)


# ---------------------------------------------------------------------------
# V2 feature engineering  (mirrors engineer_behavioral_features in v2 notebook)
# ---------------------------------------------------------------------------

def engineer_bundle_features(data: pd.DataFrame) -> pd.DataFrame:
    """Apply all behavioral feature engineering used in E_commerce_v2.ipynb.

    Accepts a DataFrame of raw customer rows and returns an enriched DataFrame
    ready to be fed into the bundle's sklearn Pipeline.  The pipeline will
    handle its own imputation, encoding and scaling internally.

    Parameters
    ----------
    data:
        One or more raw customer rows.  Must contain at minimum the columns
        listed in BUNDLE_REQUIRED_RAW_INPUTS (minus the engineered ones).

    Returns
    -------
    pd.DataFrame
        Input DataFrame with additional engineered columns appended.
    """
    out = data.copy()

    # 1. Loyalty-tier missingness indicator
    out["has_loyalty_tier"] = out["loyalty_tier"].notna().astype(int)
    out["loyalty_tier"] = out["loyalty_tier"].fillna("No_Tier_Dormant")

    # 2. Preferred category count + fill missing categories
    out["num_preferred_categories"] = out[list(_PREFERRED_CATEGORIES)].notna().sum(axis=1)
    for col in ("preferred_category_2", "preferred_category_3"):
        if col in out.columns:
            out[col] = out[col].fillna("None")

    # 3. Social media platform flags
    smp = out["social_media_presence"].fillna("") if "social_media_presence" in out.columns else pd.Series("", index=out.index)
    for platform in _SOCIAL_PLATFORMS:
        out[f"social_{platform.lower()}"] = smp.str.contains(platform, regex=False).astype(int)
    out["social_platform_count"] = out[[f"social_{p.lower()}" for p in _SOCIAL_PLATFORMS]].sum(axis=1)

    # 4. Safe denominators
    purchases_safe = out["total_purchases"].clip(lower=1)
    tenure_safe = out["tenure_months"].clip(lower=1)

    # 5. Behavioral velocity & service friction ratios
    out["return_rate"] = out["return_count"] / purchases_safe
    out["complaint_rate"] = out["complaint_count"] / purchases_safe
    out["friction_index"] = out["return_count"] + 2.0 * out["complaint_count"]
    out["purchases_per_month"] = out["total_purchases"] / tenure_safe
    out["spend_per_month"] = out["total_spent_usd"] / tenure_safe
    out["avg_days_between_orders"] = (out["tenure_months"] * 30.0) / purchases_safe
    out["recency_to_cycle_ratio"] = (
        out["days_since_last_purchase"]
        / out["avg_days_between_orders"].clip(lower=1.0)
    )

    # 6. Engagement funnel score
    out["engagement_funnel_score"] = (
        0.20 * out["email_open_rate"]
        + 0.30 * out["click_through_rate"]
        + 0.50 * out["conversion_rate"]
    )

    return out


def engineer_bundle_row(customer: Mapping[str, Any]) -> pd.DataFrame:
    """Engineer features for a single customer dict and return a one-row DataFrame."""
    df = pd.DataFrame([dict(customer)])
    return engineer_bundle_features(df)


# ---------------------------------------------------------------------------
# Backward-compatible symbols (v1 CatBoost model — kept for reference)
# ---------------------------------------------------------------------------

MODEL_DERIVED_FEATURES: set[str] = {
    "has_loyalty_tier",
    "num_preferred_categories",
    "social_facebook",
    "social_instagram",
    "social_twitter",
    "social_tiktok",
    "social_youtube",
    "social_linkedin",
    "social_platform_count",
    "return_rate",
    "complaint_rate",
    "friction_index",
    "purchases_per_month",
    "spend_per_month",
    "clv_to_cac_ratio",
    "net_margin_ratio",
    "engagement_funnel_score",
}

MODEL_DERIVED_INPUTS: set[str] = {"social_media_presence"}


def _is_missing(value: Any) -> bool:
    return value is None or bool(pd.isna(value))


def engineer_model_features(customer: Mapping[str, Any]) -> dict[str, Any]:
    """Legacy feature engineering for the old tuned_catboost_model.pkl.

    .. deprecated::
        Use engineer_bundle_features() / engineer_bundle_row() for the new
        churn_model_bundle.joblib pipeline bundle instead.
    """
    row = dict(customer)

    row["has_loyalty_tier"] = int(not _is_missing(row.get("loyalty_tier")))
    row["num_preferred_categories"] = sum(
        not _is_missing(row.get(feature)) for feature in _PREFERRED_CATEGORIES
    )

    for feature in ("preferred_category_2", "preferred_category_3"):
        if _is_missing(row.get(feature)):
            row[feature] = "None"
    if _is_missing(row.get("loyalty_tier")):
        row["loyalty_tier"] = "No_Tier_Dormant"

    social_media_presence = row.get("social_media_presence")
    if _is_missing(social_media_presence):
        social_media_presence = ""
    if not isinstance(social_media_presence, str):
        raise ValueError("'social_media_presence' must be a string or null.")

    social_flags = {}
    for platform in _SOCIAL_PLATFORMS:
        feature = f"social_{platform.lower()}"
        social_flags[feature] = int(platform in social_media_presence)
    row.update(social_flags)
    row["social_platform_count"] = sum(social_flags.values())

    try:
        purchases = float(row["total_purchases"])
        tenure = float(row["tenure_months"])
        total_spent = float(row["total_spent_usd"])
        return_count = float(row["return_count"])
        complaint_count = float(row["complaint_count"])
        clv = float(row["customer_lifetime_value_usd"])
        cac = float(row["customer_acquisition_cost_usd"])
        profitability = float(row["customer_profitability_usd"])
        email_open_rate = float(row["email_open_rate"])
        click_through_rate = float(row["click_through_rate"])
        conversion_rate = float(row["conversion_rate"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid numeric field in customer data: {exc}") from exc

    safe_purchases = max(purchases, 1.0)
    safe_tenure = max(tenure, 1.0)

    row["return_rate"] = return_count / safe_purchases
    row["complaint_rate"] = complaint_count / safe_purchases
    row["friction_index"] = return_count + 2.0 * complaint_count
    row["purchases_per_month"] = purchases / safe_tenure
    row["spend_per_month"] = total_spent / safe_tenure
    row["clv_to_cac_ratio"] = clv / max(cac, 1.0)
    row["net_margin_ratio"] = profitability / max(total_spent, 1.0)
    row["engagement_funnel_score"] = (
        email_open_rate * 0.2
        + click_through_rate * 0.3
        + conversion_rate * 0.5
    )

    return row
