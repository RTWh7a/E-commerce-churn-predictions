from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


_DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "row"
    / "E-commerce_Customer_Segmentation_2026.csv"
)
_REQUIRED_COLUMNS = {
    "customer_id",
    "customer_segment",
    "total_purchases",
    "total_spent_usd",
    "satisfaction_score",
    "days_since_last_purchase",
    "preferred_category_1",
    "preferred_category_2",
    "preferred_category_3",
    "country",
    "city",
    "churn_risk_category",
}


def get_dataframe() -> pd.DataFrame:
    if not _DATASET_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {_DATASET_PATH}")

    customer_df = pd.read_csv(_DATASET_PATH)
    missing_columns = sorted(_REQUIRED_COLUMNS - set(customer_df.columns))
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(missing_columns)
        )
    return customer_df


def get_segment_chart(customer_df: pd.DataFrame) -> go.Figure:
    segment_counts = (
        customer_df.groupby("customer_segment")["customer_id"]
        .nunique()
        .reset_index(name="customers")
    )
    return px.bar(
        segment_counts,
        x="customer_segment",
        y="customers",
        title="Customers by Segment",
        labels={"customer_segment": "Segment", "customers": "Customers"},
    )


def get_spend_by_segment_chart(customer_df: pd.DataFrame) -> go.Figure:
    segment_spend = (
        customer_df.groupby("customer_segment", as_index=False)["total_spent_usd"].sum().sort_values("total_spent_usd", ascending=False))
    return px.bar(
        segment_spend,
        x="customer_segment",
        y="total_spent_usd",
        title="Customer Spend by Segment",
        labels={"customer_segment": "Segment", "total_spent_usd": "Spend (USD)"},
    )


def get_preferred_categories_chart(customer_df: pd.DataFrame) -> go.Figure:
    category_columns = [
        "preferred_category_1",
        "preferred_category_2",
        "preferred_category_3",
    ]
    categories = customer_df[category_columns].melt(value_name="category")["category"]
    categories = categories[categories.notna() & categories.ne("None")]
    category_counts = (
        categories.value_counts()
        .rename_axis("category")
        .reset_index(name="customer_preferences")
        .head(10)
    )
    fig = px.bar(
        category_counts,
        x="customer_preferences",
        y="category",
        orientation="h",
        title="Most Preferred Categories",
        labels={"customer_preferences": "Preferences", "category": "Category"},
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def get_churn_risk_chart(customer_df: pd.DataFrame) -> go.Figure:
    risk_order = ["Very Low", "Low", "Medium", "High", "Very High"]
    risk_counts = (
        customer_df["churn_risk_category"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
        .rename_axis("risk_category")
        .reset_index(name="customers")
    )
    return px.bar(
        risk_counts,
        x="risk_category",
        y="customers",
        title="Customers by Churn Risk",
        category_orders={"risk_category": risk_order},
        labels={"risk_category": "Churn risk", "customers": "Customers"},
    )


def get_top_cities_chart(customer_df: pd.DataFrame) -> go.Figure:
    city_counts = (
        customer_df.groupby(["country", "city"])["customer_id"]
        .nunique()
        .reset_index(name="customers")
        .nlargest(10, "customers")
    )
    city_counts["location"] = (
        city_counts["city"].fillna("Unknown") + ", " + city_counts["country"].fillna("Unknown")
    )
    fig = px.bar(
        city_counts,
        x="customers",
        y="location",
        orientation="h",
        title="Top 10 Customer Locations",
        labels={"customers": "Customers", "location": "City, Country"},
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def get_rfm_charts(
    customer_df: pd.DataFrame,
) -> tuple[go.Figure, go.Figure, go.Figure]:
    top_frequency = customer_df.nlargest(5, "total_purchases").copy()
    top_monetary = customer_df.nlargest(5, "total_spent_usd").copy()
    most_recent = customer_df.nsmallest(5, "days_since_last_purchase").copy()

    top_frequency["customer_id"] = top_frequency["customer_id"].astype(str)
    top_monetary["customer_id"] = top_monetary["customer_id"].astype(str)
    most_recent["customer_id"] = most_recent["customer_id"].astype(str)

    frequency_fig = px.bar(
        top_frequency,
        x="customer_id",
        y="total_purchases",
        title="Top Customers by Purchases",
        labels={"customer_id": "Customer", "total_purchases": "Purchases"},
    )
    monetary_fig = px.bar(
        top_monetary,
        x="customer_id",
        y="total_spent_usd",
        title="Top Customers by Spend",
        labels={"customer_id": "Customer", "total_spent_usd": "Spend (USD)"},
    )
    recency_fig = px.bar(
        most_recent,
        x="customer_id",
        y="days_since_last_purchase",
        title="Most Recent Customers",
        labels={
            "customer_id": "Customer",
            "days_since_last_purchase": "Days Since Last Purchase",
        },
    )
    return frequency_fig, monetary_fig, recency_fig
