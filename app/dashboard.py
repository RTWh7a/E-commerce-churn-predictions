from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_APP_DIR = Path(__file__).resolve().parent
for _path in (str(_PROJECT_ROOT), str(_APP_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import streamlit as st

try:
    from app import helper
except ModuleNotFoundError:
    import helper


def _render_chart(fig) -> None:
    try:
        st.plotly_chart(fig, use_container_width=True)
    except TypeError:
        try:
            st.plotly_chart(fig, width="stretch")
        except TypeError:
            st.plotly_chart(fig)


st.set_page_config(page_title="E-Commerce Customer Segmentation", layout="wide")
st.title("E-Commerce Customer Segmentation")
st.caption(
    "This dashboard summarizes customer-level data. Recency is measured in days "
    "since the last purchase; the dataset does not contain transaction dates or seller locations."
)

try:
    customer_df = helper.get_dataframe()
except (FileNotFoundError, ValueError) as error:
    st.error(f"Unable to load customer data: {error}")
    st.stop()

with st.sidebar:
    st.header("Filters")
    available_segments = sorted(customer_df["customer_segment"].dropna().unique())
    selected_segments = st.multiselect(
        "Customer segment",
        options=available_segments,
        default=available_segments,
    )

    recency_series = customer_df["days_since_last_purchase"].dropna()
    min_recency = int(recency_series.min()) if not recency_series.empty else 0
    max_recency = int(recency_series.max()) if not recency_series.empty else 365
    if min_recency >= max_recency:
        max_recency = min_recency + 1

    recency_range = st.slider(
        "Days since last purchase",
        min_value=min_recency,
        max_value=max_recency,
        value=(min_recency, max_recency),
    )

filtered_df = customer_df[
    customer_df["customer_segment"].isin(selected_segments)
    & customer_df["days_since_last_purchase"].between(*recency_range)
]

if filtered_df.empty:
    st.info("No customers match the selected filters.")
    st.stop()

metric_columns = st.columns(4)
metric_columns[0].metric("Customers", f"{filtered_df['customer_id'].nunique():,}")
metric_columns[1].metric(
    "Reported purchases", f"{filtered_df['total_purchases'].sum():,.0f}"
)
metric_columns[2].metric(
    "Customer spend", f"${filtered_df['total_spent_usd'].sum():,.2f}"
)
metric_columns[3].metric(
    "Average satisfaction", f"{filtered_df['satisfaction_score'].mean():.2f} / 5"
)

left, right = st.columns(2)
with left:
    _render_chart(helper.get_segment_chart(filtered_df))
with right:
    _render_chart(helper.get_spend_by_segment_chart(filtered_df))

left, right = st.columns(2)
with left:
    _render_chart(helper.get_preferred_categories_chart(filtered_df))
with right:
    _render_chart(helper.get_churn_risk_chart(filtered_df))

left, right = st.columns(2)
with left:
    _render_chart(helper.get_top_cities_chart(filtered_df))
with right:
    frequency_fig, monetary_fig, recency_fig = helper.get_rfm_charts(filtered_df)
    frequency_tab, monetary_tab, recency_tab = st.tabs(
        ["Frequency", "Monetary", "Recency"]
    )
    with frequency_tab:
        _render_chart(frequency_fig)
    with monetary_tab:
        _render_chart(monetary_fig)
    with recency_tab:
        _render_chart(recency_fig)
