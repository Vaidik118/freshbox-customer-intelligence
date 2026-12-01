from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]


st.set_page_config(
    page_title="FreshBox City Order Forecast",
    page_icon="📈",
    layout="wide"
)


@st.cache_data
def load_forecast_data():

    forecast_df = pd.read_csv(
        PROJECT_ROOT / "outputs/orders_forecast.csv"
    )

    city_metrics_df = pd.read_csv(
        PROJECT_ROOT / "outputs/forecast_city_metrics.csv"
    )

    validation_df = pd.read_csv(
        PROJECT_ROOT / "outputs/forecast_validation_metrics.csv"
    )

    forecast_df["date"] = pd.to_datetime(
        forecast_df["date"]
    )

    return forecast_df, city_metrics_df, validation_df


st.title("📈 FreshBox City Order Forecast")

st.write(
    "Explore predicted daily order demand across FreshBox cities."
)

st.warning(
    "Historical forecast analysis: June 1–28, 2026. "
    "These predictions are not a forecast for upcoming dates."
)


try:

    forecast_df, city_metrics_df, validation_df = (
        load_forecast_data()
    )

except Exception as error:

    st.error(f"Unable to load forecast files: {error}")
    st.stop()


# ---------------------------------------------
# FORECAST SUMMARY
# ---------------------------------------------

total_forecast_orders = forecast_df["predicted_orders"].sum()

total_cities = forecast_df["city"].nunique()

total_days = forecast_df["date"].nunique()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Forecast Period",
    f"{forecast_df['date'].min():%d %b} – "
    f"{forecast_df['date'].max():%d %b %Y}"
)

col2.metric(
    "Cities Covered",
    total_cities
)

col3.metric(
    "Total Predicted Orders",
    f"{total_forecast_orders:,.0f}"
)


st.divider()


# ---------------------------------------------
# MODEL VALIDATION
# ---------------------------------------------

st.header("Model Validation")

st.caption(
    "Performance was measured on a held-out validation period "
    "from May 4–31, 2026."
)

st.dataframe(
    validation_df.round(2),
    width="stretch",
    hide_index=True
)


# ---------------------------------------------
# CITY SELECTOR
# ---------------------------------------------

st.divider()

st.header("City-Level Forecast")

cities = sorted(
    forecast_df["city"].unique()
)

selected_city = st.selectbox(
    "Select a city",
    cities
)


city_forecast = forecast_df[
    forecast_df["city"] == selected_city
].sort_values("date")


city_metrics = city_metrics_df[
    city_metrics_df["city"] == selected_city
]


# ---------------------------------------------
# CITY METRICS
# ---------------------------------------------

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Predicted Orders",
    f"{city_forecast['predicted_orders'].sum():,.0f}"
)

col2.metric(
    "Average Daily Orders",
    f"{city_forecast['predicted_orders'].mean():,.1f}"
)

if not city_metrics.empty:

    col3.metric(
        "Validation WAPE",
        f"{city_metrics.iloc[0]['WAPE (%)']:.2f}%"
    )

else:

    col3.metric(
        "Validation WAPE",
        "Not available"
    )


# ---------------------------------------------
# DAILY FORECAST CHART
# ---------------------------------------------

st.subheader(
    f"Daily Order Forecast — {selected_city}"
)

fig = px.line(
    city_forecast,
    x="date",
    y="predicted_orders",
    markers=True,
    title=f"Predicted Daily Orders in {selected_city}",
    labels={
        "date": "Date",
        "predicted_orders": "Predicted Orders"
    }
)

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Predicted Orders",
    hovermode="x unified"
)

st.plotly_chart(
    fig,
    width="stretch"
)


# ---------------------------------------------
# DAILY FORECAST TABLE
# ---------------------------------------------

st.subheader("Daily Forecast Values")

display_df = city_forecast.copy()

display_df["date"] = display_df["date"].dt.strftime(
    "%d %b %Y"
)

display_df["predicted_orders"] = (
    display_df["predicted_orders"].round(0).astype(int)
)

st.dataframe(
    display_df,
    width="stretch",
    hide_index=True
)


# ---------------------------------------------
# CITY-WISE VALIDATION PERFORMANCE
# ---------------------------------------------

st.divider()

st.header("Forecast Accuracy by City")

st.write(
    "Lower MAE and WAPE values indicate better forecast accuracy."
)

city_metrics_sorted = city_metrics_df.sort_values(
    "WAPE (%)"
)

st.dataframe(
    city_metrics_sorted.round(2),
    width="stretch",
    hide_index=True
)

fig_metrics = px.bar(
    city_metrics_sorted,
    x="city",
    y="WAPE (%)",
    title="Validation WAPE by City",
    labels={
        "city": "City",
        "WAPE (%)": "WAPE (%)"
    }
)

st.plotly_chart(
    fig_metrics,
    width="stretch"
)


# ---------------------------------------------
# DOWNLOAD FORECAST
# ---------------------------------------------

st.divider()

st.download_button(
    label="Download Selected City Forecast CSV",
    data=city_forecast.to_csv(index=False).encode("utf-8"),
    file_name=f"{selected_city.lower()}_orders_forecast.csv",
    mime="text/csv"
)
