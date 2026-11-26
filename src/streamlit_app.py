"""Streamlit real-time environmental risk dashboard."""

from pathlib import Path
import sys
import time

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import categorize_aqi, get_mongo_collection  # noqa: E402

st.set_page_config(page_title="Real-Time Environmental Risk Dashboard", layout="wide")
st.title("Real-Time Environmental Risk Evaluation System")
st.markdown("### Monitoring Air Quality with MongoDB Atlas + Machine Learning + Streamlit")


def fetch_recent_data(limit: int = 100) -> pd.DataFrame:
    """Fetch the most recent AQI records from MongoDB Atlas."""
    collection = get_mongo_collection()
    records = list(collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit))
    df = pd.DataFrame(records)
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
        df = df.dropna(subset=["timestamp", "aqi"])
    return df


# Sidebar controls
refresh_rate = st.sidebar.slider("Refresh Interval (seconds)", min_value=10, max_value=300, value=60)
record_limit = st.sidebar.slider("Records to Display", min_value=20, max_value=500, value=100)
auto_refresh = st.sidebar.checkbox("Enable Auto-Refresh", value=False)
st.sidebar.info("Data Source: World Air Quality Index (WAQI) API via MongoDB Atlas")

if st.sidebar.button("Refresh Now"):
    st.rerun()

try:
    df = fetch_recent_data(limit=record_limit)
except EnvironmentError as exc:
    st.error(str(exc))
    st.stop()

if df.empty:
    st.warning("No air quality data available in MongoDB yet. Run `python src/ingest.py` first.")
else:
    latest = df.iloc[0]
    city = latest.get("city", "Unknown")
    aqi = float(latest.get("aqi", 0))
    pollutant = latest.get("dominentpol", "N/A")
    time_str = latest.get("time", "")
    category = categorize_aqi(aqi)

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("City", str(city))
    col_m2.metric("Latest AQI", f"{aqi:.0f}")
    col_m3.metric("Dominant Pollutant", str(pollutant).upper())
    col_m4.metric("Risk Category", category)
    st.caption(f"Last Station Update: {time_str}")

    if aqi > 150:
        st.error(f"Alert: AQI is {aqi:.0f} ({category}). Precautionary action recommended.")
    elif aqi > 100:
        st.warning(f"Advisory: AQI is {aqi:.0f} ({category}).")

    col1, col2 = st.columns(2)
    with col1:
        df_sorted = df.sort_values("timestamp")
        fig_line = px.line(
            df_sorted,
            x="timestamp",
            y="aqi",
            title=f"Historical AQI Trend (Last {len(df_sorted)} Records)",
            markers=True,
        )
        fig_line.update_layout(xaxis_title="Time", yaxis_title="AQI", template="plotly_dark")
        st.plotly_chart(fig_line, use_container_width=True)

    with col2:
        pollutants = latest.get("iaqi")
        if isinstance(pollutants, dict) and pollutants:
            pollutant_data = {
                k: v.get("v", 0) for k, v in pollutants.items() if isinstance(v, dict)
            }
            if pollutant_data:
                poll_df = pd.DataFrame(pollutant_data.items(), columns=["Pollutant", "Value"])
                fig_pie = px.pie(
                    poll_df,
                    values="Value",
                    names="Pollutant",
                    title="Latest Pollutant Composition",
                    color_discrete_sequence=px.colors.sequential.RdBu,
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("No numeric pollutant breakdown available for the latest reading.")
        else:
            st.info("No pollutant breakdown available for the latest reading.")

    st.subheader("AQI Distribution")
    fig_hist = px.histogram(df, x="aqi", nbins=20, title="AQI Value Distribution", template="plotly_dark")
    st.plotly_chart(fig_hist, use_container_width=True)

if auto_refresh:
    time.sleep(refresh_rate)
    st.rerun()
