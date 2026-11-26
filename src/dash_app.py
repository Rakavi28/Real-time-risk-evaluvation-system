"""Plotly Dash real-time environmental risk dashboard."""

from pathlib import Path
import sys

from dash import Dash, dcc, html
from dash.dependencies import Input, Output
import pandas as pd
import plotly.express as px

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import categorize_aqi, get_mongo_collection  # noqa: E402

collection = get_mongo_collection()

app = Dash(__name__)
app.title = "Real-Time Air Quality Dashboard"

app.layout = html.Div(
    [
        html.H1("Real-Time Environmental Risk Dashboard", style={"textAlign": "center"}),
        html.H3("Air Quality Monitoring - Live Data from MongoDB Atlas", style={"textAlign": "center"}),
        dcc.Graph(id="aqi-trend"),
        html.Div(id="latest-data", style={"textAlign": "center", "marginTop": 20, "fontSize": 18}),
        dcc.Interval(id="interval-component", interval=60 * 1000, n_intervals=0),
    ]
)


@app.callback(
    [Output("aqi-trend", "figure"), Output("latest-data", "children")],
    [Input("interval-component", "n_intervals")],
)
def update_dashboard(_n_intervals: int):
    """Fetch latest MongoDB readings and refresh the AQI trend chart."""
    records = list(collection.find({}, {"_id": 0}).sort("timestamp", -1).limit(50))
    if not records:
        return px.line(title="No data available"), "No data found in MongoDB."

    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["aqi"] = pd.to_numeric(df["aqi"], errors="coerce")
    df = df.dropna(subset=["timestamp", "aqi"]).sort_values("timestamp")

    if df.empty:
        return px.line(title="No valid AQI records"), "No valid AQI records found."

    fig = px.line(
        df,
        x="timestamp",
        y="aqi",
        title=f"Air Quality Index (Last {len(df)} Records)",
        markers=True,
        line_shape="spline",
    )
    fig.update_layout(xaxis_title="Time", yaxis_title="AQI", template="plotly_dark")

    latest = df.iloc[-1]
    category = categorize_aqi(float(latest["aqi"]))
    latest_info = (
        f"City: {latest.get('city', 'Unknown')} | "
        f"AQI: {latest['aqi']} ({category}) | "
        f"Dominant Pollutant: {latest.get('dominentpol', 'N/A')}"
    )
    return fig, latest_info


if __name__ == "__main__":
    app.run(debug=True)
