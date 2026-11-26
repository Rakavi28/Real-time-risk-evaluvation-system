"""Configuration, database connection, and shared AQI helpers."""

import os
from pathlib import Path
from dotenv import load_dotenv
from pymongo import MongoClient

# Load .env from project root if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def get_env_required(key: str) -> str:
    """Return a required environment variable or raise a clear setup error."""
    value = os.getenv(key, "").strip()
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable '{key}'. "
            "Copy .env.example to .env and fill in your credentials."
        )
    return value


def get_mongo_collection(collection_key: str = "MONGO_COLLECTION_RAW", default_name: str = "AirQualityData"):
    """Connect to MongoDB Atlas and return the requested collection."""
    mongo_uri = get_env_required("MONGO_URI")
    db_name = os.getenv("MONGO_DB_NAME", "EnvironmentalRiskDB").strip()
    collection_name = os.getenv(collection_key, default_name).strip()

    client = MongoClient(mongo_uri)
    db = client[db_name]
    return db[collection_name]


def get_waqi_config() -> dict:
    """Return WAQI API configuration loaded from environment variables."""
    return {
        "token": get_env_required("WAQI_API_TOKEN"),
        "city": os.getenv("WAQI_CITY", "chennai").strip(),
        "interval": int(os.getenv("INGEST_INTERVAL_SECONDS", "60")),
    }


def categorize_aqi(aqi: float) -> str:
    """Map numeric AQI value to standard health risk category."""
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Unhealthy for Sensitive"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"
