"""Live WAQI air quality ingestion pipeline into MongoDB Atlas."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import get_mongo_collection, get_waqi_config  # noqa: E402


def fetch_waqi_reading(city: str, token: str, timeout: int = 15) -> dict | None:
    """Fetch a single air quality reading from the WAQI API."""
    url = f"https://api.waqi.info/feed/{city}/?token={token}"
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    payload = response.json()

    if payload.get("status") != "ok":
        print(f"Failed to fetch WAQI data for '{city}': {payload}")
        return None

    data = payload["data"]
    return {
        "city": data["city"]["name"],
        "aqi": data["aqi"],
        "dominentpol": data.get("dominentpol"),
        "time": data["time"]["s"],
        "iaqi": data.get("iaqi", {}),
        "timestamp": datetime.now(timezone.utc),
    }


def run_ingestion(once: bool = False, max_records: int | None = None, interval: int | None = None) -> None:
    """Poll the WAQI API and insert readings into MongoDB Atlas."""
    waqi_cfg = get_waqi_config()
    city = waqi_cfg["city"]
    token = waqi_cfg["token"]
    sleep_seconds = interval if interval is not None else waqi_cfg["interval"]

    collection = get_mongo_collection()
    inserted = 0

    print(f"Starting WAQI ingestion for city='{city}' (interval={sleep_seconds}s)...")
    try:
        while True:
            try:
                doc = fetch_waqi_reading(city, token)
                if doc is not None:
                    collection.insert_one(doc)
                    inserted += 1
                    print(
                        f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] "
                        f"Inserted #{inserted}: {doc['city']} | AQI={doc['aqi']}"
                    )
            except requests.RequestException as exc:
                print(f"Network/API error: {exc}")

            if once or (max_records is not None and inserted >= max_records):
                break
            time.sleep(sleep_seconds)
    except KeyboardInterrupt:
        print("\nIngestion stopped by user.")

    print(f"Ingestion finished. Total records inserted: {inserted}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest live WAQI readings into MongoDB Atlas.")
    parser.add_argument("--once", action="store_true", help="Fetch and insert a single reading, then exit.")
    parser.add_argument("--max-records", type=int, default=None, help="Stop after inserting N records.")
    parser.add_argument("--interval", type=int, default=None, help="Polling interval in seconds.")
    args = parser.parse_args()

    run_ingestion(once=args.once, max_records=args.max_records, interval=args.interval)


if __name__ == "__main__":
    main()
