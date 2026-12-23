"""Read-only MySQL exporter for soil_humidity_api tables.

Exports `device`, `preset`, `record`, `watering_event`, and `weather` to local
CSV (and optionally Parquet) files so the ML workflow never mutates production data.

Usage:
    python ml/scripts/export_data.py --host localhost --port 3306 --database soil_humidity --user root

Credentials can also be supplied via environment variables (or a local `.env` file):
    DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL

# Ensure `ml/` is importable when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml.config import RAW_DATA_DIR

TABLE_QUERIES: dict[str, str] = {
    "device": """
        SELECT id, location_id, last_seen
        FROM device
        ORDER BY id
    """,
    "preset": """
        SELECT id, watering_time, pattern, steps, delay
        FROM preset
        ORDER BY id
    """,
    "record": """
        SELECT device_id, humidity, temperature, light_level, timestamp
        FROM record
        ORDER BY device_id, timestamp
    """,
    "watering_event": """
        SELECT device_id, preset_id, trigger_type, timestamp
        FROM watering_event
        ORDER BY device_id, timestamp
    """,
    "weather": """
        SELECT location_id, temperature, cloud_cover, relative_humidity, wind_speed, timestamp
        FROM weather
        ORDER BY location_id, timestamp
    """,
}


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Export soil_humidity_api MySQL tables to CSV/Parquet.")
    parser.add_argument("--host", default=os.getenv("DB_HOST", "localhost"))
    parser.add_argument("--port", type=int, default=int(os.getenv("DB_PORT", "3306")))
    parser.add_argument("--database", default=os.getenv("DB_NAME", "soil_humidity"))
    parser.add_argument("--user", default=os.getenv("DB_USER", "root"))
    parser.add_argument("--password", default=os.getenv("DB_PASSWORD"))
    parser.add_argument("--out-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument(
        "--format",
        choices=("csv", "parquet", "both"),
        default="csv",
        help="Output file format (default: csv).",
    )
    return parser.parse_args()


def export_tables(args: argparse.Namespace) -> None:
    password = args.password
    if password is None:
        password = getpass.getpass(f"MySQL password for {args.user}@{args.host}:{args.port}/{args.database}: ")

    url = URL.create(
        drivername="mysql+pymysql",
        username=args.user,
        password=password,
        host=args.host,
        port=args.port,
        database=args.database,
    )
    engine = create_engine(url, pool_pre_ping=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with engine.connect() as conn:
        for table_name, query in TABLE_QUERIES.items():
            df = pd.read_sql(text(query), conn)
            if args.format in ("csv", "both"):
                csv_path = args.out_dir / f"{table_name}.csv"
                df.to_csv(csv_path, index=False)
            if args.format in ("parquet", "both"):
                pq_path = args.out_dir / f"{table_name}.parquet"
                df.to_parquet(pq_path, index=False)
            print(f"[OK] {table_name:<15} -> {len(df):>7,} rows saved to {args.out_dir}")


if __name__ == "__main__":
    export_tables(parse_args())
