"""Drone intrusion alert logging to SQLite and CSV."""

import csv
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any, Dict, List

import pandas as pd

from src.config import REPORTS_DIR

DEFAULT_DB_PATH = REPORTS_DIR / "intrusion_alerts.db"
DEFAULT_CSV_PATH = REPORTS_DIR / "intrusion_alerts.csv"


def _init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS intrusion_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp_utc TEXT NOT NULL,
                source_name TEXT NOT NULL,
                model_used TEXT NOT NULL,
                confidence REAL NOT NULL,
                drone_count INTEGER NOT NULL,
                notes TEXT
            )
            """
        )
        conn.commit()


def log_intrusion_alert(
    source_name: str,
    model_used: str,
    confidence: float,
    drone_count: int = 1,
    notes: str = "",
    db_path: Path = DEFAULT_DB_PATH,
    csv_path: Path = DEFAULT_CSV_PATH,
) -> Dict[str, Any]:
    """Record a drone intrusion alert in both SQLite and CSV."""
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    _init_db(db_path)

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO intrusion_alerts (timestamp_utc, source_name, model_used, confidence, drone_count, notes)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (timestamp_utc, source_name, model_used, round(float(confidence), 4), int(drone_count), notes),
        )
        conn.commit()

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp_utc", "source_name", "model_used", "confidence", "drone_count", "notes"])
        writer.writerow([timestamp_utc, source_name, model_used, round(float(confidence), 4), int(drone_count), notes])

    return {
        "timestamp_utc": timestamp_utc,
        "source_name": source_name,
        "model_used": model_used,
        "confidence": round(float(confidence), 4),
        "drone_count": int(drone_count),
        "notes": notes,
    }


def load_alert_history(db_path: Path = DEFAULT_DB_PATH, limit: int = 100) -> pd.DataFrame:
    """Load recent drone intrusion alerts as a DataFrame."""
    if not Path(db_path).exists():
        return pd.DataFrame(columns=["id", "timestamp_utc", "source_name", "model_used", "confidence", "drone_count", "notes"])
    _init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            f"SELECT * FROM intrusion_alerts ORDER BY id DESC LIMIT {int(limit)}",
            conn,
        )
    return df


def clear_alert_history(db_path: Path = DEFAULT_DB_PATH, csv_path: Path = DEFAULT_CSV_PATH) -> None:
    """Clear stored intrusion alerts from SQLite and CSV."""
    if Path(db_path).exists():
        with sqlite3.connect(db_path) as conn:
            conn.execute("DELETE FROM intrusion_alerts")
            conn.commit()
    if Path(csv_path).exists():
        Path(csv_path).unlink()
