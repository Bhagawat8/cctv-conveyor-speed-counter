"""SQLite telemetry persistence, shift alerts, and CSV export for Guardex Conveyor Monitor."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import io
from pathlib import Path
import sqlite3
import threading
import time

from .tracker import TrackedObject


@dataclass
class AlertRecord:
    """Operational alert generated on conveyor anomalies."""

    timestamp_iso: str
    event_type: str
    severity: str
    message: str


class TelemetryStore:
    """Thread-safe SQLite logger for passed items, alerts, and shift metrics."""

    def __init__(self, db_path: str | Path, line_name: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.line_name = line_name
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

        self._belt_was_stopped = True
        self._stop_started_ts: float | None = None
        self._stop_alert_sent = False
        self._session_base_ts = time.time()
        self.recent_alerts: list[AlertRecord] = []

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS passed_objects (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    line_name TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    speed_cm_s REAL NOT NULL,
                    belt_speed_cm_s REAL NOT NULL,
                    area_cm2 REAL NOT NULL,
                    class_name TEXT NOT NULL,
                    dwell_s REAL NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    line_name TEXT NOT NULL,
                    timestamp_iso TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def _now_iso(self, ts: float | None = None) -> str:
        if ts is None:
            epoch = time.time()
        elif ts < 1_000_000_000.0:
            epoch = self._session_base_ts + float(ts)
        else:
            epoch = float(ts)
        dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
        return dt.isoformat(timespec="seconds")

    def log_passed_object(self, trk: TrackedObject, belt_speed_cm_s: float, ts: float | None = None) -> None:
        iso = self._now_iso(ts)
        dwell = max(0.0, (trk.counted_ts or time.time()) - trk.created_ts)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO passed_objects (
                    line_name, track_id, timestamp_iso, speed_cm_s,
                    belt_speed_cm_s, area_cm2, class_name, dwell_s
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.line_name,
                    int(trk.track_id),
                    iso,
                    round(float(trk.speed_cm_s), 2),
                    round(float(belt_speed_cm_s), 2),
                    round(float(trk.area_cm2), 2),
                    str(trk.class_name),
                    round(float(dwell), 2),
                ),
            )
            self._conn.commit()

    def record_alert(self, event_type: str, severity: str, message: str, ts: float | None = None) -> AlertRecord:
        iso = self._now_iso(ts)
        rec = AlertRecord(timestamp_iso=iso, event_type=event_type, severity=severity, message=message)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO alerts (line_name, timestamp_iso, event_type, severity, message)
                VALUES (?, ?, ?, ?, ?)
                """,
                (self.line_name, iso, event_type, severity, message),
            )
            self._conn.commit()
            self.recent_alerts.insert(0, rec)
            if len(self.recent_alerts) > 40:
                self.recent_alerts.pop()
        return rec

    def update_belt_state(self, is_stopped: bool, has_active_items: bool, ts: float) -> None:
        if is_stopped:
            if self._stop_started_ts is None:
                self._stop_started_ts = ts
            if not self._stop_alert_sent and (ts - self._stop_started_ts) >= 1.2 and has_active_items:
                self._stop_alert_sent = True
                self._belt_was_stopped = True
                self.record_alert(
                    "BELT_STOPPED",
                    "warning",
                    f"{self.line_name}: Conveyor belt stopped with {int(has_active_items)} active area",
                    ts,
                )
        else:
            if self._stop_alert_sent and self._belt_was_stopped:
                self.record_alert(
                    "BELT_RESUMED",
                    "info",
                    f"{self.line_name}: Conveyor belt movement resumed",
                    ts,
                )
            self._stop_started_ts = None
            self._stop_alert_sent = False
            self._belt_was_stopped = False

    def get_recent_objects(self, limit: int = 50) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM passed_objects ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_recent_alerts(self, limit: int = 25) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM alerts ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def export_objects_csv(self) -> str:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, line_name, track_id, timestamp_iso, speed_cm_s, belt_speed_cm_s, area_cm2, class_name, dwell_s "
                "FROM passed_objects ORDER BY id DESC"
            ).fetchall()
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(
            ["id", "line_name", "track_id", "timestamp_iso", "speed_cm_s", "belt_speed_cm_s", "area_cm2", "class_name", "dwell_s"]
        )
        for row in rows:
            writer.writerow(list(row))
        return buf.getvalue()

    def clear_session(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM passed_objects")
            self._conn.execute("DELETE FROM alerts")
            self._conn.commit()
            self.recent_alerts.clear()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
