"""
attendance.py
-------------
Attendance persistence with two synchronised stores:

1. CSV  — one file per day: attendance/attendance_YYYY-MM-DD.csv
          Columns: Name, Date, Time, Status
2. SQLite — attendance/attendance.db with a UNIQUE(name, date) constraint,
          which is what actually enforces "mark only once per day".

Public API:
    am = AttendanceManager()
    newly_marked = am.mark("Alice Smith")   # True only the first time today
    am.present_today()                       # -> set of names
    am.records(date=None)                    # -> list of row dicts
"""

from __future__ import annotations

import csv
import os
import sqlite3
from datetime import datetime

from utils import ATTENDANCE_DIR, DB_PATH, ensure_dirs, get_logger

log = get_logger("attendance")


class AttendanceManager:
    """Marks attendance once per student per day; writes CSV + SQLite."""

    def __init__(self):
        ensure_dirs()
        self._conn = sqlite3.connect(DB_PATH, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attendance (
                id     INTEGER PRIMARY KEY AUTOINCREMENT,
                name   TEXT NOT NULL,
                date   TEXT NOT NULL,     -- YYYY-MM-DD
                time   TEXT NOT NULL,     -- HH:MM:SS
                status TEXT NOT NULL DEFAULT 'Present',
                UNIQUE (name, date)
            )
            """
        )
        self._conn.commit()
        # In-memory cache of today's names → avoids a DB hit per frame.
        self._today = datetime.now().strftime("%Y-%m-%d")
        self._present_cache = self._load_today()
        log.info("AttendanceManager ready — %d already present today.",
                 len(self._present_cache))

    # ------------------------------------------------------------------ #

    def _load_today(self) -> set[str]:
        rows = self._conn.execute(
            "SELECT name FROM attendance WHERE date = ?", (self._today,)
        ).fetchall()
        return {r[0] for r in rows}

    def _csv_path(self, date: str) -> str:
        return os.path.join(ATTENDANCE_DIR, f"attendance_{date}.csv")

    def _rollover_if_new_day(self) -> None:
        """Handle the app running past midnight."""
        today = datetime.now().strftime("%Y-%m-%d")
        if today != self._today:
            self._today = today
            self._present_cache = self._load_today()
            log.info("Date rolled over to %s — attendance reset.", today)

    # ------------------------------------------------------------------ #

    def mark(self, name: str, status: str = "Present") -> bool:
        """
        Mark `name` present. Returns True if this is the FIRST mark today,
        False if the student was already marked (no duplicate is written).
        """
        if not name or name == "Unknown":
            return False

        self._rollover_if_new_day()
        if name in self._present_cache:
            return False

        now = datetime.now()
        date, time_ = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")

        try:
            self._conn.execute(
                "INSERT INTO attendance (name, date, time, status) "
                "VALUES (?, ?, ?, ?)",
                (name, date, time_, status),
            )
            self._conn.commit()
        except sqlite3.IntegrityError:
            # Another process marked the same student — treat as duplicate.
            self._present_cache.add(name)
            return False

        # Append to the daily CSV (create with header if missing).
        path = self._csv_path(date)
        new_file = not os.path.exists(path)
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new_file:
                writer.writerow(["Name", "Date", "Time", "Status"])
            writer.writerow([name, date, time_, status])

        self._present_cache.add(name)
        log.info("ATTENDANCE MARKED: %s at %s (%s)", name, time_, status)
        return True

    # ------------------------------------------------------------------ #
    # Queries (used by the app HUD and the Flask dashboard)
    # ------------------------------------------------------------------ #

    def present_today(self) -> set[str]:
        self._rollover_if_new_day()
        return set(self._present_cache)

    def records(self, date: str | None = None) -> list[dict]:
        """All records, newest first; optionally filtered by date."""
        if date:
            rows = self._conn.execute(
                "SELECT name, date, time, status FROM attendance "
                "WHERE date = ? ORDER BY time", (date,)
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT name, date, time, status FROM attendance "
                "ORDER BY date DESC, time DESC"
            ).fetchall()
        return [
            {"name": n, "date": d, "time": t, "status": s}
            for (n, d, t, s) in rows
        ]

    def daily_counts(self, limit_days: int = 30) -> list[tuple[str, int]]:
        """(date, present_count) pairs for charts, oldest → newest."""
        rows = self._conn.execute(
            "SELECT date, COUNT(*) FROM attendance "
            "GROUP BY date ORDER BY date DESC LIMIT ?", (limit_days,)
        ).fetchall()
        return list(reversed(rows))

    def close(self) -> None:
        self._conn.close()
