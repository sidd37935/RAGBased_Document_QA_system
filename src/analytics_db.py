"""
Tiny SQLite layer that logs every Q&A interaction and the user's 👍/👎 feedback.

This is the groundwork for the analytics dashboard (latency trends, unanswered
questions, feedback ratio). SQLite is in the Python standard library, so it is free
and needs no server.
"""

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

_SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT    NOT NULL,
    question    TEXT    NOT NULL,
    answer      TEXT    NOT NULL,
    model       TEXT,
    latency_ms  INTEGER,
    num_sources INTEGER,
    feedback    INTEGER            -- 1 = thumbs up, 0 = thumbs down, NULL = no rating
)
"""


def _db_path(path=None) -> str:
    return path or os.getenv("ANALYTICS_DB", "data/analytics.db")


def _connect(path=None) -> sqlite3.Connection:
    p = _db_path(path)
    folder = os.path.dirname(p)
    if folder:
        os.makedirs(folder, exist_ok=True)
    conn = sqlite3.connect(p)
    conn.execute(_SCHEMA)
    return conn


def log_interaction(question, answer, model, latency_ms, num_sources, path=None) -> int:
    """Store one Q&A turn and return its row id (used to attach feedback later)."""
    with closing(_connect(path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO interactions (ts, question, answer, model, latency_ms, num_sources) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), question, answer, model, latency_ms, num_sources),
        )
        return cur.lastrowid


def set_feedback(interaction_id: int, rating: int, path=None) -> None:
    """rating: 1 = thumbs up, 0 = thumbs down."""
    with closing(_connect(path)) as conn, conn:
        conn.execute("UPDATE interactions SET feedback = ? WHERE id = ?", (int(rating), interaction_id))


def feedback_summary(path=None) -> dict:
    with closing(_connect(path)) as conn:
        total, up, down = conn.execute(
            "SELECT COUNT(*), "
            "COALESCE(SUM(feedback = 1), 0), COALESCE(SUM(feedback = 0), 0) FROM interactions"
        ).fetchone()
    return {"total": total, "up": up, "down": down}