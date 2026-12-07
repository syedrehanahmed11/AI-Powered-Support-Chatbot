"""SQLite persistence: conversation turns and feedback logs."""
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from .config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    user_message TEXT NOT NULL,
    bot_response TEXT NOT NULL,
    intent TEXT,
    confidence REAL,
    fallback INTEGER DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL REFERENCES messages(id),
    helpful INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
"""


@contextmanager
def connect(path: str | None = None):
    conn = sqlite3.connect(path or DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(path: str | None = None) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_message(session_id, user_message, bot_response, intent, confidence, fallback, path=None) -> int:
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO messages (session_id, user_message, bot_response, intent, confidence, fallback, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (session_id, user_message, bot_response, intent, confidence, int(fallback), now()),
        )
        return cur.lastrowid


def recent_turns(session_id, limit=3, path=None):
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT user_message, intent FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


def history(session_id, path=None):
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT id, user_message, bot_response, intent, confidence, created_at"
            " FROM messages WHERE session_id=? ORDER BY id", (session_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def add_feedback(message_id, helpful, path=None) -> None:
    with connect(path) as conn:
        conn.execute("INSERT INTO feedback (message_id, helpful, created_at) VALUES (?,?,?)",
                     (message_id, int(helpful), now()))


def stats(path=None) -> dict:
    with connect(path) as conn:
        total = conn.execute("SELECT COUNT(*) c FROM messages").fetchone()["c"]
        fb = conn.execute("SELECT COUNT(*) c FROM messages WHERE fallback=1").fetchone()["c"]
        top = conn.execute(
            "SELECT intent, COUNT(*) c FROM messages WHERE intent IS NOT NULL"
            " GROUP BY intent ORDER BY c DESC LIMIT 5").fetchall()
        helpful = conn.execute("SELECT AVG(helpful) a FROM feedback").fetchone()["a"]
    return {"total_messages": total, "fallbacks": fb,
            "top_intents": [dict(r) for r in top], "helpful_rate": helpful}
