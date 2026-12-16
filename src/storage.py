"""SQLite storage for Stack Overflow Question-Tag SNA."""
import json
import sqlite3
from pathlib import Path


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS questions (
            question_id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            url TEXT NOT NULL,
            body_excerpt TEXT,
            primary_tag TEXT,
            score INTEGER NOT NULL,
            view_count INTEGER NOT NULL,
            answer_count INTEGER NOT NULL DEFAULT 0,
            is_answered INTEGER NOT NULL DEFAULT 0,
            created_at TEXT,
            updated_at TEXT,
            tags_json TEXT NOT NULL,
            tag_count INTEGER NOT NULL,
            search_slice TEXT,
            collected_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS completed_queries (
            query TEXT PRIMARY KEY,
            completed_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn


def set_metadata(conn, key, value):
    conn.execute(
        "INSERT INTO metadata (key,value) VALUES (?,?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, json.dumps(value, ensure_ascii=False)),
    )
    conn.commit()


def get_metadata(conn, key, default=None):
    row = conn.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


def count_questions(conn):
    return conn.execute("SELECT COUNT(*) FROM questions WHERE tag_count>0").fetchone()[0]
