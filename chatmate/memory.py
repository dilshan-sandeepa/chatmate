"""Persistent conversation memory backed by SQLite (standard library only).

Three kinds of memory:
  * messages  - the full transcript of every session
  * summaries - a rolling summary of old messages (keeps LLM prompts short)
  * facts     - long-term facts about the user ("name", "location", ...) shared across sessions
"""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    summarized_upto INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS facts (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated REAL NOT NULL
);
"""


@dataclass
class Message:
    id: int
    session_id: int
    role: str
    content: str
    source: str
    created: float


@dataclass
class Session:
    id: int
    title: str
    created: float
    summary: str
    summarized_upto: int
    message_count: int = 0


class Memory:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).expanduser().parent.mkdir(parents=True, exist_ok=True)
            path = Path(path).expanduser()
        self._lock = threading.RLock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _run(self, sql: str, params: tuple = ()):
        with self._lock:
            cur = self._db.execute(sql, params)
            self._db.commit()
            return cur

    # --- sessions ----------------------------------------------------------
    def new_session(self, title: str = "") -> int:
        return self._run("INSERT INTO sessions(title, created) VALUES (?, ?)", (title, time.time())).lastrowid

    def get_session(self, session_id: int) -> Session | None:
        with self._lock:
            row = self._db.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS n "
                "FROM sessions s WHERE s.id = ?", (session_id,)).fetchone()
        return self._session(row) if row else None

    def list_sessions(self) -> list[Session]:
        with self._lock:
            rows = self._db.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS n "
                "FROM sessions s ORDER BY s.id DESC").fetchall()
        return [self._session(r) for r in rows]

    def latest_session_id(self) -> int | None:
        with self._lock:
            row = self._db.execute("SELECT MAX(id) AS i FROM sessions").fetchone()
        return row["i"]

    def delete_session(self, session_id: int) -> bool:
        return self._run("DELETE FROM sessions WHERE id = ?", (session_id,)).rowcount > 0

    def set_summary(self, session_id: int, summary: str, upto_message_id: int) -> None:
        self._run("UPDATE sessions SET summary = ?, summarized_upto = ? WHERE id = ?",
                  (summary, upto_message_id, session_id))

    @staticmethod
    def _session(r) -> Session:
        return Session(r["id"], r["title"], r["created"], r["summary"], r["summarized_upto"], r["n"])

    # --- messages ----------------------------------------------------------
    def add_message(self, session_id: int, role: str, content: str, source: str = "") -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO messages(session_id, role, content, source, created) VALUES (?,?,?,?,?)",
                (session_id, role, content, source, time.time()))
            if role == "user":  # first user message becomes the session title
                self._db.execute("UPDATE sessions SET title = ? WHERE id = ? AND title = ''",
                                 (" ".join(content.split())[:48], session_id))
            self._db.commit()
            return cur.lastrowid

    def messages(self, session_id: int, after_id: int = 0, limit: int | None = None) -> list[Message]:
        sql = "SELECT * FROM messages WHERE session_id = ? AND id > ? ORDER BY id"
        params: tuple = (session_id, after_id)
        if limit is not None:
            sql = ("SELECT * FROM (SELECT * FROM messages WHERE session_id = ? AND id > ? "
                   "ORDER BY id DESC LIMIT ?) ORDER BY id")
            params = (session_id, after_id, limit)
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [Message(r["id"], r["session_id"], r["role"], r["content"], r["source"], r["created"])
                for r in rows]

    def search(self, query: str, limit: int = 20) -> list[Message]:
        like = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM messages WHERE content LIKE ? ESCAPE '\\' ORDER BY id DESC LIMIT ?",
                (like, limit)).fetchall()
        return [Message(r["id"], r["session_id"], r["role"], r["content"], r["source"], r["created"])
                for r in rows]

    def export_markdown(self, session_id: int) -> str:
        sess = self.get_session(session_id)
        if sess is None:
            raise KeyError(session_id)
        lines = [f"# {sess.title or 'Conversation'} (session {sess.id})", ""]
        for m in self.messages(session_id):
            who = "You" if m.role == "user" else "ChatMate"
            lines.append(f"**{who}:** {m.content}\n")
        return "\n".join(lines)

    # --- long-term facts ---------------------------------------------------
    def set_fact(self, key: str, value: str) -> None:
        self._run("INSERT INTO facts(key, value, updated) VALUES (?,?,?) "
                  "ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated = excluded.updated",
                  (key, value, time.time()))

    def get_fact(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM facts WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def facts(self) -> dict[str, str]:
        with self._lock:
            rows = self._db.execute("SELECT key, value FROM facts ORDER BY key").fetchall()
        return {r["key"]: r["value"] for r in rows}

    def forget_fact(self, key: str) -> bool:
        return self._run("DELETE FROM facts WHERE key = ?", (key,)).rowcount > 0

    def forget_all_facts(self) -> int:
        return self._run("DELETE FROM facts").rowcount
