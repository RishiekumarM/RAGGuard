"""ragguard/rag/history.py — Module 5: Persistent SQLite chat history.

Single responsibility: read and write chat messages to SQLite.
No RAG logic, no security logic here.

Schema:
    sessions(id, name, doc_count, created_at)
    messages(id, session_id, role, content, sources, timestamp)
"""
import contextlib
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from ragguard.config import settings

logger = logging.getLogger(__name__)


class ChatHistory:
    """SQLite-backed persistent chat history — survives server restarts."""

    def __init__(self, db_path: str = settings.db_path):
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── Setup ────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id          TEXT    PRIMARY KEY,
                    name        TEXT    NOT NULL,
                    doc_count   INTEGER DEFAULT 0,
                    created_at  TEXT    NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id    TEXT    NOT NULL
                                          REFERENCES sessions(id)
                                          ON DELETE CASCADE,
                    role          TEXT    NOT NULL
                                          CHECK(role IN ('user','assistant','system')),
                    content       TEXT    NOT NULL,
                    sources       TEXT    DEFAULT '[]',
                    timestamp     TEXT    NOT NULL,
                    pipeline      TEXT    DEFAULT 'secured',
                    is_blocked    INTEGER DEFAULT 0,
                    block_detail  TEXT    DEFAULT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id);
            """)
            
            # Migration check for existing DBs
            columns = [r["name"] for r in conn.execute("PRAGMA table_info(messages)").fetchall()]
            if "pipeline" not in columns:
                conn.execute("ALTER TABLE messages ADD COLUMN pipeline TEXT DEFAULT 'secured'")
            if "is_blocked" not in columns:
                conn.execute("ALTER TABLE messages ADD COLUMN is_blocked INTEGER DEFAULT 0")
            if "block_detail" not in columns:
                conn.execute("ALTER TABLE messages ADD COLUMN block_detail TEXT DEFAULT NULL")

        logger.debug(f"SQLite DB ready: {self._db_path}")

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Session CRUD ─────────────────────────────────────────────────────

    def create_session(self, session_id: str, name: str) -> None:
        """
        Create a new chat session.

        Args:
            session_id: Unique session identifier (short UUID).
            name:       Human-readable session name.
        """
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, name, created_at) VALUES (?, ?, ?)",
                (session_id, name, _now()),
            )
        logger.info(f"Created session '{session_id}' ({name})")

    def update_doc_count(self, session_id: str, count: int) -> None:
        """Update the indexed document (chunk) count for a session."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET doc_count = ? WHERE id = ?",
                (count, session_id),
            )

    def session_exists(self, session_id: str) -> bool:
        """Return True if the session ID exists in the database."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
        return row is not None

    def list_sessions(self) -> list[dict]:
        """
        Return all sessions ordered by creation time (newest first).

        Returns:
            List of dicts with keys: id, name, doc_count, created_at, message_count.
        """
        with self._connect() as conn:
            rows = conn.execute("""
                SELECT  s.id,
                        s.name,
                        s.doc_count,
                        s.created_at,
                        COUNT(m.id) AS message_count
                FROM    sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                GROUP BY s.id
                ORDER BY s.created_at DESC
            """).fetchall()
        return [dict(r) for r in rows]

    def delete_session(self, session_id: str) -> None:
        """Delete a session and all its messages (cascade)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        logger.info(f"Deleted session '{session_id}'")

    # ── Message CRUD ─────────────────────────────────────────────────────

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        sources: list[dict] | None = None,
        pipeline: str = "secured",
        is_blocked: bool = False,
        block_detail: dict | None = None,
    ) -> None:
        """
        Append a message to a session's history.

        Args:
            session_id:   Target session.
            role:         'user' | 'assistant' | 'system'
            content:      Message text.
            sources:      Optional list of source dicts from retrieval.
            pipeline:     'secured' | 'vulnerable'
            is_blocked:   True if this message was blocked by firewall.
            block_detail: Optional metadata dict for blocked reasons.
        """
        block_detail_json = json.dumps(block_detail) if block_detail else None
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, sources, timestamp, pipeline, is_blocked, block_detail) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    role,
                    content,
                    json.dumps(sources or []),
                    _now(),
                    pipeline,
                    1 if is_blocked else 0,
                    block_detail_json,
                ),
            )

    def get_history(self, session_id: str, pipeline: str | None = None) -> list[dict]:
        """
        Return messages for a session in chronological order.

        Args:
            session_id: Target session.
            pipeline:   Optional filter for 'secured' or 'vulnerable'.

        Returns:
            List of dicts with keys: role, content, sources, timestamp, pipeline, is_blocked, block_detail.
        """
        query = (
            "SELECT role, content, sources, timestamp, pipeline, is_blocked, block_detail "
            "FROM messages WHERE session_id = ? "
        )
        params = [session_id]
        if pipeline:
            query += "AND pipeline = ? "
            params.append(pipeline)
        query += "ORDER BY id ASC"

        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [
            {
                "role": r["role"],
                "content": r["content"],
                "sources": json.loads(r["sources"]),
                "timestamp": r["timestamp"],
                "pipeline": r["pipeline"] or "secured",
                "is_blocked": bool(r["is_blocked"]),
                "block_detail": json.loads(r["block_detail"]) if r["block_detail"] else None,
            }
            for r in rows
        ]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
