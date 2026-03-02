"""
storage.py — SQLite chat-history manager
─────────────────────────────────────────
PURPOSE:
  Persist every conversation (sessions + messages) to a local SQLite file so
  the user can reload old chats across page refreshes and server restarts.

SCHEMA:
  ┌──────────────────────────────────────────────────────┐
  │ sessions                                             │
  │   id        TEXT  PRIMARY KEY  (UUID)                │
  │   title     TEXT               (first user message)  │
  │   created_at TEXT             (ISO-8601 timestamp)   │
  └──────────────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────────────┐
  │ messages                                             │
  │   id         TEXT  PRIMARY KEY  (UUID)               │
  │   session_id TEXT  FK → sessions.id                  │
  │   role       TEXT  ('user' | 'assistant')            │
  │   content    TEXT                                    │
  │   created_at TEXT                                    │
  └──────────────────────────────────────────────────────┘

CONNECTIONS:
  • Imports:  src/config.py  (SQLITE_DB_PATH)
  • Used by:  src/agent.py  (save messages after each turn)
             backend/main.py  (GET /sessions, GET /sessions/{id}/messages, DELETE)
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import uuid
import json
import aiosqlite                          # async SQLite driver — keeps FastAPI event loop free
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .config import settings


# ── Helpers ────────────────────────────────────────────────────────────────────

def _db_path() -> str:
    """Return the absolute path to the SQLite file, creating parent dirs if needed."""
    db_path = Path(settings.BASE_DIR) / settings.SQLITE_DB_PATH
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return str(db_path)

# ── Database initialisation ────────────────────────────────────────────────────

async def init_db() -> None:
    """
    Create tables if they don't exist yet.
    Called once at FastAPI startup (lifespan event in main.py).

    Steps:
      1. Open an aiosqlite connection to _db_path().
      2. Execute CREATE TABLE IF NOT EXISTS for `sessions`.
      3. Execute CREATE TABLE IF NOT EXISTS for `messages`.
      4. Create an index on messages(session_id) for fast lookups.
      5. Commit and close.
    """
    # TODO: implement using:
    #   async with aiosqlite.connect(_db_path()) as db:
    async with aiosqlite.connect(_db_path()) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT,
                created_at TEXT
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                role TEXT,
                content TEXT,
                created_at TEXT,
                is_research INTEGER DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            )
        """)
        # Migration: add is_research to existing messages tables that don't have it
        try:
            await db.execute("ALTER TABLE messages ADD COLUMN is_research INTEGER DEFAULT 0")
        except Exception:
            pass  # column already exists
        await db.execute("""
            CREATE TABLE IF NOT EXISTS research_reports (
                id          TEXT PRIMARY KEY,
                session_id  TEXT,
                message_id  TEXT,
                queries_used TEXT,
                sources      TEXT,
                rounds       INTEGER,
                duration_s   REAL,
                created_at   TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE
            )
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id)
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_research_message_id ON research_reports(message_id)
        """)
        # Rolling context summaries — one row per session, upserted as history grows
        await db.execute("""
            CREATE TABLE IF NOT EXISTS context_summaries (
                session_id TEXT PRIMARY KEY,
                summary    TEXT,
                updated_at TEXT
            )
        """)
        # Agent observability — one row per chat_stream() invocation
        await db.execute("""
            CREATE TABLE IF NOT EXISTS agent_traces (
                id         TEXT PRIMARY KEY,
                session_id TEXT,
                user_query TEXT,
                model      TEXT,
                steps      TEXT,
                total_ms   INTEGER,
                ttft_ms    INTEGER,
                created_at TEXT
            )
        """)
        # Migration: add ttft_ms to existing agent_traces tables
        try:
            await db.execute("ALTER TABLE agent_traces ADD COLUMN ttft_ms INTEGER DEFAULT 0")
        except Exception:
            pass  # column already exists
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_traces_session ON agent_traces(session_id)
        """)
        await db.commit()


# ── Session CRUD ───────────────────────────────────────────────────────────────

async def create_session(title: str) -> dict:
    """
    Insert a new row into `sessions`.

    Args:
      title: The first user message (truncated to 60 chars) — shown in the sidebar.

    Returns:
      dict with keys: id, title, created_at
    """
    # TODO:
    session_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(_db_path()) as db:
        await db.execute(
            "INSERT INTO sessions(id, title, created_at) VALUES (?, ?, ?)",
            (session_id, title[:60], created_at)
        )
        await db.commit()
    return {"id": session_id, "title": title[:60], "created_at": created_at}


async def list_sessions() -> list[dict]:
    """
    Return all sessions ordered by created_at DESC (newest first).
    The sidebar calls GET /sessions → main.py → this function.

    Returns:
      List of dicts: [{id, title, created_at}, ...]
    """
    async with aiosqlite.connect(_db_path()) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT id, title, created_at FROM sessions ORDER BY created_at DESC"
        )
        rows = await cursor.fetchall()
    return [dict(row) for row in rows]


async def delete_session(session_id: str) -> bool:
    """
    Delete a session and all its messages (CASCADE via application logic).

    Returns:
      True if a row was deleted, False if session_id was not found.
    """
    async with aiosqlite.connect(_db_path()) as db:
        await db.execute(
            "DELETE FROM messages WHERE session_id = ?",
            (session_id,)
        )
        cursor = await db.execute(
            "DELETE FROM sessions WHERE id = ?",
            (session_id,)
        )
        await db.commit()
        return cursor.rowcount > 0


async def rename_session(session_id: str, title: str) -> bool:
    """Update the title of an existing session. Returns True if the session was found."""
    async with aiosqlite.connect(_db_path()) as db:
        cursor = await db.execute(
            "UPDATE sessions SET title = ? WHERE id = ?",
            (title, session_id)
        )
        await db.commit()
        return cursor.rowcount > 0


# ── Message CRUD ───────────────────────────────────────────────────────────────

async def save_message(
    session_id: str,
    role: str,
    content: str,
    is_research: bool = False,
) -> dict:
    """
    Append a single message to a session.
    Called by agent.py and research.py after every turn.

    Args:
      session_id:  UUID string linking to sessions.id
      role:        "user" | "assistant"
      content:     The raw text
      is_research: True when the message is a Deep Research report

    Returns:
      dict with keys: id, session_id, role, content, created_at, is_research
    """
    msg_id     = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    is_res_int = 1 if is_research else 0
    async with aiosqlite.connect(_db_path()) as db:
        await db.execute(
            "INSERT INTO messages(id, session_id, role, content, created_at, is_research) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (msg_id, session_id, role, content, created_at, is_res_int)
        )
        await db.commit()
    return {
        "id": msg_id, "session_id": session_id, "role": role,
        "content": content, "created_at": created_at, "is_research": is_research,
    }


async def get_messages(session_id: str) -> list[dict]:
    """
    Retrieve all messages for a session in chronological order.
    For research messages, also includes research_sources from research_reports.

    Returns:
      List of dicts: [{id, session_id, role, content, created_at, is_research,
                       research_sources (list|None)}, ...]
    """
    async with aiosqlite.connect(_db_path()) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            """
            SELECT m.id, m.session_id, m.role, m.content, m.created_at,
                   m.is_research, rr.sources AS research_sources_json
            FROM messages m
            LEFT JOIN research_reports rr ON m.id = rr.message_id
            WHERE m.session_id = ?
            ORDER BY m.created_at ASC
            """,
            (session_id,)
        )
        rows = await cursor.fetchall()
    result = []
    for row in rows:
        d = dict(row)
        raw = d.pop("research_sources_json", None)
        d["research_sources"] = json.loads(raw) if raw else None
        d["is_research"]      = bool(d.get("is_research", 0))
        result.append(d)
    return result


async def save_research_report(
    session_id:   str,
    message_id:   str,
    queries_used: list[str],
    sources:      list[dict],
    rounds:       int,
    duration_s:   float,
) -> dict:
    """Save research metadata linked to its assistant message."""
    report_id  = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(_db_path()) as db:
        await db.execute(
            "INSERT INTO research_reports "
            "(id, session_id, message_id, queries_used, sources, rounds, duration_s, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                report_id, session_id, message_id,
                json.dumps(queries_used), json.dumps(sources),
                rounds, duration_s, created_at,
            )
        )
        await db.commit()
    return {"id": report_id, "session_id": session_id, "message_id": message_id}


# ── Context compression helpers ───────────────────────────────────────────────

async def get_context_summary(session_id: str) -> str | None:
    """
    Return the stored rolling summary for this session, or None if not yet created.
    Called by agent.py before building the LLM message list.
    """
    async with aiosqlite.connect(_db_path()) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT summary FROM context_summaries WHERE session_id = ?",
            (session_id,)
        )
        row = await cursor.fetchone()
    return row["summary"] if row else None


async def save_context_summary(session_id: str, summary: str) -> None:
    """
    Upsert the rolling summary for this session.
    Called by agent.py after a compression pass.
    """
    updated_at = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(_db_path()) as db:
        await db.execute(
            """
            INSERT INTO context_summaries(session_id, summary, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET summary=excluded.summary, updated_at=excluded.updated_at
            """,
            (session_id, summary, updated_at)
        )
        await db.commit()


# ── Agent trace helpers ───────────────────────────────────────────────────────

async def save_trace(
    trace_id:  str,
    session_id: str,
    user_query: str,
    model:      str,
    steps:      list[dict],
    total_ms:   int,
    ttft_ms:    int = 0,
) -> None:
    """Persist one ReAct trace (all steps + timing) for the observability dashboard."""
    created_at = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(_db_path()) as db:
        await db.execute(
            "INSERT INTO agent_traces(id, session_id, user_query, model, steps, total_ms, ttft_ms, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (trace_id, session_id, user_query, model, json.dumps(steps), total_ms, ttft_ms, created_at),
        )
        await db.commit()


async def list_traces(limit: int = 50) -> list[dict]:
    """Return the most recent traces, newest first. Steps are parsed from JSON."""
    async with aiosqlite.connect(_db_path()) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT id, session_id, user_query, model, steps, total_ms, ttft_ms, created_at "
            "FROM agent_traces ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
    result = []
    for row in rows:
        d = dict(row)
        d["steps"] = json.loads(d["steps"] or "[]")
        result.append(d)
    return result


async def get_trace(trace_id: str) -> dict | None:
    """Return a single trace by ID, or None if not found."""
    async with aiosqlite.connect(_db_path()) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM agent_traces WHERE id = ?",
            (trace_id,),
        )
        row = await cursor.fetchone()
    if not row:
        return None
    d = dict(row)
    d["steps"] = json.loads(d["steps"] or "[]")
    return d


async def get_research_report(message_id: str) -> dict | None:
    """Fetch research metadata for a specific message_id."""
    async with aiosqlite.connect(_db_path()) as db:
        db.row_factory = aiosqlite.Row
        cursor = await db.execute(
            "SELECT * FROM research_reports WHERE message_id = ?",
            (message_id,)
        )
        row = await cursor.fetchone()
    if not row:
        return None
    d = dict(row)
    d["queries_used"] = json.loads(d.get("queries_used") or "[]")
    d["sources"]      = json.loads(d.get("sources")      or "[]")
    return d