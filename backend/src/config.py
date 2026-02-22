"""
config.py — Centralised application settings
─────────────────────────────────────────────
PURPOSE:
  Single source of truth for every configurable value.
  All other modules import `settings` from here instead of
  reading os.environ directly.

HOW IT WORKS:
  pydantic-settings reads .env (or real environment variables)
  and validates + type-coerces every field automatically.

CONNECTIONS:
  • Imported by: llm_engine.py, storage.py, tools.py, audio.py, main.py
  • Reads from:  ../.env  (or Docker environment block)
"""

# ── Imports ────────────────────────────────────────────────────────────────────
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

# ── Settings model ─────────────────────────────────────────────────────────────

class Settings(BaseSettings):
    """
    All fields below map 1-to-1 to keys in the .env file.
    Pydantic will raise a ValidationError on startup if a required
    field is missing or has the wrong type — catching config mistakes early.
    """

    # --- Ollama / LLM ----------------------------------------------------------
    OLLAMA_BASE_URL: str = "http://ollama:11434"
    # The URL where the Ollama server is reachable.
    # Inside Docker Compose this is the service name "ollama"; locally use "http://localhost:11434".

    OLLAMA_MODEL: str = "llama3.2"
    # The model tag to pull and run.  Change to e.g. "mistral" to swap models without code changes.

    # --- Paths -----------------------------------------------------------------
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    # Resolves to the repo root (MULTI_MODAL_LOCAL_LLM/).

    VECTOR_STORE_PATH: str = "data/vector_store"
    # Relative (to BASE_DIR) path where ChromaDB persists its embeddings.

    KNOWLEDGE_BASE_PATH: str = "data/knowledge_base"
    # Folder where users drop PDF files for RAG ingestion.

    SQLITE_DB_PATH: str = "data/chat_history.db"
    # SQLite file path (relative to BASE_DIR).

    # --- Embedding model -------------------------------------------------------
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    # sentence-transformers model name; downloaded on first run (~80 MB).
    # Used by tools.py when building/querying the ChromaDB vector store.

    # --- Audio -----------------------------------------------------------------
    WHISPER_MODEL: str = "base"
    # Whisper model size: tiny | base | small | medium | large
    # "base" (~74 MB) offers a good speed/accuracy tradeoff for local use.

    # --- CORS ------------------------------------------------------------------
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]
    # Vite dev server runs on 5173 by default; add your production domain here.

    # --- pydantic-settings config ----------------------------------------------
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parent.parent.parent / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=True,      # OLLAMA_MODEL ≠ ollama_model
        extra="ignore",           # Silently ignore unknown keys in .env
    )


# ── Singleton instance — import this everywhere ────────────────────────────────
settings = Settings()

# TODO: After implementing this file, verify it works by running:
#   python -c "from src.config import settings; print(settings.model_dump())"
# from the backend/ directory.  You should see all values printed.
