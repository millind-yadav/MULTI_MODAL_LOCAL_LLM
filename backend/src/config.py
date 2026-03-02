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
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    # The URL where the Ollama server is reachable.
    # Inside Docker Compose this is the service name "ollama"; locally use "http://localhost:11434".

    OLLAMA_MODEL: str = "llama3.1:8b"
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

    CROSS_ENCODER_MODEL: str = "cross-encoder/mmarco-MiniLMv2-L12-H384-V1"
    # Cross-encoder model for re-ranking search results.
    # More accurate than similarity scores; used to re-order top-k results before injection to LLM.
    # Downloads on first use (~112 MB). Fast inference on CPU/M-series GPU.

    # --- Web Search Query Enhancement ──────────────────────────────────────────
    QUERY_INTENT_CURRENT: tuple[str, ...] = (
        "today", "now", "current", "latest", "right now", "this week", "this month",
        "recent", "just", "weather", "stock price", "breaking", "live", "happening"
    )
    QUERY_INTENT_NEWS: tuple[str, ...] = (
        "news", "article", "post", "report", "announcement", "breaking",
        "headline", "story", "announced", "released"
    )
    QUERY_INTENT_TECHNICAL: tuple[str, ...] = (
        "how to", "tutorial", "guide", "documentation", "api", "code", "programming",
        "error", "debug", "fix", "solution"
    )
    QUERY_INTENT_HISTORICAL: tuple[str, ...] = (
        "history", "historical", "past", "before", "century", "era", "originated"
    )

    # --- Vision ----------------------------------------------------------------
    VISION_MODEL: str = "qwen3-vl:4b"
    # Ollama vision model used for image analysis.
    # Pull with: ollama pull qwen3-vl:8b
    # Alternatives: llava, moondream, llava:13b, bakllava

    VISION_MAX_PIXELS: int = 1024
    # Max image dimension (width or height) before sending to vision model.
    # Resizing to 1024 px cuts transfer size ~75 % and reduces inference time significantly.

    # --- Ollama / Metal GPU ----------------------------------------------------
    OLLAMA_KEEP_ALIVE: str = "24h"
    # How long Ollama keeps a loaded model in Metal/GPU memory between requests.
    # "24h" = keep for 24 hours — effectively forever for an interactive session.
    # Use "-1" as an INTEGER (not string) via the API for true indefinite keep-alive.
    # Use "0" to unload immediately after each response.

    OLLAMA_NUM_GPU: int = 99
    # Number of GPU layers to offload to Metal.
    # 99 effectively means "all layers" on Apple Silicon.
    # Set to 0 to force CPU-only (useful for debugging).

    #--- Web Search (SearXNG) ------------------------------------------------------
    SEARXNG_URL: str = "http://localhost:8888"  # Docker Compose
    # For local dev: SEARXNG_URL: str = "http://localhost:8888"

    SEARCH_ENGINES: list[str] = ["google", "bing", "duckduckgo"]
    # Which engines SearXNG aggregates from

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
        case_sensitive=True,      
        extra="ignore",           
    )


# ── Singleton instance — import this everywhere ────────────────────────────────
settings = Settings()

