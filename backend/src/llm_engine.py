"""
llm_engine.py — Ollama connection & LangChain LLM wrapper
──────────────────────────────────────────────────────────
PURPOSE:
  Build and return the ChatOllama object that all LangChain chains/agents use.
  Keeping this isolated means swapping to a different model (or even OpenAI)
  only requires changes here, not throughout the codebase.

DATA FLOW:
  config.py (OLLAMA_BASE_URL, OLLAMA_MODEL)
      ↓
  get_llm()  →  ChatOllama instance
      ↓
  agent.py  (injects into ConversationChain / agent executor)

CONNECTIONS:
  • Imports:  src/config.py
  • Used by:  src/agent.py
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import httpx                                       # to health-check Ollama on startup
from langchain_ollama import ChatOllama
from langchain_core.language_models.chat_models import BaseChatModel

from .config import settings


# ── Health check ───────────────────────────────────────────────────────────────

async def check_ollama_health() -> bool:
    """
    Ping Ollama's /api/tags endpoint to confirm the server is reachable
    and the target model is available.

    Returns:
      True  — server responded and model tag exists in the tag list
      False — connection refused or model not found

    Called by:
      main.py lifespan startup handler to give an early warning log message.

    Steps:
      1. async GET {settings.OLLAMA_BASE_URL}/api/tags using httpx.AsyncClient
      2. Parse response JSON: {"models": [{"name": "llama3.2", ...}, ...]}
      3. Check if settings.OLLAMA_MODEL is in the list of model names
      4. Return True/False; catch any exception and return False
    """
    try:
        async with httpx.AsyncClient(timeout=5) as client:
            resp = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            tags = resp.json().get("models", [])
            names = [m["name"] for m in tags]
            return settings.OLLAMA_MODEL in names or any(settings.OLLAMA_MODEL in n for n in names)
    except Exception:
        return False


# ── LLM factory ────────────────────────────────────────────────────────────────

def get_llm(streaming: bool = False, model: str | None = None) -> BaseChatModel:
    """
    Build and return a ChatOllama instance.

    Args:
      streaming: If True, the LLM will emit tokens one-by-one via callbacks.
                 Pass True when building the streaming endpoint in main.py.
                 Pass False (default) for normal request/response chains.
      model: Optional model name override (e.g. "mistral").
             Falls back to settings.OLLAMA_MODEL when not provided.
    """
    return ChatOllama(
        base_url=settings.OLLAMA_BASE_URL,
        model=model or settings.OLLAMA_MODEL,
        temperature=0.7,
        streaming=streaming,
    )


# ── Embedding model factory ────────────────────────────────────────────────────

def get_embeddings():
    """
    Return a sentence-transformers embedding model for ChromaDB.
    This is kept here so the embedding model is configured alongside the LLM.

    Uses HuggingFaceEmbeddings from langchain_community, which wraps
    sentence-transformers under the hood.

    Key parameters:
      model_name  — settings.EMBEDDING_MODEL  (e.g. "all-MiniLM-L6-v2")
      model_kwargs — {"device": "cpu"}  — forces CPU to avoid CUDA issues locally

    Returns:
      HuggingFaceEmbeddings instance, injected into Chroma in tools.py

    """
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,    
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
