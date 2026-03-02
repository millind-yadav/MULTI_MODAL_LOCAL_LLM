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
from typing import Any, AsyncIterator, Iterator, Optional
import httpx                                       # to health-check Ollama on startup
from langchain_ollama import ChatOllama
from langchain_ollama.chat_models import (
    _get_usage_metadata_from_generation_info,
    _get_tool_calls_from_response,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.messages.ai import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from .config import settings


# ── LLM instance cache — keyed by (model, streaming, planning) ─────────────────
# Re-creating ChatOllama on every request adds unnecessary overhead.
# We cache by the three axes that produce a different config.
_llm_cache: dict[tuple, "ThinkingChatOllama"] = {}


# ── Models that support native thinking (think=True Ollama API flag) ──────────
_THINKING_MODEL_PREFIXES = (
    "qwen3",        # qwen3, qwen3-vl, qwen3:*
    "deepseek-r1",  # deepseek-r1:*
    "deepseek-r2",
    "qwq",          # QwQ reasoning model
)

def _supports_thinking(model_name: str) -> bool:
    """Return True if the model is known to support Ollama's think=True flag."""
    name = (model_name or "").lower()
    return any(name.startswith(p) for p in _THINKING_MODEL_PREFIXES)

# ── Subclass that enables Ollama's native think= parameter ────────────────────

class ThinkingChatOllama(ChatOllama):
    """
    Drop-in replacement for ChatOllama that enables Ollama's native `think=True`
    API flag and correctly surfaces the thinking tokens to callers.

    Problem with stock ChatOllama
    ─────────────────────────────
    • `extract_reasoning=True` works by parsing <think> tags inside message.content.
    • When `think=True` is sent to Ollama, the server streams thinking tokens in
      `message.thinking` (a *separate* field), NOT as <think> tags in content.
    • Stock ChatOllama's `_iterate_over_stream` only reads `message.content`
      → thinking tokens are silently dropped.

    What this subclass does
    ───────────────────────
    1. Adds `think` as a proper pydantic field so it can be set in the constructor.
    2. Overrides `_chat_params` to inject `think=True` into every API call.
    3. Overrides `_iterate_over_stream` to also read `message.thinking` from each
       raw chunk and write it to `chunk.message.additional_kwargs["reasoning_content"]`
       — the same key that `extract_reasoning=True` uses — so the rest of the
       codebase (agent.py) doesn't need to know which path was taken.
    """
    think: Optional[bool] = None   # pydantic field — safe to set in constructor

    def _chat_params(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        params = super()._chat_params(messages, stop, **kwargs)
        if self.think is not None:
            params["think"] = self.think
        return params

    def _iterate_over_stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """
        Extend the parent iterator to capture native Ollama `message.thinking`
        tokens and expose them via additional_kwargs["reasoning_content"].

        When `think=True` is active, Ollama delivers thinking in each partial
        `stream_resp["message"]["thinking"]` field.  The parent implementation
        only reads `stream_resp["message"]["content"]` so thinking is silently
        dropped.  We intercept at the raw-stream level, build the same chunk the
        parent would have produced, and staple the thinking token on.
        """
        is_thinking = False  # tracks <think> tag state for extract_reasoning path

        for stream_resp in self._create_chat_stream(messages, stop, **kwargs):
            if isinstance(stream_resp, str):
                continue

            # ── Build content + generation_info exactly as the parent does ────
            if stream_resp.get("done") is True:
                generation_info = dict(stream_resp)
                generation_info.pop("message", None)
            else:
                generation_info = None

            # Match the parent's exact content-access pattern (bracket notation
            # works for both dict-like and Pydantic __getitem__ objects).
            # .thinking is a Pydantic attribute only — use getattr.
            content: str = (
                stream_resp["message"]["content"]
                if "message" in stream_resp and "content" in stream_resp["message"]
                else ""
            )
            native_thinking: str = getattr(
                stream_resp["message"] if "message" in stream_resp else None,
                "thinking", ""
            ) or ""

            chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content=content,
                    usage_metadata=_get_usage_metadata_from_generation_info(stream_resp),
                    tool_calls=_get_tool_calls_from_response(stream_resp),
                ),
                generation_info=generation_info,
            )

            # ── Path 1: native Ollama think=True ──────────────────────────────
            if native_thinking:
                existing = chunk.message.additional_kwargs.get("reasoning_content", "")
                chunk.message.additional_kwargs["reasoning_content"] = existing + native_thinking

            # ── Path 2: extract_reasoning (<think> tag parser) ────────────────
            elif self.extract_reasoning:
                chunk.message, is_thinking = self._extract_reasoning(
                    chunk.message, is_thinking
                )

            yield chunk

    async def _aiterate_over_stream(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Async mirror of _iterate_over_stream — used by astream() / _astream()."""
        is_thinking = False

        async for stream_resp in self._acreate_chat_stream(messages, stop, **kwargs):
            if isinstance(stream_resp, str):
                continue

            if stream_resp.get("done") is True:
                generation_info = dict(stream_resp)
                generation_info.pop("message", None)
            else:
                generation_info = None

            content: str = (
                stream_resp["message"]["content"]
                if "message" in stream_resp and "content" in stream_resp["message"]
                else ""
            )
            native_thinking: str = getattr(
                stream_resp["message"] if "message" in stream_resp else None,
                "thinking", ""
            ) or ""

            chunk = ChatGenerationChunk(
                message=AIMessageChunk(
                    content=content,
                    usage_metadata=_get_usage_metadata_from_generation_info(stream_resp),
                    tool_calls=_get_tool_calls_from_response(stream_resp),
                ),
                generation_info=generation_info,
            )

            if native_thinking:
                existing = chunk.message.additional_kwargs.get("reasoning_content", "")
                chunk.message.additional_kwargs["reasoning_content"] = existing + native_thinking
            elif self.extract_reasoning:
                chunk.message, is_thinking = self._extract_reasoning(
                    chunk.message, is_thinking
                )

            yield chunk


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


# ── LLM instance cache ─────────────────────────────────────────────────────────
# Re-creating ChatOllama on every request adds unnecessary overhead.
# Caching by (model, streaming, planning) means the same connection is reused.
_llm_cache: dict[tuple, ThinkingChatOllama] = {}


# ── LLM factory ────────────────────────────────────────────────────────────────

def get_llm(
    streaming: bool = False,
    model: str | None = None,
    planning: bool = False,
) -> BaseChatModel:
    """
    Return a cached ChatOllama instance.

    Args:
      streaming: True  → token-by-token streaming (answer phase).
      model:     Model name override; falls back to settings.OLLAMA_MODEL.
      planning:  True  → fast routing call (temp=0, 100-token cap, no thinking).
                 False → normal answer call (temp=0.7, full output, thinking on).

    Caching: instances are keyed by (model, streaming, planning) so the same
    object is reused across requests — no repeated construction overhead.
    """
    resolved_model = model or settings.OLLAMA_MODEL
    cache_key = (resolved_model, streaming, planning)
    if cache_key in _llm_cache:
        return _llm_cache[cache_key]

    supports_think = _supports_thinking(resolved_model)

    # keep_alive: pass -1 (integer) when config says "24h" or "-1" — the Ollama
    # API accepts Union[float, str] and integer -1 means "keep forever".
    # The string "-1" is invalid in Go's time.ParseDuration and causes a 400.
    raw_keep_alive = settings.OLLAMA_KEEP_ALIVE
    keep_alive: int | str = -1 if raw_keep_alive in ("-1", "forever", "inf") else raw_keep_alive

    if planning:
        # Fast, deterministic routing — only needs to output a short Action block.
        # • temperature=0   — no randomness; deterministic = faster token selection
        # • num_predict=100 — hard cap: valid ReAct response is <80 tokens;
        #                     stops runaway output when the model gets confused
        # • think=False     — suppress thinking; we only need the routing decision
        instance = ThinkingChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=resolved_model,
            temperature=0,
            num_predict=120,   # enough for think-block + routing decision on deepseek/qwen3
            streaming=False,
            keep_alive=keep_alive,
            num_gpu=settings.OLLAMA_NUM_GPU,
            extract_reasoning=False,
            think=None,  # don't send think flag at all for planning calls
        )
    else:
        # Full-quality answer — streaming, with thinking surfaced for UI.
        instance = ThinkingChatOllama(
            base_url=settings.OLLAMA_BASE_URL,
            model=resolved_model,
            temperature=0.7,
            streaming=streaming,
            keep_alive=keep_alive,
            num_gpu=settings.OLLAMA_NUM_GPU,
            extract_reasoning=True,
            think=True if supports_think else None,
        )

    _llm_cache[cache_key] = instance
    return instance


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
    import torch
    from langchain_huggingface import HuggingFaceEmbeddings
    # Auto-detect the best available compute device:
    #   MPS  — Apple Silicon Metal (M1/M2/M3/M4)
    #   CUDA — NVIDIA GPU
    #   CPU  — fallback
    if torch.backends.mps.is_available():
        device = "mps"
        print("Using MPS (Apple Silicon GPU) for embeddings")
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    return HuggingFaceEmbeddings(
        model_name=settings.EMBEDDING_MODEL,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )
