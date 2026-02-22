"""
tools.py — Production-grade RAG pipeline + web search
───────────────────────────────────────────────────────
RAG improvements over v1:
  • Text cleaning   — strip PDF artifacts (headers/footers, hyphenation, ligatures)
  • Smaller chunks  — 600 chars / 120 overlap → more precise retrieval
  • Multi-query     — expand the user question into 3 phrasings before retrieval
  • MMR retrieval   — max-marginal-relevance avoids redundant near-duplicate chunks
  • Score filter    — discard chunks with cosine distance > threshold (irrelevant)
  • Deduplication   — re-uploading same PDF doesn't create duplicate chunks
  • Store awareness — agent can ask "are there any docs?" before routing
  • Thread-safety   — ChromaDB initialization is locked to prevent race conditions
  • Async ingestion — Heavy PDF processing is offloaded to a background thread
  • HW Acceleration — Auto-detects Apple Silicon (MPS), CUDA, or CPU for embeddings
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import re
import hashlib
import unicodedata
import asyncio
import logging
import threading
from pathlib import Path
from typing import Optional

import torch
from langchain.tools import Tool
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_community.document_loaders import PyMuPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from .config import settings

# ── Logging Setup ──────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────
_CHUNK_SIZE    = 600    # chars — small enough to be precise, big enough for context
_CHUNK_OVERLAP = 120    # 20 % overlap prevents splitting mid-sentence
_RETRIEVE_K    = 8      # candidates before MMR / score filter
_FINAL_K       = 5      # chunks returned to the LLM after MMR + filtering
_DISTANCE_MAX  = 1.4    # cosine distance threshold (0 = identical, 2 = opposite)

# ── Vector store singleton ─────────────────────────────────────────────────────
_chroma_client:     Optional[chromadb.PersistentClient] = None
_chroma_collection: Optional[chromadb.Collection]       = None
_db_lock = threading.Lock()


def _get_vector_store() -> chromadb.Collection:
    global _chroma_client, _chroma_collection
    
    with _db_lock:
        if _chroma_collection is None:
            persist_dir = settings.BASE_DIR / settings.VECTOR_STORE_PATH
            persist_dir.mkdir(parents=True, exist_ok=True)
            _chroma_client = chromadb.PersistentClient(path=str(persist_dir))
            
            # Hardware acceleration for embeddings (utilizes Apple Silicon MPS if available)
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Initializing SentenceTransformer on device: {device}")
            
            ef = SentenceTransformerEmbeddingFunction(
                model_name=settings.EMBEDDING_MODEL,
                device=device,
            )
            _chroma_collection = _chroma_client.get_or_create_collection(
                name="knowledge_base",
                embedding_function=ef,
                metadata={"hnsw:space": "cosine"},
            )
    return _chroma_collection


def has_documents() -> bool:
    """Return True if at least one chunk is stored (used by router)."""
    try:
        return _get_vector_store().count() > 0
    except Exception as e:
        logger.error(f"Error checking document count: {e}")
        return False


# ── Text cleaning ──────────────────────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Remove common PDF extraction artifacts before embedding."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u00ad\u200b\u200c\u200d\ufeff]", "", text)
    text = re.sub(r"-\n(\S)", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"(?m)^\s*\d+\s*$", "", text)
    text = re.sub(r"(?m)^[\-=_*]{4,}\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── PDF ingestion ──────────────────────────────────────────────────────────────

async def ingest_pdf(file_path: str, filename: str) -> int:
    """
    Asynchronous wrapper to prevent blocking the main event loop 
    while the CPU-heavy synchronous ingestion runs.
    """
    return await asyncio.to_thread(_sync_ingest_pdf, file_path, filename)


def _sync_ingest_pdf(file_path: str, filename: str) -> int:
    """Load → clean → chunk → deduplicate → embed → store."""
    try:
        # Upgraded to PyMuPDFLoader for better layout extraction
        loader = PyMuPDFLoader(file_path)
        pages  = loader.load()
    except Exception as e:
        logger.error(f"Failed to load PDF {filename}: {e}")
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_CHUNK_SIZE,
        chunk_overlap=_CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    try:
        collection = _get_vector_store()
    except Exception as e:
        logger.error(f"Failed to connect to vector store: {e}")
        return 0

    candidate_ids = []
    candidate_docs: list[str] = []
    candidate_metas: list[dict] = []

    for i, chunk in enumerate(chunks):
        cleaned = _clean_text(chunk.page_content)
        if len(cleaned) < 30:          
            continue
        chunk.metadata["source"] = filename
        
        # Hashing the entire cleaned string to prevent aggressive deduplication
        uid = hashlib.sha256(
            f"{filename}::{i}::{cleaned}".encode()
        ).hexdigest()[:32]
        
        candidate_ids.append(uid)
        candidate_docs.append(cleaned)
        candidate_metas.append({
            "source": filename,
            "page":   str(chunk.metadata.get("page", "?")),
        })

    if not candidate_ids:
        return 0

    existing: set[str] = set()
    for start in range(0, len(candidate_ids), 500):
        batch_ids = candidate_ids[start : start + 500]
        try:
            result = collection.get(ids=batch_ids, include=[])
            existing.update(result.get("ids", []))
        except Exception as e:
            logger.warning(f"Error fetching existing chunk IDs: {e}")

    new_docs:  list[str]  = []
    new_metas: list[dict] = []
    new_ids:   list[str]  = []
    for uid, doc, meta in zip(candidate_ids, candidate_docs, candidate_metas):
        if uid not in existing:
            new_ids.append(uid)
            new_docs.append(doc)
            new_metas.append(meta)

    for start in range(0, len(new_ids), 500):
        try:
            collection.add(
                documents=new_docs[start : start + 500],
                metadatas=new_metas[start : start + 500],
                ids=new_ids[start : start + 500],
            )
        except Exception as e:
            logger.error(f"Error adding chunks to ChromaDB: {e}")

    logger.info(f"Ingested {len(new_ids)} new chunks from {filename}.")
    return len(new_ids)


# ── Multi-query expansion ──────────────────────────────────────────────────────

def _expand_query(question: str) -> list[str]:
    """Return 2–3 rephrasings of the question to improve recall."""
    q = question.strip().rstrip("?")
    variants = [question]

    if not re.search(r"\bdocument\b|\bpdf\b", q, re.I):
        variants.append(f"What does the document say about {q}?")

    noun = re.sub(r"^(what|how|why|when|where|who)\s+(is|are|was|were|does|do|did)\s+",
                  "", q, flags=re.I).strip()
    if noun and noun.lower() != q.lower():
        variants.append(noun)

    return variants[:3]


# ── MMR helper ────────────────────────────────────────────────────────────────

def _mmr_select(
    candidates: list[tuple[str, dict, float]],   
    k: int,
    lambda_mult: float = 0.6,
) -> list[tuple[str, dict, float]]:
    """Greedy Maximum Marginal Relevance selection."""
    if len(candidates) <= k:
        return candidates

    selected: list[tuple[str, dict, float]] = []
    remaining = list(candidates)

    while len(selected) < k and remaining:
        if not selected:
            best = min(remaining, key=lambda x: x[2])
        else:
            selected_words = set(
                w for doc, _, _ in selected for w in doc.lower().split()
            )

            def mmr_score(item: tuple[str, dict, float]) -> float:
                doc, _, dist = item
                words  = set(doc.lower().split())
                overlap = len(words & selected_words) / max(len(words), 1)
                return lambda_mult * dist + (1 - lambda_mult) * (-overlap)

            best = min(remaining, key=mmr_score)

        selected.append(best)
        remaining.remove(best)

    return selected


# ── RAG search ────────────────────────────────────────────────────────────────

def _pdf_search(query: str, k: int = _FINAL_K) -> str:
    """Production-grade retrieval using ChromaDB."""
    try:
        collection = _get_vector_store()
        if collection.count() == 0:
            return "No documents found in the knowledge base."
    except Exception as e:
        logger.error(f"Vector store unavailable: {e}")
        return "No documents found in the knowledge base."

    queries  = _expand_query(query)
    seen_ids: set[str] = set()
    all_hits: list[tuple[str, dict, float]] = []

    for q in queries:
        try:
            res = collection.query(
                query_texts=[q],
                n_results=min(_RETRIEVE_K, collection.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning(f"Query failed for '{q}': {e}")
            continue

        docs      = res.get("documents",  [[]])[0]
        metas     = res.get("metadatas",  [[]])[0]
        distances = res.get("distances",  [[]])[0]

        for doc, meta, dist in zip(docs, metas, distances):
            if dist > _DISTANCE_MAX:
                continue
            
            # Using the full document text for accurate deduplication across queries
            fp = hashlib.md5(doc.encode()).hexdigest()
            if fp in seen_ids:
                continue
            seen_ids.add(fp)
            all_hits.append((doc, meta or {}, dist))

    if not all_hits:
        return "No relevant content found in the knowledge base for this query."

    all_hits.sort(key=lambda x: x[2])
    selected = _mmr_select(all_hits, k=k)

    def page_key(item: tuple[str, dict, float]) -> tuple[str, int]:
        meta = item[1]
        try:
            return (meta.get("source", ""), int(meta.get("page", 0)))
        except ValueError:
            return (meta.get("source", ""), 0)

    selected.sort(key=page_key)

    parts = []
    for doc, meta, dist in selected:
        source = meta.get("source", "unknown")
        page   = meta.get("page",   "?")
        score  = round(1 - dist / 2, 2)   
        parts.append(f"[Source: {source} | Page {page} | Relevance: {score}]\n{doc}")

    return "\n\n---\n\n".join(parts)


# ── Web search ────────────────────────────────────────────────────────────────

_NEWS_RE = re.compile(
    r"\b(latest|today|current|now|recent|news|breaking|just|announced|released|"
    r"happened|update|this week|this month|2025|2026)\b",
    re.IGNORECASE,
)

def _web_search(query: str) -> str:
    """Search the web with DuckDuckGo. Uses news() for news queries, text() otherwise."""
    try:
        from ddgs import DDGS

        is_news = bool(_NEWS_RE.search(query))

        with DDGS() as ddgs:
            if is_news:
                # news() returns actual article snippets with titles + bodies
                raw = list(ddgs.news(
                    query,
                    max_results=10,
                    safesearch="moderate",
                ))
                # news() uses 'url' key, normalise to 'href'
                for r in raw:
                    if "url" in r and "href" not in r:
                        r["href"] = r["url"]
            else:
                raw = list(ddgs.text(
                    query,
                    max_results=10,
                    timelimit="m",
                    safesearch="moderate",
                ))

        if not raw:
            # fallback: text search with no timelimit
            with DDGS() as ddgs:
                raw = list(ddgs.text(query, max_results=10, safesearch="moderate"))

        if not raw:
            return "No web results found for this query."

        seen_domains: set[str] = set()
        deduped = []
        for r in raw:
            href = r.get("href", "")
            try:
                from urllib.parse import urlparse
                domain = urlparse(href).netloc.replace("www.", "")
            except Exception:
                domain = href
            if domain not in seen_domains:
                seen_domains.add(domain)
                deduped.append(r)
            if len(deduped) >= 7:
                break

        parts = []
        for i, r in enumerate(deduped, 1):
            title = r.get("title", "").strip()
            body  = (r.get("body") or r.get("excerpt") or r.get("snippet") or "").strip()
            href  = r.get("href",  "").strip()
            date  = r.get("date",  "").strip()
            date_str = f" ({date})" if date else ""
            parts.append(f"[{i}] {title}{date_str}\n{body}\nSource: {href}")

        return "\n\n---\n\n".join(parts)

    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return f"Web search failed: {str(e)}"


# ── Document management ────────────────────────────────────────────────────────

def list_documents() -> list[dict]:
    """
    Return a list of all ingested documents with their chunk counts.
    Each entry: {"filename": str, "chunks": int}
    """
    try:
        collection = _get_vector_store()
        total = collection.count()
        if total == 0:
            return []
        # Fetch all metadata (no embeddings/documents needed)
        result = collection.get(include=["metadatas"])
        counts: dict[str, int] = {}
        for meta in result.get("metadatas", []):
            src = (meta or {}).get("source", "unknown")
            counts[src] = counts.get(src, 0) + 1
        return [{"filename": name, "chunks": cnt} for name, cnt in sorted(counts.items())]
    except Exception as e:
        logger.error(f"list_documents failed: {e}")
        return []


def delete_document(filename: str) -> int:
    """
    Delete all chunks belonging to a given filename from the vector store.
    Returns the number of chunks deleted.
    """
    try:
        collection = _get_vector_store()
        result = collection.get(
            where={"source": filename},
            include=[],
        )
        ids = result.get("ids", [])
        if ids:
            collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} chunks for '{filename}'.")
        return len(ids)
    except Exception as e:
        logger.error(f"delete_document failed for '{filename}': {e}")
        return 0


# ── LangChain Tool wrappers ────────────────────────────────────────────────────

def get_tools() -> list[Tool]:
    return [
        Tool(
            name="PDF Knowledge Base Search",
            func=_pdf_search,
            description=(
                "Search all uploaded documents (CVs, resumes, job descriptions, PDFs, reports). "
                "MUST be called for any question about document contents, candidate qualifications, "
                "job requirements, or fit assessments."
            ),
        ),
        Tool(
            name="Web Search",
            func=_web_search,
            description=(
                "Search the internet for current information, news, recent events, or any real-time "
                "facts not available in the knowledge base."
            ),
        ),
    ]