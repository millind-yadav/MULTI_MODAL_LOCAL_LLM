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
import base64
import hashlib
import unicodedata
import asyncio
import logging
import threading
from pathlib import Path
from typing import Optional, Any

import requests

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None  # Graceful fallback if not installed

import ollama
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
_RRF_K         = 60     # RRF parameter: RRF(d) = 1 / (K + rank)
_HYBRID_ALPHA  = 0.6    # Weight for vector search (0.6) vs BM25 (0.4) in hybrid

# ── Vector store singleton ─────────────────────────────────────────────────────
_chroma_client:     Optional[chromadb.PersistentClient] = None
_chroma_collection: Optional[chromadb.Collection]       = None
_db_lock = threading.Lock()

# ── BM25 index cache (rebuilt on first search) ─────────────────────────────────
_bm25_index:      Optional[Any] = None  # BM25Okapi or None
_bm25_docs_cache: list[str] = []  # Parallel array of document texts
_bm25_meta_cache: list[dict] = []  # Parallel array of metadata
_bm25_ids_cache:  list[str] = []  # Parallel array of document IDs
_bm25_lock = threading.Lock()

# ── Cross-encoder cache (lazy loaded) ───────────────────────────────────────────
_cross_encoder: Optional[Any] = None  # CrossEncoder or None
_cross_encoder_lock = threading.Lock()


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

    # Invalidate BM25 cache so it gets rebuilt on next search
    global _bm25_index
    with _bm25_lock:
        _bm25_index = None
    
    logger.info(f"Ingested {len(new_ids)} new chunks from {filename}.")
    return len(new_ids)


# ── URL Ingestion (streaming) ──────────────────────────────────────────────────

async def ingest_url_async(url: str):
    """Stream URL ingestion progress: fetch → parse → chunk → embed."""
    try:
        import requests
        from bs4 import BeautifulSoup
        
        yield {"stage": "fetching", "message": f"Fetching content from {url}"}
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)'
        }
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        
        yield {"stage": "parsing", "message": "Parsing HTML content"}
        
        soup = BeautifulSoup(response.content, 'html.parser')
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        content = '\n'.join(chunk for chunk in chunks if chunk)
        
        if not content or len(content) < 30:
            yield {"stage": "error", "message": "No extractable content found"}
            return
        
        yield {"stage": "chunking", "message": f"Chunking {len(content)} characters"}
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=_CHUNK_SIZE,
            chunk_overlap=_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        doc_chunks = splitter.split_text(content)
        
        yield {"stage": "embedding", "message": f"Embedding {len(doc_chunks)} chunks"}
        
        collection = _get_vector_store()
        filename = f"URL: {url[:50]}..."
        
        ids_added = []
        for i, chunk in enumerate(doc_chunks):
            cleaned = _clean_text(chunk)
            if len(cleaned) < 30:
                continue
            
            uid = hashlib.sha256(f"{url}::{i}::{cleaned}".encode()).hexdigest()[:32]
            
            collection.add(
                documents=[cleaned],
                metadatas=[{"source": filename, "page": "1", "url": url}],
                ids=[uid],
            )
            ids_added.append(uid)
            
            if (i + 1) % max(1, len(doc_chunks) // 5) == 0:
                yield {"stage": "embedding", "progress": f"{i+1}/{len(doc_chunks)}"}
        
        # Invalidate BM25 cache
        global _bm25_index
        with _bm25_lock:
            _bm25_index = None
        
        yield {"stage": "done", "message": f"Ingested {len(ids_added)} chunks from URL", "chunks": len(ids_added)}
        
    except Exception as e:
        logger.error(f"URL ingestion failed for {url}: {e}")
        yield {"stage": "error", "message": str(e)}


# ── YouTube Ingestion (streaming) ──────────────────────────────────────────────

import hashlib
import logging
import urllib.parse as urlparse
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

async def ingest_youtube_async(video_url: str):
    """Stream YouTube transcript ingestion: fetch transcript → chunk → embed."""
    try:
        yield {"stage": "fetching", "message": "Parsing URL and Fetching Transcript"}
        
        # 1. Robust Video ID Extraction
        parsed_url = urlparse.urlparse(video_url)
        video_id = None
        
        if parsed_url.hostname == 'youtu.be':
            video_id = parsed_url.path[1:]
        elif parsed_url.hostname in ('www.youtube.com', 'youtube.com'):
            if parsed_url.path == '/watch':
                video_id = urlparse.parse_qs(parsed_url.query).get('v', [None])[0]
            elif parsed_url.path.startswith(('/embed/', '/v/')):
                video_id = parsed_url.path.split('/')[2]

        if not video_id or len(video_id) != 11:
            yield {"stage": "error", "message": "Invalid YouTube URL: Could not extract Video ID"}
            return

        # 2. Fetch Transcript using the list_transcripts method (More reliable)
        try:
            # This returns a TranscriptList object
            print("Video ID:::",video_id)
            yt_api = YouTubeTranscriptApi()
            transcript_list = yt_api.list(video_id)
            print("After that ")
            
            # Find the best available transcript (prefers manual English, falls back to auto)
            # You can add more languages to the list: ['en', 'es', 'fr']
            transcript = transcript_list.find_transcript(['en'])
            transcript_data = transcript.fetch()
            
            # Combine transcript pieces into a single string
            transcript_text = ' '.join([item.text for item in transcript_data])
            
        except Exception as transcript_err:
            logger.error(f"Transcript API error: {transcript_err}")
            yield {"stage": "error", "message": f"No English transcript found: {str(transcript_err)}"}
            return

        if len(transcript_text) < 30:
            yield {"stage": "error", "message": "Transcript too short to process."}
            return

        # 3. Chunking
        yield {"stage": "chunking", "message": f"Chunking {len(transcript_text)} characters"}
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=_CHUNK_SIZE,
            chunk_overlap=_CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        doc_chunks = splitter.split_text(transcript_text)

        # 4. Embedding and Storage
        yield {"stage": "embedding", "message": f"Embedding {len(doc_chunks)} chunks"}
        
        collection = _get_vector_store()
        filename = f"YouTube: {video_id}"
        ids_added = []

        for i, chunk in enumerate(doc_chunks):
            cleaned = _clean_text(chunk)
            if len(cleaned) < 30:
                continue
            
            # Unique ID based on video ID and chunk index
            uid = hashlib.sha256(f"{video_id}::{i}::{cleaned}".encode()).hexdigest()[:32]
            
            collection.add(
                documents=[cleaned],
                metadatas=[{"source": filename, "video_id": video_id, "url": video_url}],
                ids=[uid],
            )
            ids_added.append(uid)
            
            # Progress reporting
            if (i + 1) % max(1, len(doc_chunks) // 5) == 0:
                yield {"stage": "embedding", "progress": f"{i+1}/{len(doc_chunks)}"}

        # 5. Cache Invalidation
        global _bm25_index
        with _bm25_lock:
            _bm25_index = None
        
        yield {"stage": "done", "message": f"Successfully ingested {len(ids_added)} chunks", "chunks": len(ids_added)}

    except Exception as e:
        logger.error(f"YouTube ingestion critical failure: {e}")
        yield {"stage": "error", "message": f"Internal Error: {str(e)}"}

#
# ---Searxng implementation ()──────────────────────────────────────────────────── 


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


# ── BM25 Index Management ──────────────────────────────────────────────────────

def _rebuild_bm25_index() -> None:
    """Rebuild BM25 index from current vector store."""
    global _bm25_index, _bm25_docs_cache, _bm25_meta_cache, _bm25_ids_cache
    
    if BM25Okapi is None:
        logger.warning("rank_bm25 not installed; hybrid search disabled. Install with: pip install rank_bm25")
        return
    
    try:
        collection = _get_vector_store()
        if collection.count() == 0:
            _bm25_index = None
            _bm25_docs_cache = []
            _bm25_meta_cache = []
            _bm25_ids_cache = []
            return
        
        result = collection.get(include=["documents", "metadatas"])
        docs = result.get("documents", []) or []
        metas = result.get("metadatas", []) or []
        ids = result.get("ids", []) or []
        
        # Tokenize docs for BM25
        tokenized = [doc.lower().split() for doc in docs]
        
        _bm25_index = BM25Okapi(tokenized)
        _bm25_docs_cache = docs
        _bm25_meta_cache = metas
        _bm25_ids_cache = ids
        
        logger.info(f"Rebuilt BM25 index with {len(docs)} documents")
    except Exception as e:
        logger.error(f"Failed to rebuild BM25 index: {e}")
        _bm25_index = None


def _get_or_rebuild_bm25() -> Optional[Any]:
    """Get BM25 index, rebuilding if needed."""
    global _bm25_index
    
    with _bm25_lock:
        if _bm25_index is None:
            _rebuild_bm25_index()
        return _bm25_index


def _rrf_combine(
    vector_results: list[tuple[str, dict, float]],  # (doc, meta, distance)
    bm25_results: list[tuple[str, dict, float]],    # (doc, meta, bm25_score)
    alpha: float = _HYBRID_ALPHA,
) -> list[tuple[str, dict, float]]:
    """
    Combine vector and BM25 results using Reciprocal Rank Fusion (RRF).
    
    RRF score = alpha * (1 / (K + vector_rank)) + (1 - alpha) * (1 / (K + bm25_rank))
    Lower vector distance is better, so we sort explicitly.
    """
    # Create lookup dicts by document content hash
    vector_lookup = {hashlib.md5(doc.encode()).hexdigest(): (i, dist) 
                     for i, (doc, _, dist) in enumerate(vector_results)}
    bm25_lookup = {hashlib.md5(doc.encode()).hexdigest(): (i, score) 
                   for i, (doc, _, score) in enumerate(bm25_results)}
    
    # All documents
    all_docs = set(vector_lookup.keys()) | set(bm25_lookup.keys())
    
    # Compute RRF scores
    rrf_scores: dict[str, float] = {}
    for doc_hash in all_docs:
        vector_rank = vector_lookup.get(doc_hash, (len(vector_results), float('inf')))[0]
        bm25_rank = bm25_lookup.get(doc_hash, (len(bm25_results), 0.0))[0]
        
        vector_rrf = 1.0 / (_RRF_K + vector_rank) if vector_rank < len(vector_results) else 0
        bm25_rrf = 1.0 / (_RRF_K + bm25_rank) if bm25_rank < len(bm25_results) else 0
        
        rrf_scores[doc_hash] = alpha * vector_rrf + (1 - alpha) * bm25_rrf
    
    # Reconstruct combined results sorted by RRF score
    combined = []
    for doc_hash in sorted(rrf_scores.keys(), key=lambda x: -rrf_scores[x]):
        if doc_hash in vector_lookup:
            doc, meta, _ = vector_results[vector_lookup[doc_hash][0]]
            combined.append((doc, meta, 1.0 - rrf_scores[doc_hash]))  # Invert for consistency
        elif doc_hash in bm25_lookup:
            doc, meta, _ = bm25_results[bm25_lookup[doc_hash][0]]
            combined.append((doc, meta, 1.0 - rrf_scores[doc_hash]))
    
    return combined


# ── Cross-Encoder Re-ranking ───────────────────────────────────────────────────

def _get_cross_encoder() -> Optional[Any]:
    """Lazy-load cross-encoder model for re-ranking. Returns None if unavailable."""
    global _cross_encoder
    
    with _cross_encoder_lock:
        if _cross_encoder is None:
            try:
                from sentence_transformers import CrossEncoder
                device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
                _cross_encoder = CrossEncoder(settings.CROSS_ENCODER_MODEL, device=device)
                logger.info(f"Loaded cross-encoder model: {settings.CROSS_ENCODER_MODEL} on device: {device}")
            except ImportError:
                logger.warning("sentence_transformers not installed; cross-encoder re-ranking disabled")
                _cross_encoder = False  # Mark as attempted but unavailable
            except Exception as e:
                logger.error(f"Failed to load cross-encoder: {e}")
                _cross_encoder = False
        
        return _cross_encoder if _cross_encoder is not False else None


def _rerank_with_cross_encoder(query: str, results: list[tuple[str, dict, float]], k: int = 5) -> list[tuple[str, dict, float]]:
    """
    Re-rank search results using a cross-encoder model.
    
    Args:
        query: Original search query
        results: List of (document, metadata, score) tuples to re-rank
        k: Number of top results to return after re-ranking
    
    Returns:
        Re-ranked and truncated results with updated scores (0-1 range)
    """
    if not results:
        return results
    
    cross_encoder = _get_cross_encoder()
    if cross_encoder is None:
        # Fallback: just return top k by original score if cross-encoder unavailable
        return results[:k]
    
    try:
        # Prepare (query, document) pairs for cross-encoder
        pairs = [(query, doc) for doc, _, _ in results]
        
        # Get cross-encoder scores
        scores = cross_encoder.predict(pairs, show_progress_bar=False)
        
        # Normalize scores to 0-1 range (cross-encoder outputs unbounded floats)
        # Apply sigmoid for better normalization
        import numpy as np
        scores = 1.0 / (1.0 + np.exp(-scores))  # sigmoid normalization
        
        # Re-rank by cross-encoder scores
        ranked = sorted(
            zip(results, scores),
            key=lambda x: -x[1],  # Sort by re-ranked score descending
        )[:k]
        
        # Return with cross-encoder scores replacing original scores
        return [(doc, meta, float(score)) for (doc, meta, _), score in ranked]
    
    except Exception as e:
        logger.error(f"Cross-encoder re-ranking failed: {e}")
        # Graceful fallback: return top k by original score
        return results[:k]


# ── RAG search (Hybrid: Vector + BM25) ─────────────────────────────────────────

def _pdf_search(query: str, k: int = _FINAL_K) -> str:
    """Hybrid retrieval combining vector search + BM25 with RRF re-ranking."""
    try:
        collection = _get_vector_store()
        if collection.count() == 0:
            return "No documents found in the knowledge base."
    except Exception as e:
        logger.error(f"Vector store unavailable: {e}")
        return "No documents found in the knowledge base."

    queries = _expand_query(query)
    
    # ── Vector search (existing) ───────────────────────────────────────────────
    vector_hits: dict[str, tuple[str, dict, float]] = {}  # hash → (doc, meta, dist)
    
    for q in queries:
        try:
            res = collection.query(
                query_texts=[q],
                n_results=min(_RETRIEVE_K, collection.count()),
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.warning(f"Vector query failed for '{q}': {e}")
            continue

        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        distances = res.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, distances):
            if dist > _DISTANCE_MAX:
                continue
            fp = hashlib.md5(doc.encode()).hexdigest()
            if fp not in vector_hits or dist < vector_hits[fp][2]:
                vector_hits[fp] = (doc, meta or {}, dist)

    vector_results = list(vector_hits.values())
    
    # ── BM25 search (new) ──────────────────────────────────────────────────────
    bm25_hits: dict[str, tuple[str, dict, float]] = {}  # hash → (doc, meta, score)
    bm25_index = _get_or_rebuild_bm25()
    
    if bm25_index is not None and len(_bm25_ids_cache) > 0:
        try:
            query_tokens = query.lower().split()
            bm25_scores = bm25_index.get_scores(query_tokens)
            
            # Get top BM25 results
            top_indices = sorted(range(len(bm25_scores)), 
                                key=lambda i: -bm25_scores[i])[:_RETRIEVE_K]
            
            for idx in top_indices:
                if bm25_scores[idx] > 0:  # Only include documents with positive score
                    doc = _bm25_docs_cache[idx]
                    meta = _bm25_meta_cache[idx]
                    score = bm25_scores[idx]
                    fp = hashlib.md5(doc.encode()).hexdigest()
                    if fp not in bm25_hits:
                        bm25_hits[fp] = (doc, meta or {}, score)
        except Exception as e:
            logger.warning(f"BM25 search failed: {e}")
    
    bm25_results = list(bm25_hits.values())
    
    # ── RRF combine ────────────────────────────────────────────────────────────
    if not vector_results and not bm25_results:
        return "No relevant content found in the knowledge base for this query."
    
    # Use RRF if both exist, else fall back to whichever is available
    if vector_results and bm25_results:
        combined = _rrf_combine(vector_results, bm25_results, alpha=_HYBRID_ALPHA)
    elif vector_results:
        combined = [(doc, meta, dist) for doc, meta, dist in vector_results]
    else:
        combined = [(doc, meta, 1.0 - (score / 100.0)) for doc, meta, score in bm25_results]
    
    # ── MMR for diversity ──────────────────────────────────────────────────────
    selected = _mmr_select(combined, k=k)
    
    # ── Cross-encoder re-ranking ───────────────────────────────────────────────
    # Re-rank the selected results using a cross-encoder model for better relevance
    selected = _rerank_with_cross_encoder(query, selected, k=k)
    
    # ── Sort by source + page ──────────────────────────────────────────────────
    def page_key(item: tuple[str, dict, float]) -> tuple[str, int]:
        meta = item[1]
        try:
            return (meta.get("source", ""), int(meta.get("page", 0)))
        except ValueError:
            return (meta.get("source", ""), 0)

    selected.sort(key=page_key)

    # ── Format output ──────────────────────────────────────────────────────────
    parts = []
    for doc, meta, score in selected:
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        relevance = round(max(0, min(1, score)) * 100, 1)  # Normalize to 0-100%
        parts.append(f"[Source: {source} | Page {page} | Relevance: {relevance}%]\n{doc}")

    return "\n\n---\n\n".join(parts)


# ── Web search query enhancement ──────────────────────────────────────────────

_NEWS_RE = re.compile(
    r"\b(latest|today|current|now|recent|news|breaking|just|announced|released|"
    r"happened|update|this week|this month|2025|2026)\b",
    re.IGNORECASE,
)

def _correct_typos(query: str) -> str:
    """
    Correct spelling mistakes in the query using pyspellchecker.
    Falls back to original query if spell check fails or is unavailable.
    """
    try:
        from spellchecker import SpellChecker
        spell_checker = SpellChecker()
        
        words = query.split()
        corrected = []
        
        for word in words:
            # Remove punctuation for spell check, but preserve original
            word_clean = re.sub(r'[^\w]', '', word)
            
            if word_clean and spell_checker.unknown([word_clean]):
                # Word is misspelled, find best correction
                suggestions = spell_checker.correction(word_clean)
                if suggestions and suggestions != word_clean:
                    # Preserve original capitalization
                    if word.isupper():
                        corrected.append(suggestions.upper())
                    elif word and word[0].isupper():
                        corrected.append(suggestions.capitalize())
                    else:
                        corrected.append(suggestions)
                else:
                    corrected.append(word)
            else:
                corrected.append(word)
        
        corrected_query = " ".join(corrected)
        if corrected_query != query:
            logger.info(f"Query corrected: '{query}' → '{corrected_query}'")
        return corrected_query
    except Exception as e:
        logger.debug(f"Typo correction failed: {e}")
        return query

def _detect_query_intent(query: str) -> str:
    """
    Detect query intent to categorize search behavior.
    Returns: 'CURRENT_INFO', 'NEWS', 'TECHNICAL', 'HISTORICAL', or 'GENERAL'
    """
    query_lower = query.lower()
    
    # Check for current/live information intent
    if any(keyword in query_lower for keyword in settings.QUERY_INTENT_CURRENT):
        return "CURRENT_INFO"
    
    # Check for news intent
    if any(keyword in query_lower for keyword in settings.QUERY_INTENT_NEWS):
        return "NEWS"
    
    # Check for technical intent
    if any(keyword in query_lower for keyword in settings.QUERY_INTENT_TECHNICAL):
        return "TECHNICAL"
    
    # Check for historical intent
    if any(keyword in query_lower for keyword in settings.QUERY_INTENT_HISTORICAL):
        return "HISTORICAL"
    
    return "GENERAL"

def _expand_query_for_web(query: str, intent: str) -> list[str]:
    """
    Generate query variants based on detected intent.
    Returns list of queries to try in parallel for better coverage.
    """
    variants = [query]  # Always include original
    query_lower = query.lower()
    
    if intent == "CURRENT_INFO":
        # Strip temporal keywords and search for core topic
        temporal_words = ["today", "now", "current", "latest", "right now", "this week", "this month"]
        stripped = query
        for word in temporal_words:
            stripped = re.sub(r"\b" + word + r"\b", "", stripped, flags=re.IGNORECASE).strip()
        if stripped and stripped != query:
            variants.append(stripped)
        # Add "today" variant for recency boost
        variants.append(f"{query} today")
    
    elif intent == "NEWS":
        # Try without "news" keyword
        if "news" in query_lower:
            no_news = re.sub(r"\bnews\b", "", query, flags=re.IGNORECASE).strip()
            if no_news:
                variants.append(no_news)
        # Add "article" variant
        variants.append(f"{query} article")
    
    elif intent == "TECHNICAL":
        # Try without "how to" and add "documentation"
        if "how to" in query_lower:
            no_how = re.sub(r"\bhow to\b", "", query, flags=re.IGNORECASE).strip()
            if no_how:
                variants.append(no_how)
        variants.append(f"{query} documentation")
    
    elif intent == "HISTORICAL":
        # Add year ranges for better historical context
        variants.append(f"{query} history")
        variants.append(f"{query} 1900-2024")
    
    # Remove duplicates while preserving order
    seen = set()
    unique_variants = []
    for v in variants:
        v_lower = v.lower()
        if v_lower not in seen:
            seen.add(v_lower)
            unique_variants.append(v)
    
    return unique_variants[:3]  # Limit to 3 variants

def _filter_results_by_intent(results: list, query: str, intent: str) -> list:
    """
    Filter and re-order search results based on query intent.
    Removes irrelevant results that don't match the intent.
    """
    if not results or intent == "GENERAL":
        return results
    
    query_lower = query.lower()
    filtered = []
    intent_score: dict[int, float] = {}  # result_idx → relevance_boost
    
    for idx, result in enumerate(results):
        title = (result.get("title") or "").lower()
        body = (result.get("body") or result.get("excerpt") or "").lower()
        date = (result.get("date") or "").lower()
        text = f"{title} {body}"
        
        boost = 1.0
        
        if intent == "CURRENT_INFO":
            # Penalize very old articles (pre-2020)
            if "2020" not in date and "2021" not in date and "2022" not in date and \
               "2023" not in date and "2024" not in date and "2025" not in date:
                boost *= 0.5  # Penalize old content
            
            # Boost if result has recent date indicators
            if "today" in text or "now" in text or "just" in text or "breaking" in text:
                boost *= 1.5
            
            # Check for temporal mismatch (e.g., weather query returning historical articles)
            if any(word in text for word in ["blizzard", "hurricane", "earthquake", "flood", "fire"]):
                if title.count("historical") > 0 or title.count("1900") > 0:
                    boost *= 0.2  # Heavily penalize if historical weather event
        
        elif intent == "NEWS":
            # Boost news-like results
            if any(keyword in text for keyword in ["article", "news", "report", "announced", "released"]):
                boost *= 1.3
        
        elif intent == "TECHNICAL":
            # Boost documentation and technical results
            if any(keyword in text for keyword in ["documentation", "tutorial", "guide", "api", "example", "code"]):
                boost *= 1.3
        
        elif intent == "HISTORICAL":
            # Boost historical information
            if any(keyword in text for keyword in ["history", "historical", "century", "year", "era", "period"]):
                boost *= 1.3
        
        intent_score[idx] = boost
        filtered.append(result)
    
    # Re-order by intent score (descending)
    filtered.sort(key=lambda r: -intent_score[results.index(r)])
    return filtered

def _web_search_searxng(query: str, num_results: int = 10) -> str:
    """Search using SearXNG (aggregates Google, Bing, DuckDuckGo)."""
    try:
        url = f"{settings.SEARXNG_URL}/search"
        params = {
            "q": query,
            "format": "json",
            "engines": ",".join(settings.SEARCH_ENGINES),
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        
        results = response.json().get("results", [])[:num_results]
        
        if not results:
            return "No search results found."
        
        formatted = []
        for i, result in enumerate(results, 1):
            title = result.get("title", "No title")
            url = result.get("url", "")
            snippet = result.get("content", "")
            
            formatted.append(
                f"[{i}] {title}\n{snippet}\nSource: {url}"
            )
        
        return "\n\n---\n\n".join(formatted)
    
    except requests.exceptions.ConnectionError:
        logger.error("SearXNG not running at " + settings.SEARXNG_URL)
        return "Search service unavailable. Make sure SearXNG is running."
    except Exception as e:
        logger.error(f"SearXNG search failed: {e}")
        return "Search failed. Please try again."



async def _web_search_async(query: str):
    """Async generator version of web search with query enhancement pipeline using SearXNG."""
    try:
        # ── LAYER 1: Typo Correction ────────────────────────────────────────────
        corrected_query = _correct_typos(query)
        
        # ── LAYER 2: Intent Detection & Query Expansion ──────────────────────────
        intent = _detect_query_intent(corrected_query)
        query_variants = _expand_query_for_web(corrected_query, intent)
        
        logger.info(f"Async query pipeline: '{query}' → corrected='{corrected_query}' → intent={intent}")
        
        # Add headers to bypass bot detection
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36",
            "Accept": "application/json",
            "Accept-Language": "en-US,en;q=0.9",
            "X-Forwarded-For": "127.0.0.1",  # ← ADD THIS
            "X-Real-IP": "127.0.0.1",         # ← ADD THIS
            "Referer": "http://localhost:8888/",
        }
        
        # ── Execute Web Search with Multiple Variants using SearXNG ───────────────
        all_results = []
        seen_urls = set()
        
        for variant in query_variants:
            try:
                url = f"{settings.SEARXNG_URL}/search"
                params = {
                    "q": variant,
                    "format": "json",
                    "engines": ",".join(settings.SEARCH_ENGINES),
                    "language": "en",
                }
                
                # Add headers to request
                response = requests.get(url, params=params, timeout=10, headers=headers)
                response.raise_for_status()
                
                raw = response.json().get("results", [])[:10]
                
                # Deduplicate and add to all_results
                for r in raw:
                    result_url = r.get("url", "")
                    if result_url and result_url not in seen_urls:
                        seen_urls.add(result_url)
                        r["href"] = result_url
                        all_results.append(r)
            
            except requests.exceptions.ConnectionError:
                logger.error("SearXNG not running at " + settings.SEARXNG_URL)
                yield "Search service unavailable. Make sure SearXNG is running."
                return
            except Exception as e:
                logger.warning(f"SearXNG variant '{variant}' failed: {e}")
                continue
        
        if not all_results:
            yield "No web results found for this query."
            return
        
        # ── LAYER 3: Intent-Based Result Filtering & Re-ordering ─────────────────
        filtered_results = _filter_results_by_intent(all_results, corrected_query, intent)
        
        # Deduplicate by domain
        seen_domains: set[str] = set()
        deduped = []
        for r in filtered_results:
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
        
        # Yield results as they're formatted
        for i, r in enumerate(deduped, 1):
            title = r.get("title", "").strip()
            body = (r.get("content") or r.get("body") or r.get("snippet") or "").strip()
            href = r.get("href", "").strip()
            
            result_chunk = f"[{i}] {title}\n{body}\nSource: {href}"
            yield result_chunk
    
    except Exception as e:
        logger.error(f"Async web search failed: {e}")
        yield f"Web search failed: {str(e)}"
# ── Document summarization ───────────────────────────────────────────────────

def summarize_document(filename_hint: str = "") -> str:
    """
    Fetch ALL chunks from the vector store (optionally filtered by filename)
    and return them concatenated in page order — no distance threshold applied.
    Designed for summarisation requests where generic meta-queries would fail
    cosine-distance filtering in _pdf_search.
    """
    try:
        collection = _get_vector_store()
        if collection.count() == 0:
            return "No documents found in the knowledge base. Please upload a PDF first."

        where_filter = None
        if filename_hint.strip():
            # Try to match partial filename (case-insensitive substring)
            all_metas = collection.get(include=["metadatas"])["metadatas"]
            sources = {(m or {}).get("source", "") for m in all_metas}
            matched = [s for s in sources if filename_hint.lower() in s.lower()]
            if matched:
                where_filter = {"source": matched[0]}

        kwargs: dict = {"include": ["documents", "metadatas"]}
        if where_filter:
            kwargs["where"] = where_filter

        result = collection.get(**kwargs)
        docs   = result.get("documents", []) or []
        metas  = result.get("metadatas", []) or []

        if not docs:
            return "No content found for that document."

        # Sort by (source, page) so the summary reads in document order
        combined = sorted(
            zip(docs, metas),
            key=lambda x: (
                (x[1] or {}).get("source", ""),
                int((x[1] or {}).get("page", 0) or 0),
            ),
        )

        parts = []
        for doc, meta in combined:
            source = (meta or {}).get("source", "unknown")
            page   = (meta or {}).get("page", "?")
            parts.append(f"[Source: {source} | Page {page}]\n{doc}")

        return "\n\n---\n\n".join(parts)

    except Exception as e:
        logger.error(f"summarize_document failed: {e}")
        return f"Failed to retrieve document content: {e}"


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
        
        # Invalidate BM25 cache
        global _bm25_index
        with _bm25_lock:
            _bm25_index = None
        
        logger.info(f"Deleted {len(ids)} chunks for '{filename}'.")
        return len(ids)
    except Exception as e:
        logger.error(f"delete_document failed for '{filename}': {e}")
        return 0


# ── Image analysis ────────────────────────────────────────────────────────────

def _resize_image(image_bytes: bytes, max_px: int) -> bytes:
    """
    Resize the longest edge of an image to *max_px* while preserving aspect ratio.
    Returns the resized image as JPEG bytes.
    Uses PIL (Pillow) which runs efficiently on Apple Silicon via Accelerate framework.
    """
    try:
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(image_bytes))
        # Convert palette/RGBA to RGB so JPEG save works
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        w, h = img.size
        if max(w, h) > max_px:
            ratio = max_px / max(w, h)
            new_size = (int(w * ratio), int(h * ratio))
            img = img.resize(new_size, Image.LANCZOS)
            logger.info(f"Resized image {w}x{h} → {new_size[0]}x{new_size[1]} (max_px={max_px})")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85, optimize=True)
        return buf.getvalue()
    except Exception as e:
        logger.warning(f"Image resize failed, sending original: {e}")
        return image_bytes


def analyze_image_bytes(image_bytes: bytes, question: str = "") -> str:
    """
    Send image bytes to the Ollama vision model.
    Image is resized to settings.VISION_MAX_PIXELS before encoding to reduce
    transfer size and Metal GPU inference time.
    Returns a text description / answer from the model.
    """
    try:
        # Resize before encoding — dramatically cuts inference time on Apple Silicon
        image_bytes = _resize_image(image_bytes, settings.VISION_MAX_PIXELS)
        b64 = base64.b64encode(image_bytes).decode("utf-8")
        prompt = question.strip() if question.strip() else (
            "Describe this image in detail. Include all visible text, objects, "
            "people, charts, diagrams, and any other relevant information."
        )
        response = ollama.chat(
            model=settings.VISION_MODEL,
            messages=[{
                "role": "user",
                "content": prompt,
                "images": [b64],
            }],
        )
        # ollama >= 0.4 returns an object; fall back to dict access for older versions
        msg = response.message if hasattr(response, "message") else response["message"]
        content = msg.content if hasattr(msg, "content") else msg["content"]
        return content.strip()
    except Exception as e:
        logger.error(f"Vision model error: {e}")
        return f"Image analysis failed: {e}"


async def analyze_image(image_bytes: bytes, question: str = "") -> str:
    """Async wrapper for analyze_image_bytes — offloads to thread pool."""
    return await asyncio.to_thread(analyze_image_bytes, image_bytes, question)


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
            func=_web_search_searxng,
            description=(
                "Search the internet for current information, news, recent events, or any real-time "
                "facts not available in the knowledge base."
            ),
        ),
    ]