"""
main.py — FastAPI application entry point
──────────────────────────────────────────
PURPOSE:
  Define all HTTP endpoints, configure middleware (CORS), and wire together
  every backend module.  This is the only file that Uvicorn loads directly.

ENDPOINT MAP:
  GET  /health                         — liveness probe
  ── Sessions ──
  POST /sessions                       — create a new chat session
  GET  /sessions                       — list all sessions (for sidebar)
  GET  /sessions/{session_id}/messages — fetch messages for a session
  DELETE /sessions/{session_id}        — delete a session + its messages
  ── Chat ──
  POST /chat                           — send a message, get a reply (blocking)
  POST /chat/stream                    — SSE streaming reply (EventSourceResponse)
  ── Files ──
  POST /upload                         — upload a PDF, ingest to ChromaDB
  ── Audio ──
  POST /audio/transcribe               — audio blob → transcribed text
  GET  /audio/synthesize               — text → MP3 bytes

CONNECTIONS:
  • Imports:  src/config.py, src/storage.py, src/agent.py,
              src/tools.py, src/audio.py, src/llm_engine.py
  • Run with: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
              (set as CMD in backend/Dockerfile)
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import asyncio
import base64
import uuid
import shutil
import tempfile
import httpx
from contextlib import asynccontextmanager
from pathlib import Path
import aiofiles
from fastapi import FastAPI, HTTPException, UploadFile, File, Query, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel

from src.config import settings
from src import storage, agent, audio
from src.tools import ingest_pdf, list_documents, delete_document, analyze_image, ingest_url_async, ingest_youtube_async
from src.llm_engine import check_ollama_health
from src.research import ResearchEngine
from src.export import export_conversation_to_markdown, export_conversation_to_pdf


# ── Pydantic request / response models ────────────────────────────────────────
# Define these before the app so FastAPI generates correct OpenAPI docs.

class CreateSessionRequest(BaseModel):
    title: str = "New Chat"
    # The sidebar shows this title. Frontend sets it to the first message.

class ChatRequest(BaseModel):
    session_id: str
    # UUID from the sessions table — tells agent.py which history to load.
    message: str
    # The user's typed or transcribed text.
    model: str | None = None
    # Optional model override (e.g. "mistral"). Falls back to settings.OLLAMA_MODEL.
    image_b64: str | None = None
    # Base64-encoded image bytes (PNG/JPG/WEBP). If present, the vision model
    # analyzes the image first and injects the description into the ReAct context.

class ChatResponse(BaseModel):
    reply: str
    session_id: str

class SessionResponse(BaseModel):
    id: str
    title: str
    created_at: str

class MessageResponse(BaseModel):
    id: str
    session_id: str
    role: str        # "user" | "assistant"
    content: str
    created_at: str
    is_research: bool = False
    research_sources: list | None = None


class IngestUrlRequest(BaseModel):
    url: str


class IngestYoutubeRequest(BaseModel):
    video_url: str


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs on startup BEFORE any request is handled.

    """
    await storage.init_db()
    print("Database initialized.")
    ollama_ok = await check_ollama_health()
    if not ollama_ok:
        print("WARNING: Ollama is not reachable or model not found.")
    else:
        print(f"Ollama connected. Model: {settings.OLLAMA_MODEL}")
    print("Backend ready.") 
    yield


# ── App creation ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="Local ChatGPT API",
    description="Ollama + LangChain + RAG backend",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the Vite dev server and production frontend to call the API.
# TODO: Replace allow_origins with settings.CORS_ORIGINS after testing.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # Tighten this in production!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Versioned router — all business endpoints live under /v1
router = APIRouter(prefix="/v1")


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    """
    Simple liveness probe.
    Docker Compose and load balancers call this to check if the container is alive.

    Returns: {"status": "ok", "model": settings.OLLAMA_MODEL}
    """
    return {"status": "ok", "model": settings.OLLAMA_MODEL}


@router.get("/models")
async def list_models():
    """
    Returns the list of models currently available in Ollama.
    Proxies GET {OLLAMA_BASE_URL}/api/tags so the frontend never needs
    to know the Ollama host/port directly.
    """
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            resp.raise_for_status()
            data = resp.json()
            # Ollama returns {"models": [{"name": "llama3.2:latest", ...}, ...]}
            models = [{"name": m["name"]} for m in data.get("models", [])]
            return {"models": models, "default": settings.OLLAMA_MODEL}
    except Exception as e:
        # If Ollama is unreachable just return the configured default
        return {"models": [{"name": settings.OLLAMA_MODEL}], "default": settings.OLLAMA_MODEL}


# ── Sessions ───────────────────────────────────────────────────────────────────

@router.post("/sessions", response_model=SessionResponse)
async def create_session(body: CreateSessionRequest):
    """
    Create a new conversation session.

    TODO:
      session = await storage.create_session(title=body.title)
      return session
    """
    session = await storage.create_session(title=body.title)
    return session


@router.get("/sessions", response_model=list[SessionResponse])
async def list_sessions():
    """
    Return all sessions newest-first (for the sidebar).

    TODO:
      return await storage.list_sessions()
    """
    return await storage.list_sessions()


@router.get("/sessions/{session_id}/messages", response_model=list[MessageResponse])
async def get_messages(session_id: str):
    """
    Fetch the full message history of one session.
    Frontend calls this whenever the user clicks a session in the sidebar.
    """

    messages = await storage.get_messages(session_id)
    if not messages:
        return []
    return messages



@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """
    Delete a session and all its messages.
    """
    deleted = await storage.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"message": "Session deleted"}


class RenameSessionBody(BaseModel):
    title: str


@router.patch("/sessions/{session_id}")
async def rename_session(session_id: str, body: RenameSessionBody):
    """Rename a session — persists the title to SQLite."""
    updated = await storage.rename_session(session_id, body.title.strip() or "New Chat")
    if not updated:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"id": session_id, "title": body.title}


# ── Chat ───────────────────────────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest):
    """
    Primary chat endpoint.
    Waits for the full response before returning (no streaming).
    """
    try:
        reply = await agent.chat(
            session_id=body.session_id,
            user_message=body.message,
            model=body.model,
        )
        return ChatResponse(reply=reply, session_id=body.session_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest):
    """
    Streaming chat endpoint using Server-Sent Events (SSE).
    Emits named events: status, token, sources, done, error.
    Frontend consumes this via fetch() + manual SSE line parsing.
    """
    async def sse_generator():
        async for ev in agent.chat_stream(
            session_id=body.session_id,
            user_message=body.message,
            model=body.model,
            image_b64=body.image_b64,
        ):
            event_type = ev.get("event", "token")
            data = ev.get("data", "")
            # SSE spec: newlines inside data MUST be split into separate data: lines.
            # The client concatenates them back with '\n'. Without this, any \n
            # in a streamed token breaks the SSE framing and the character is lost.
            data_lines = "\n".join(f"data: {line}" for line in data.split("\n"))
            yield f"event: {event_type}\n{data_lines}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/research/stream")
async def research_stream(body: ChatRequest):
    """
    Deep Research streaming endpoint.
    Saves user message first, then emits SSE:
      research_step, token, research_done, error
    """
    # Save user message before starting stream so it persists in history
    await storage.save_message(body.session_id, "user", body.message)

    async def sse_generator():
        engine = ResearchEngine(max_rounds=3, queries_per_round=4)
        async for ev in engine.run(
            query=body.message,
            session_id=body.session_id,
            model=body.model,
        ):
            event_type = ev.get("event", "token")
            data       = ev.get("data", "")
            # SSE spec: split newlines into multiple data: lines so \n in tokens
            # is preserved when the client reassembles them.
            data_lines = "\n".join(f"data: {line}" for line in data.split("\n"))
            yield f"event: {event_type}\n{data_lines}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── File upload ────────────────────────────────────────────────────────────────

@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Accept a PDF upload, save it to data/knowledge_base/, and ingest into ChromaDB.
    """
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Only PDF files are supported")

    dest = settings.BASE_DIR / settings.KNOWLEDGE_BASE_PATH / file.filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    async with aiofiles.open(dest, "wb") as f:
        content = await file.read()
        await f.write(content)

    chunk_count = await ingest_pdf(str(dest), file.filename)
    return {"message": f"Ingested {chunk_count} chunks from {file.filename}"}


@router.post("/upload/url/stream")
async def upload_url_stream(body: IngestUrlRequest):
    """
    Ingest a URL with streaming progress events.
    Emits: stage, message, progress, chunks, error
    """
    async def sse_generator():
        async for event in ingest_url_async(body.url):
            event_type = event.get("stage", "progress")
            data = event.get("message", "") or event.get("progress", "")
            # For structured events like progress objects, send as JSON
            import json
            yield f"event: {event_type}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/upload/youtube/stream")
async def upload_youtube_stream(body: IngestYoutubeRequest):
    """
    Ingest a YouTube video transcript with streaming progress events.
    Emits: stage, message, progress, chunks, error
    """
    async def sse_generator():
        async for event in ingest_youtube_async(body.video_url):
            event_type = event.get("stage", "progress")
            data = event.get("message", "") or event.get("progress", "")
            # For structured events, send as JSON
            import json
            yield f"event: {event_type}\ndata: {json.dumps(event)}\n\n"

    return StreamingResponse(
        sse_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Image analysis ─────────────────────────────────────────────────────────────

@router.post("/analyze-image")
async def analyze_image_endpoint(
    file: UploadFile = File(...),
    question: str = "",
):
    """
    Accept an image upload (PNG/JPG/WEBP/GIF) and return a vision model description.
    Can be called standalone or the result is automatically injected when
    image_b64 is included in the /chat/stream request body.
    """
    allowed = {"image/png", "image/jpeg", "image/webp", "image/gif"}
    if file.content_type not in allowed:
        raise HTTPException(400, f"Unsupported image type: {file.content_type}. Use PNG, JPG, WEBP, or GIF.")

    image_bytes = await file.read()
    description = await analyze_image(image_bytes, question)
    return {"description": description}


# ── Document management ─────────────────────────────────────────────────────────

@router.get("/documents")
async def get_documents():
    """List all ingested documents with their chunk counts."""
    docs = list_documents()
    return {"documents": docs}


@router.delete("/documents/{filename:path}")
async def remove_document(filename: str):
    """Delete all chunks for a given file from the vector store."""
    deleted = delete_document(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"No chunks found for '{filename}'")
    # Also remove the file from disk if it exists
    dest = settings.BASE_DIR / settings.KNOWLEDGE_BASE_PATH / filename
    if dest.exists():
        dest.unlink()
    return {"deleted_chunks": deleted, "filename": filename}


# ── Export ─────────────────────────────────────────────────────────────────────

@router.get("/sessions/{session_id}/export/markdown")
async def export_session_markdown(session_id: str):
    """
    Export a conversation session as Markdown.
    Returns a markdown file for download.
    """
    try:
        session = await storage.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        messages = await storage.get_messages(session_id)
        
        markdown_content = export_conversation_to_markdown(
            session_title=session.get("title", "Conversation"),
            messages=messages,
            model=settings.OLLAMA_MODEL,
        )
        
        return Response(
            content=markdown_content,
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="{session.get("title", "conversation")}.md"'},
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")


@router.get("/sessions/{session_id}/export/pdf")
async def export_session_pdf(session_id: str):
    """
    Export a conversation session as PDF.
    Returns a PDF file for download.
    """
    try:
        session = await storage.get_session(session_id)
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
        
        messages = await storage.get_messages(session_id)
        
        pdf_bytes = export_conversation_to_pdf(
            session_title=session.get("title", "Conversation"),
            messages=messages,
            model=settings.OLLAMA_MODEL,
        )
        
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{session.get("title", "conversation")}.pdf"'},
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Export failed: {str(e)}")


# ── Audio ──────────────────────────────────────────────────────────────────────

@router.post("/audio/transcribe")
async def transcribe(file: UploadFile = File(...)):
    """
    Transcribe audio bytes to text using Whisper.
    """
    audio_bytes = await file.read()
    text = await audio.transcribe_audio(audio_bytes, mime_type=file.content_type)
    return {"text": text}           


@router.get("/audio/synthesize")
async def synthesize(text: str = Query(..., description="Text to convert to speech")):
    """
    Synthesize speech from text using gTTS.
    Returns MP3 bytes that the frontend can play.
    """
    mp3_bytes = await audio.synthesize_speech(text)
    return Response(content=mp3_bytes, media_type="audio/mpeg")


# ── Observability ──────────────────────────────────────────────────────────────────

@router.get("/traces")
async def list_traces(limit: int = Query(50, le=200, description="Max traces to return")):
    """Return the most recent agent ReAct traces for the observability dashboard."""
    return await storage.list_traces(limit=limit)


@router.get("/traces/{trace_id}")
async def get_trace(trace_id: str):
    """Return a single trace by ID including all ReAct steps."""
    trace = await storage.get_trace(trace_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace not found")
    return trace


# Mount the versioned router
app.include_router(router)
