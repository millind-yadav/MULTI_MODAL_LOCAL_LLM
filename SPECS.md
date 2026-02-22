# Project SPEC — MULTI_MODAL_LOCAL_LLM

Date: 2026-02-19

This SPEC file contains the complete project overview and per-file summaries
assembled during the recent refactor and streaming implementation work.

Project Overview
----------------
- Purpose: Local LLM chat app with PDF RAG, DuckDuckGo web search, streaming SSE UI, audio (STT/TTS) support, and sessioned chat history.
- Architecture: React + Vite frontend (port 3000/5173) → FastAPI backend (port 8000) → Ollama LLM (local) + ChromaDB vector store for PDF RAG → SQLite for sessions/messages.

Backend
-------

`backend/src/config.py` — Central settings via `Settings` (pydantic-settings).
- Key fields: `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `BASE_DIR`, `VECTOR_STORE_PATH`, `KNOWLEDGE_BASE_PATH`, `SQLITE_DB_PATH`, `EMBEDDING_MODEL`, `WHISPER_MODEL`, `CORS_ORIGINS`.
- Exports singleton `settings` used throughout the backend.

`backend/src/llm_engine.py` — Ollama connector and embeddings factory.
- `check_ollama_health()` — async health-check of Ollama tags endpoint.
- `get_llm(streaming: bool, model: str|null)` — returns `ChatOllama` instance configured for streaming or non-streaming use.
- `get_embeddings()` — builds HuggingFace embeddings for ChromaDB.

`backend/src/agent.py` — Conversation router and LLM invocation (ReAct removed).
- Routing: `_classify(message)` → `"pdf"` | `"web"` | `"direct"` using `_DOC_KEYWORDS` and `_WEB_KEYWORDS` regexes.
- `_build_messages(system, history, user_message)` — constructs LangChain message list (System/Human/AI).
- `_extract_sources(tool_output, tool_type)` — parse tool outputs into source dicts.
- `_run_tool_sync(tool_type, query)` — synchronously call `_web_search` or `_pdf_search` (used in executor).
- `chat(session_id, user_message, model)` — non-streaming flow: call tool if needed, call `llm.invoke()`, save messages.
- `chat_stream(session_id, user_message, model)` — streaming SSE-style generator that yields events: `status`, `sources`, `token`, `error`, `done`. Calls `_run_tool_sync` in executor, emits `sources` before token streaming, appends tokens via `llm.astream()`, saves conversation at end.
- Note: `initialize_agent` / ReAct removed to avoid echo-back/JSON-action issues on smaller local models.

`backend/src/tools.py` — PDF ingestion, ChromaDB RAG, web search, LangChain Tool wrappers.
- `_get_vector_store()` — lazily initialise chroma collection with sentence-transformers embedding function.
- `ingest_pdf(file_path, filename)` — load PDF via `PyPDFLoader`, chunk via `RecursiveCharacterTextSplitter`, add documents/metadatas/ids to ChromaDB.
- `_pdf_search(query, k=4)` — query chroma collection and format top-k chunks into readable string with `[Source: filename | Page N]` blocks.
- `_web_search(query)` — uses `ddgs.DDGS().text(query, max_results=5)` (package renamed from `duckduckgo-search`); formats title/body/href into joined blocks; returns failure string on error.
- `get_tools()` — returns two `Tool` wrappers (PDF Knowledge Base Search, Web Search) though `agent.py` calls callables directly.

`backend/src/storage.py` — SQLite async chat/session persistence.
- `_db_path()`, `init_db()` — create tables `sessions` and `messages`.
- `create_session(title)`, `list_sessions()`, `delete_session(session_id)`.
- `save_message(session_id, role, content)`, `get_messages(session_id)`.

`backend/src/audio.py` — audio STT/TTS helpers.
- Whisper model singleton (`_get_whisper_model()`).
- `_sync_transcribe(audio_bytes)` — writes file, converts via `pydub` (if available) or direct `whisper` transcription → returns text.
- `_sync_tts(text, lang)` — `gTTS` to bytes.
- `transcribe_audio(...)` and `synthesize_speech(...)` — async wrappers that run sync functions in executor.

`backend/src/__init__.py` — package marker (empty).

Frontend
--------

`frontend/src/types/index.ts` — TypeScript interfaces used across UI.
- `Session`, `Source` (web/pdf), `Message` (includes `status?` and `sources?`), `ChatRequestBody`, `ChatResponseBody`, `ModelsResponse`, `TranscribeResponse`, `UploadResponse`.

`frontend/src/api.ts` — HTTP + streaming utilities.
- Axios `api` instance for REST endpoints (`/sessions`, `/chat`, `/upload`, `/audio/*`, `/models`).
- `streamMessage(body, onStatus, onToken, onSources, signal)` — POST `/chat/stream` via `fetch`, manual SSE parsing handles events: `status`, `token`, `sources`.
- `uploadPdf`, `transcribeAudio`, `listModels`, `synthesizeSpeech`.

`frontend/src/hooks/useChat.ts` — Core chat state & actions hook used by `App`.
- State: `sessions`, `activeSessionId`, `messages`, `isLoading`, `abortControllerRef`.
- `startNewChat`, `selectSession`, `sendMessage(text, model)` — orchestrates optimistic UI, creates session if needed, inserts loading placeholder (`id='__loading__'`), calls `streamMessage`, handles `onStatus` to update loading bubble, `onToken` to append tokens and replace placeholder on first token, `onSources` to attach sources, final cleanup.
- `stopGeneration()` — aborts stream, converts `__loading__` to real partial assistant message (random UUID).
- `deleteSession`.

`frontend/src/components/Message.tsx` — Message bubble renderer.
- Renders user vs assistant bubbles, streaming status chip with icons (`Loader2`, `Globe`, `Search`), markdown rendering (`ReactMarkdown` + GFM), code block highlighting (`react-syntax-highlighter`), and Sources panel (web links with `Globe` and pdf entries with `FileText`).
- Loading state handled via `message.id === '__loading__'`.

`frontend/src/components/InputArea.tsx` — Input row and controls.
- Model picker (lazy loads models via `api.listModels()`), PDF upload button (`uploadPdf`), textarea auto-grow, mic recording and transcription, send/stop toggle (Stop = red square `■`), file upload handling and status.

`frontend/src/components/ChatArea.tsx` — Main chat view that lists messages and scrolls to bottom; shows hint pills when empty.

`frontend/src/components/Sidebar.tsx` — Session list, New Chat button, session delete, model display.

`frontend/src/components/VoiceMode.tsx` & `frontend/src/hooks/useAudio.ts` — present but currently empty stubs.

`frontend/src/main.tsx` — React entry — mounts `App`.

`frontend/src/App.tsx` — top-level app wiring `useChat`, `Sidebar`, `ChatArea`, `InputArea`, recording logic, and selected Ollama model state.

Top-level & Dev Infra
---------------------
- `docker-compose.yml` — optional Compose setup for Ollama + backend + frontend.
- `README.md` — root README (links to component READMEs).
- `backend/main.py` — FastAPI app with routes described below.
- `backend/requirements.txt` — Python deps; updated to use `ddgs>=9.0.0`.

Main API routes (in `backend/main.py`)
------------------------------------
- `POST /chat/stream` — streaming SSE wrapper that yields SSE events from `agent.chat_stream` (`status`, `token`, `sources`, `done`, `error`).
- `POST /chat` — non-streaming `agent.chat`.
- `POST /upload` — save uploaded PDF, call `tools.ingest_pdf`.
- `GET /sessions`, `POST /sessions`, `GET /sessions/{id}/messages`, `DELETE /sessions/{id}` — session management backed by `storage`.
- `POST /audio/transcribe`, `GET /audio/synthesize` — audio endpoints using `audio.py`.
- `GET /models` — lists Ollama models (uses `llm_engine.check_ollama_health` / tags parsing).

Data directories
----------------
- `data/knowledge_base/` — uploaded PDFs (source filenames).
- `data/vector_store/` — ChromaDB persistence files (embeddings & metadata).
- `data/chat_history.db` — SQLite DB storing sessions and messages.

Run / Dev Notes
---------------
Backend (from repo root or `backend/`):
```
cd backend
source venv/bin/activate
uvicorn main:app --reload --port 8000
```

Frontend:
```
cd frontend
npm install
npm run dev -- --port 3000
```

Ollama: ensure Ollama is running on `http://localhost:11434` and the target model (e.g. `llama3.2`) is available.

Important Behavior Notes & Gotchas
---------------------------------
- ReAct agent removed to avoid earlier JSON/action echo issues with some local models; now the router calls tools synchronously and injects context into direct LLM prompts.
- SSE events are named (`status`, `token`, `sources`, `done`, `error`) and parsed manually by the frontend `streamMessage()` helper.
- Sources are emitted before token streaming starts. Frontend attaches sources to the assistant message (including when it's still `__loading__`).
- Stop/cancel: `useChat.stopGeneration()` aborts fetch via `AbortController` and converts `__loading__` placeholder into a partial assistant message.
- Web search package was renamed: `ddgs` is used (install in backend venv). The codebase `requirements.txt` has been updated.

Testing Checklist
-----------------
1. Start Ollama, backend, frontend.
2. Ask a simple question: "What is 2+2?" — should stream tokens and complete answer.
3. Ask a web question: "latest AI news" — should show "Searching the web…", then stream answer and attach web sources.
4. Upload a PDF and ask about it — should show "Searching documents…" and return a sourced answer.
5. Press Stop while streaming — partial reply should remain and the loading bubble should convert to a real message.

Notes on files needing future work
---------------------------------
- `frontend/src/components/VoiceMode.tsx` and `frontend/src/hooks/useAudio.ts` are placeholders.
- `backend/src/storage.py` and `backend/src/llm_engine.py` contain TODO comments and could be extended with more robust error handling and migrations.

If you want this SPEC split into `backend/SPECS.md` and `frontend/SPECS.md`, or converted into reStructuredText, let me know and I will generate those files as well.
