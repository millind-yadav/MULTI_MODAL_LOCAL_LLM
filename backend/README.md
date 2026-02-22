# Backend — MULTI_MODAL_LOCAL_LLM

This folder contains the FastAPI backend for the local LLM chat app.

Quickstart (development)
------------------------
1. Create and activate a Python virtual environment:

```bash
cd backend
python -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the server (development):

```bash
uvicorn main:app --reload --port 8000
```

Key files
---------
- `main.py` — FastAPI application and route handlers (`/chat`, `/chat/stream`, `/upload`, `/sessions`, `/audio/*`).
- `src/agent.py` — Smart router + chat logic. Routes messages to `direct`, `web`, or `pdf` flows and calls the LLM.
- `src/tools.py` — PDF ingestion (`ingest_pdf`), ChromaDB RAG (`_pdf_search`), and web search (`_web_search` using `ddgs`).
- `src/llm_engine.py` — Ollama `ChatOllama` factory and embeddings helper.
- `src/storage.py` — Async SQLite session/message persistence.
- `src/audio.py` — Whisper transcription and gTTS TTS helpers.
- `requirements.txt` — Python dependencies (ensure `ddgs` is installed for web search).

Environment
-----------
The backend reads configuration from `.env` (via `src/config.py`). Important keys:

- `OLLAMA_BASE_URL` — URL for Ollama (default `http://localhost:11434`).
- `OLLAMA_MODEL` — model tag to use (default `llama3.2`).

Data storage
------------
- Uploaded PDFs: `data/knowledge_base/` (files are stored here when uploaded).
- ChromaDB persistence: `data/vector_store/`.
- Chat history SQLite DB: `data/chat_history.db`.

API examples
------------
- Non-stream chat (JSON request):

```bash
curl -sS -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"<session-id>","message":"What is 2+2?"}'
```

- Streaming chat (SSE):

```bash
curl -N -X POST http://localhost:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"<session-id>","message":"latest AI news"}'
```

Notes
-----
- Ensure Ollama is running and the requested model is available.
- If web search is needed, install `ddgs` in the backend venv. The project `requirements.txt` references `ddgs`.