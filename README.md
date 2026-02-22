# MULTI_MODAL_LOCAL_LLM
 
Local-first chat assistant with PDF RAG, web search, streaming tokens, and audio I/O.

Overview
--------
- Purpose: run a private local LLM-powered chat app that can answer general questions,
	search the web, and answer questions about uploaded PDFs using a ChromaDB vector store.
- Frontend: React + Vite UI with streaming token rendering, stop button, status indicators,
	and sources panel.
- Backend: FastAPI server that routes queries (smart router) to either direct LLM calls,
	a DuckDuckGo web search, or a PDF RAG search. Uses Ollama as the local LLM provider.

Quickstart (development)
------------------------
1. Start Ollama locally and ensure your target model is available (default `llama3.2`).
2. Create and activate the Python venv, install backend deps:

```bash
cd backend
/path/to/venv/bin/python -m venv venv     # if you don't have one
source venv/bin/activate
/path/to/venv/bin/pip install -r requirements.txt
# or from repo root: venv/bin/pip install -r backend/requirements.txt
```

3. Run the backend (from repo root or `backend/`):

```bash
cd backend
/path/to/venv/bin/uvicorn main:app --reload --port 8000
```

4. Run the frontend (from `frontend/`):

```bash
cd frontend
npm install
npm run dev -- --port 3000
```

Architecture & Data Flow
------------------------
- Frontend -> Backend via REST + SSE (/chat for sync, /chat/stream for streaming).
- Backend uses Ollama (via `langchain-ollama`) for both non-streaming (`invoke`) and
	streaming (`astream`) LLM responses.
- PDF ingestion stores chunks and embeddings in a ChromaDB collection under `data/vector_store`.
- Conversations and sessions are persisted in a local SQLite file at `data/chat_history.db`.

Important Endpoints
-------------------
- `POST /chat/stream` — stream assistant replies via SSE (`status`, `token`, `sources`, `done`).
- `POST /chat` — non-streaming chat endpoint.
- `POST /upload` — upload PDF and ingest into ChromaDB.
- `GET /sessions`, `POST /sessions`, `GET /sessions/{id}/messages`, `DELETE /sessions/{id}` — session management.
- `POST /audio/transcribe`, `GET /audio/synthesize` — audio STT/TTS endpoints.

File Map (high-level)
----------------------

Backend (backend/src)
- `config.py` — central `settings` (OLLAMA_BASE_URL, OLLAMA_MODEL, paths, embedding model, CORS origins).
- `llm_engine.py` — builds and returns `ChatOllama` instances; health-check for Ollama; embedding factory.
- `agent.py` — conversation router and core chat logic.
	- `_classify(message)` → routes to `direct` | `web` | `pdf` using regex keyword lists.
	- `_build_messages(system, history, user_message)` → constructs LangChain message list.
	- `chat(session_id, user_message, model)` → synchronous request/response flow calling `llm.invoke()`.
	- `chat_stream(session_id, user_message, model)` → streaming flow using `llm.astream()` and yielding SSE events.
- `tools.py` — PDF ingestion and RAG (`ingest_pdf`, `_pdf_search`) and web search (`_web_search` using `ddgs`).
	- `_get_vector_store()` — lazy initialise ChromaDB collection and embedding function.
- `storage.py` — async SQLite session/message persistence (`init_db`, `create_session`, `save_message`, `get_messages`).
- `audio.py` — Whisper-based transcription and gTTS-based TTS helpers.

Frontend (frontend/src)
- `api.ts` — Axios wrapper plus `streamMessage()` which parses SSE events (`status`, `token`, `sources`).
- `types/index.ts` — TypeScript interfaces: `Session`, `Message`, `Source`, request/response bodies.
- `hooks/useChat.ts` — main chat hook: session lifecycle, `sendMessage()` (streaming), `stopGeneration()`.
- `components/Message.tsx` — message bubble, streaming status chip, markdown rendering, sources panel.
- `components/InputArea.tsx` — textarea, send/stop button, model picker, PDF upload, mic recording.
- `components/ChatArea.tsx` — chat message list and empty-state hints.
- `components/Sidebar.tsx` — session list and New Chat button.
- `App.tsx` — wires everything together.

Data & Storage
--------------
- `data/knowledge_base/` — uploaded PDF files used as sources for ingestion.
- `data/vector_store/` — ChromaDB persistence files (embeddings & metadata).
- `data/chat_history.db` — SQLite DB storing sessions and messages.

Notes, Gotchas & Tips
---------------------
- The ReAct agent architecture was intentionally removed in favor of a smart router
	because some local smaller models (`deepseek-r1`) echoed the agent JSON/action format.
	The router calls tools synchronously and then injects context into a direct LLM prompt.
- SSE events are named and parsed manually by the frontend. If streaming appears to hang,
	check that `get_llm()` is called with `streaming=True` for the streaming endpoint.
- Web search uses the `ddgs` package (DuckDuckGo). Ensure `ddgs` is installed in the backend venv.
- If ChromaDB returns no documents, the PDF prompt explicitly instructs the LLM to say so rather than hallucinate.

How to test quickly
--------------------
1. Start backend and frontend as above.
2. In the UI try:
	 - General question: "What is 2+2?" → should stream tokens and complete answer.
	 - Web query: "latest AI news" → should show "Searching the web…" then stream answer and attach sources.
	 - PDF query (after uploading): ask about PDF content → should show "Searching documents…" and return sourced answer.

Contributing
------------
- Backend code lives under `backend/src`. Follow existing styles; prefer small, focused patches.
- Frontend components are in `frontend/src/components`. Use TypeScript types in `frontend/src/types`.

License & Privacy
-----------------
- This project is designed for local, private use — no data is sent to external services by default
	except for optional web search via DuckDuckGo (no API key required) and any model host you run.

-----
Generated overview: for more detail on any file or endpoint, open an issue or ask me to expand a specific file section.
For component-specific instructions see:

- Backend: [backend/README.md](backend/README.md)
- Frontend: [frontend/README.md](frontend/README.md)

