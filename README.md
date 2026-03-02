<div align="center">

# 🧠 Multi-Modal Local LLM

**A fully private, local-first AI chat assistant — no cloud, no API keys, no data leaving your machine.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=flat&logo=typescript&logoColor=white)](https://typescriptlang.org)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-black?style=flat)](https://ollama.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00?style=flat)](https://trychroma.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

---

## ✨ Features

| Feature | Description |
|---|---|
| 💬 **Streaming Chat** | Real-time token-by-token streaming via Server-Sent Events (SSE) |
| 🔍 **Web Search** | Live DuckDuckGo search with cited sources — no API key needed |
| 📄 **PDF RAG** | Upload PDFs and ask questions; retrieves relevant chunks via ChromaDB |
| 🎙️ **Voice I/O** | Speech-to-text (Whisper) and text-to-speech (gTTS) |
| 🔀 **Smart Router** | Automatically classifies each query → direct LLM / web search / PDF RAG |
| 🗂️ **Multi-Session** | Persistent chat history across sessions stored in local SQLite |
| 🧩 **Model Picker** | Switch between any locally available Ollama model from the UI |
| 🐳 **Docker Support** | Full `docker-compose` stack: Ollama + SearXNG + Backend + Frontend |
| 🔒 **100% Private** | All inference, embeddings, and storage happen on your own hardware |

---

## 🏗️ Architecture

```mermaid
graph TD
    User(["👤 User<br/>(Browser :3000)"])

    subgraph Frontend ["Frontend — React + Vite"]
        UI["Chat UI<br/>(ChatArea, InputArea, Sidebar)"]
        SSE["SSE Stream Parser<br/>(api.ts → streamMessage)"]
        Hooks["useChat Hook<br/>(session lifecycle, stop/abort)"]
    end

    subgraph Backend ["Backend — FastAPI :8000"]
        Router["Smart Query Router<br/>(agent._classify)"]
        LLM["LLM Engine<br/>(ChatOllama via langchain-ollama)"]
        PDFTool["PDF RAG Tool<br/>(ChromaDB + MiniLM embeddings)"]
        WebTool["Web Search Tool<br/>(DuckDuckGo / ddgs)"]
        AudioSvc["Audio Service<br/>(Whisper STT + gTTS TTS)"]
        DB["SQLite Storage<br/>(sessions + messages)"]
    end

    subgraph Local ["Local Services"]
        Ollama["🦙 Ollama<br/>:11434<br/>(Llama 3.2 / any model)"]
        Chroma["🗄️ ChromaDB<br/>(data/vector_store)"]
        SQLite["💾 SQLite<br/>(data/chat_history.db)"]
    end

    User --> UI
    UI --> Hooks --> SSE
    SSE -->|"POST /chat/stream"| Router
    SSE -->|"POST /upload"| PDFTool
    SSE -->|"POST /audio/transcribe"| AudioSvc

    Router -->|"direct"| LLM
    Router -->|"web"| WebTool
    Router -->|"pdf"| PDFTool

    LLM --> Ollama
    PDFTool --> Chroma
    Router --> DB
    DB --> SQLite

    Ollama -.->|"streamed tokens"| SSE
```

---

## 🔄 Request Lifecycle

```mermaid
sequenceDiagram
    participant U as User
    participant FE as Frontend
    participant BE as FastAPI
    participant R as Router
    participant T as Tool (Web/PDF)
    participant LLM as Ollama

    U->>FE: Types message & hits Send
    FE->>BE: POST /chat/stream (SSE)
    BE->>R: _classify(message)

    alt Web Query
        R->>T: DuckDuckGo search
        T-->>BE: formatted results
        BE-->>FE: event: sources
    else PDF Query
        R->>T: ChromaDB vector search
        T-->>BE: top-k chunks
        BE-->>FE: event: sources
    end

    BE->>LLM: llm.astream(messages + context)
    loop Streaming tokens
        LLM-->>BE: token
        BE-->>FE: event: token
        FE-->>U: appends to message bubble
    end

    BE-->>FE: event: done
    BE->>BE: save_message(SQLite)
```

---

## 🗂️ Project Structure

```
├── backend/
│   ├── main.py               # FastAPI app & all route definitions
│   ├── requirements.txt
│   └── src/
│       ├── agent.py          # Smart router + chat / chat_stream logic
│       ├── audio.py          # Whisper STT + gTTS TTS
│       ├── config.py         # Pydantic settings (env vars, paths)
│       ├── export.py         # Conversation PDF export (ReportLab)
│       ├── llm_engine.py     # ChatOllama factory + health check
│       ├── research.py       # Extended research pipeline
│       ├── storage.py        # Async SQLite session/message persistence
│       ├── tool_registry.py  # LangChain Tool wrappers
│       └── tools.py          # PDF ingest/RAG + DuckDuckGo web search
├── frontend/
│   └── src/
│       ├── api.ts            # Axios REST + SSE streamMessage helper
│       ├── App.tsx           # Root component, model state
│       ├── components/
│       │   ├── ChatArea.tsx  # Message list + empty-state hints
│       │   ├── InputArea.tsx # Textarea, mic, PDF upload, model picker
│       │   ├── Message.tsx   # Bubble renderer + markdown + sources panel
│       │   ├── Sidebar.tsx   # Session list + new chat
│       │   └── ...
│       ├── hooks/
│       │   └── useChat.ts    # Core chat state & streaming orchestration
│       └── types/index.ts    # Shared TypeScript interfaces
├── data/
│   ├── knowledge_base/       # Uploaded PDFs
│   ├── vector_store/         # ChromaDB persistence
│   └── chat_history.db       # SQLite DB
└── docker-compose.yml        # Full stack: Ollama + SearXNG + Backend + Frontend
```

---

## 🚀 Getting Started

### Prerequisites

- [Ollama](https://ollama.com) installed and running locally
- Python 3.11+
- Node.js 18+

### 1 — Pull an LLM model

```bash
ollama pull llama3.2
```

### 2 — Backend

```bash
# From repo root
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r backend/requirements.txt

cd backend
uvicorn main:app --reload --port 8000
```

### 3 — Frontend

```bash
cd frontend
npm install
npm run dev -- --port 3000
```

Open **http://localhost:3000** in your browser.

---

## 🐳 Docker (Full Stack)

Spin up the entire stack — Ollama, SearXNG, backend, and frontend — with a single command:

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| Ollama | http://localhost:11434 |
| SearXNG | http://localhost:8888 |

> **Tip:** On first run, pull a model into the running Ollama container:
> ```bash
> docker exec -it ollama ollama pull llama3.1:8b
> ```

---

## 📡 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat/stream` | Streaming SSE chat (`status` → `sources` → `token` → `done`) |
| `POST` | `/chat` | Non-streaming chat response |
| `POST` | `/upload` | Upload a PDF and ingest into ChromaDB |
| `GET` | `/models` | List locally available Ollama models |
| `GET` | `/sessions` | List all chat sessions |
| `POST` | `/sessions` | Create a new session |
| `GET` | `/sessions/{id}/messages` | Retrieve message history for a session |
| `DELETE` | `/sessions/{id}` | Delete a session |
| `POST` | `/audio/transcribe` | Transcribe audio to text (Whisper) |
| `GET` | `/audio/synthesize` | Convert text to speech (gTTS) |

---

## 🛠️ Tech Stack

**Backend**
- [FastAPI](https://fastapi.tiangolo.com) + [Uvicorn](https://www.uvicorn.org) — async REST & SSE server
- [LangChain](https://langchain.com) + [langchain-ollama](https://pypi.org/project/langchain-ollama/) — LLM orchestration
- [Ollama](https://ollama.com) — local model serving (Llama 3.2, Mistral, Gemma, …)
- [ChromaDB](https://trychroma.com) — vector store for PDF RAG
- [sentence-transformers](https://sbert.net) — local `all-MiniLM-L6-v2` embeddings (no OpenAI key)
- [OpenAI Whisper](https://github.com/openai/whisper) — local speech-to-text
- [gTTS](https://gtts.readthedocs.io) — text-to-speech
- [ddgs](https://pypi.org/project/ddgs/) — DuckDuckGo web search (no API key)
- [aiosqlite](https://github.com/omnilib/aiosqlite) — async SQLite session storage

**Frontend**
- [React 18](https://react.dev) + [TypeScript](https://typescriptlang.org) — UI
- [Vite](https://vitejs.dev) — dev server & bundler
- [Tailwind CSS](https://tailwindcss.com) — styling
- [ReactMarkdown](https://github.com/remarkjs/react-markdown) + [react-syntax-highlighter](https://github.com/react-syntax-highlighter/react-syntax-highlighter) — message rendering

---

## 📄 License

MIT — see [LICENSE](LICENSE) for details.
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

