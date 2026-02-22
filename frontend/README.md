# Frontend — MULTI_MODAL_LOCAL_LLM

This folder contains the React + Vite frontend for the local LLM chat UI.

Quickstart (development)
------------------------
1. Install dependencies:

```bash
cd frontend
npm install
```

2. Start the dev server:

```bash
npm run dev -- --port 3000
```

3. Open the app in your browser at `http://localhost:3000` (or the port shown by Vite).

Environment
-----------
- `VITE_API_URL` — optional. If set, the frontend will call the specified backend host. In development the project uses a Vite proxy so `BASE_URL` defaults to `/api`.

Key files
---------
- `src/App.tsx` — top-level app layout and wiring to `useChat`.
- `src/hooks/useChat.ts` — core chat state and streaming orchestration.
- `src/api.ts` — REST + streaming API helpers (`streamMessage` parses SSE events).
- `src/components/*` — UI components: `Sidebar`, `ChatArea`, `InputArea`, `Message` (renders markdown and sources).
- `src/types/index.ts` — shared TS interfaces.

Build for production
--------------------
```bash
npm run build
npm run preview
```

Notes
-----
- The UI expects the backend SSE endpoint at `/chat/stream` when using the default `/api` base path.
- `InputArea` contains model picker and PDF upload button (uploads to backend `/upload`).
