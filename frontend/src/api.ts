// api.ts — All Axios calls to the FastAPI backend
import axios from 'axios';
import type {
  Session,
  Message,
  ChatRequestBody,
  ChatResponseBody,
  TranscribeResponse,
  UploadResponse,
  ModelsResponse,
  Source,
  ResearchStep,
  ResearchDonePayload,
} from './types';

const BASE_URL = import.meta.env.VITE_API_URL ?? '/api/v1';

const api = axios.create({
  // In dev: /api → Vite proxy → http://localhost:8000 (strips /api prefix)
  // In prod: set VITE_API_URL=http://your-backend-host to bypass proxy
  baseURL: BASE_URL,
  headers: { 'Content-Type': 'application/json' },
  timeout: 120_000,
});

api.interceptors.response.use(
  (res) => res,
  (err) => {
    const msg = err.response?.data?.detail ?? err.message ?? 'Unknown error';
    return Promise.reject(new Error(msg));
  }
);

export async function createSession(title: string): Promise<Session> {
  const { data } = await api.post<Session>('/sessions', { title });
  return data;
}

export async function listSessions(): Promise<Session[]> {
  const { data } = await api.get<Session[]>('/sessions');
  return data;
}

export async function getMessages(sessionId: string): Promise<Message[]> {
  const { data } = await api.get<Message[]>(`/sessions/${sessionId}/messages`);
  return data;
}

export async function deleteSession(sessionId: string): Promise<void> {
  await api.delete(`/sessions/${sessionId}`);
}

export async function renameSession(sessionId: string, title: string): Promise<void> {
  await api.patch(`/sessions/${sessionId}`, { title });
}

export async function sendMessage(body: ChatRequestBody): Promise<ChatResponseBody> {
  const { data } = await api.post<ChatResponseBody>('/chat', body);
  return data;
}

/**
 * Stream a chat response via SSE (Server-Sent Events).
 * Uses fetch (not axios) to support streaming.
 * Calls onStatus/onToken/onSources callbacks as events arrive.
 */
export async function streamMessage(
  body: ChatRequestBody,
  onStatus: (s: string) => void,
  onToken: (t: string) => void,
  onSources: (s: Source[]) => void,
  signal: AbortSignal,
  onThinkingToken?: (t: string) => void,
  onThinkingDone?: (duration_s: number) => void,
  onToolResult?: (toolResult: { tool: string; chunk: string; is_final: boolean }) => void,
): Promise<void> {
  const response = await fetch(`${BASE_URL}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = 'token';
  let dataLines: string[] = []; // accumulates multi-line data: fields per SSE message

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        // slice(6) strips mandatory 'data: ' prefix. Do NOT .trim() —
        // leading spaces are part of the token (e.g. ' world' between words).
        dataLines.push(line.slice(6));
      } else if (line === '') {
        // Blank line = SSE message boundary. Reassemble multi-line data with \n.
        if (dataLines.length > 0) {
          const raw = dataLines.join('\n');
          dataLines = [];
          if (currentEvent === 'token') {
            // Always dispatch token events — even pure-whitespace tokens like "\n\n"
            // are meaningful (they separate headings from paragraphs in markdown).
            onToken(raw);
          } else if (currentEvent === 'thinking_token' && onThinkingToken) {
            onThinkingToken(raw);
          } else if (raw.trim()) {
            // For JSON-carrying events, skip genuinely empty frames.
            if (currentEvent === 'status') {
              onStatus(raw.trim());
            } else if (currentEvent === 'sources') {
              try { onSources(JSON.parse(raw)); } catch { /* ignore */ }
            } else if (currentEvent === 'thinking_done' && onThinkingDone) {
              try {
                const parsed = JSON.parse(raw);
                onThinkingDone(parsed.duration_s ?? 0);
              } catch { /* ignore */ }
            } else if (currentEvent === 'tool_result' && onToolResult) {
              try {
                const parsed = JSON.parse(raw);
                onToolResult(parsed);
              } catch { /* ignore */ }
            }
          }
        }
        currentEvent = 'token'; // reset for next message
      }
    }
  }
}

/**
 * Stream a Deep Research response via SSE.
 * Calls onStep / onToken / onDone as named events arrive.
 */
export async function streamResearch(
  body: ChatRequestBody,
  onStep: (step: ResearchStep) => void,
  onToken: (t: string) => void,
  onDone: (done: ResearchDonePayload) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${BASE_URL}/research/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });

  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = 'token';
  let dataLines: string[] = []; // accumulates multi-line data: fields per SSE message

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        // slice(6) strips 'data: ' prefix without trimming the token body.
        // Multiple data: lines per SSE message are joined with \n (SSE spec).
        dataLines.push(line.slice(6));
      } else if (line === '') {
        // Blank line = SSE message boundary.
        if (dataLines.length > 0) {
          const raw = dataLines.join('\n');
          dataLines = [];
          if (currentEvent === 'token') {
            // Always dispatch token — pure-whitespace tokens like "\n\n" are
            // essential for markdown structure (heading/paragraph separators).
            onToken(raw);
          } else if (raw.trim()) {
            if (currentEvent === 'research_step') {
              try { onStep(JSON.parse(raw)); } catch { /* ignore */ }
            } else if (currentEvent === 'research_done') {
              try { onDone(JSON.parse(raw)); } catch { /* ignore */ }
            }
          }
        }
        currentEvent = 'token';
      }
    }
  }
}

export async function uploadPdf(file: File): Promise<UploadResponse> {
  const form = new FormData();
  form.append('file', file);
  const { data } = await api.post<UploadResponse>('/upload', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return data;
}

/**
 * Stream URL ingestion progress via SSE.
 * Calls onProgress callback with { stage, message, progress, or chunks }.
 */
export async function streamIngestUrl(
  url: string,
  onProgress: (event: { stage: string; message?: string; progress?: string; chunks?: number; error?: string }) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${BASE_URL}/upload/url/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ url }),
    signal,
  });

  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = 'progress';
  let dataLines: string[] = [];

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(6));
      } else if (line === '') {
        if (dataLines.length > 0) {
          const raw = dataLines.join('\n');
          dataLines = [];
          try {
            const event = JSON.parse(raw);
            onProgress(event);
          } catch {
            // ignore parse errors
          }
        }
        currentEvent = 'progress';
      }
    }
  }
}

/**
 * Stream YouTube ingestion progress via SSE.
 * Calls onProgress callback with { stage, message, progress, or chunks }.
 */
export async function streamIngestYoutube(
  videoUrl: string,
  onProgress: (event: { stage: string; message?: string; progress?: string; chunks?: number; error?: string }) => void,
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch(`${BASE_URL}/upload/youtube/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video_url: videoUrl }),
    signal,
  });

  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent = 'progress';
  let dataLines: string[] = [];

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() ?? '';

    for (const line of lines) {
      if (line.startsWith('event:')) {
        currentEvent = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(6));
      } else if (line === '') {
        if (dataLines.length > 0) {
          const raw = dataLines.join('\n');
          dataLines = [];
          try {
            const event = JSON.parse(raw);
            onProgress(event);
          } catch {
            // ignore parse errors
          }
        }
        currentEvent = 'progress';
      }
    }
  }
}

export async function transcribeAudio(blob: Blob): Promise<TranscribeResponse> {
  const form = new FormData();
  form.append('file', blob, 'recording.webm');
  const { data } = await api.post<TranscribeResponse>('/audio/transcribe', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return data;
}

export async function listModels(): Promise<ModelsResponse> {
  const { data } = await api.get<ModelsResponse>('/models');
  return data;
}

export async function listDocuments(): Promise<{ documents: { filename: string; chunks: number }[] }> {
  const { data } = await api.get('/documents');
  return data;
}

export async function deleteDocument(filename: string): Promise<void> {
  await api.delete(`/documents/${encodeURIComponent(filename)}`);
}

// ── Traces ────────────────────────────────────────────────────────────────────

export interface TraceStep {
  step:        number;
  thought:     string;
  tool:        string | null;
  tool_input:  string | null;
  observation: string | null;
  duration_ms: number;
}

export interface Trace {
  id:         string;
  session_id: string;
  user_query: string;
  model:      string;
  steps:      TraceStep[];
  total_ms:   number;
  ttft_ms:    number;
  created_at: string;
}

export async function listTraces(limit = 50): Promise<Trace[]> {
  const { data } = await api.get<Trace[]>('/traces', { params: { limit } });
  return data;
}

export async function getTrace(traceId: string): Promise<Trace> {
  const { data } = await api.get<Trace>(`/traces/${traceId}`);
  return data;
}

export async function synthesizeSpeech(text: string): Promise<string> {
  const response = await api.get('/audio/synthesize', {
    params: { text },
    responseType: 'blob',
  });
  return URL.createObjectURL(response.data);
}

// ── Export ──────────────────────────────────────────────────────────────────

export async function exportSessionMarkdown(sessionId: string): Promise<void> {
  try {
    const response = await api.get(`/sessions/${sessionId}/export/markdown`, {
      responseType: 'blob',
    });
    const blob = response.data;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `conversation-${new Date().toISOString().slice(0, 10)}.md`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  } catch (error) {
    throw new Error(`Failed to export as Markdown: ${error}`);
  }
}

export async function exportSessionPdf(sessionId: string): Promise<void> {
  try {
    const response = await api.get(`/sessions/${sessionId}/export/pdf`, {
      responseType: 'blob',
    });
    const blob = response.data;
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `conversation-${new Date().toISOString().slice(0, 10)}.pdf`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  } catch (error) {
    throw new Error(`Failed to export as PDF: ${error}`);
  }
}
