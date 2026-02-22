// types/index.ts — Shared TypeScript interfaces

export interface Session {
  id: string;
  title: string;
  created_at: string;
}

export interface Source {
  type: 'web' | 'pdf';
  url?: string;       // web sources
  title?: string;     // web title
  filename?: string;  // pdf sources — original file name
  page?: string;      // pdf sources — page number
  snippet?: string;   // excerpt preview
}

export interface Message {
  id: string;
  session_id: string;
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
  status?: string;              // live status while streaming ("Thinking…", "Searching the web…")
  sources?: Source[];           // shown below completed assistant responses
  is_research?: boolean;        // true when message is a Deep Research report
  research_sources?: Source[];  // sources from research_reports (loaded from history)
}

export interface ResearchStep {
  step: 'plan' | 'search' | 'evaluate' | 'round' | 'synthesize';
  queries?: string[];    // plan
  query?: string;        // search
  source?: 'web' | 'pdf'; // search
  needs_more?: boolean;  // evaluate
  reason?: string;       // evaluate
  round?: number;        // round
}

export interface ResearchDonePayload {
  sources: Source[];
  queries_used: string[];
  rounds: number;
  duration_s: number;
  message_id: string;
}

export interface ChatRequestBody {
  session_id: string;
  message: string;
  model?: string;
}

export interface ChatResponseBody {
  reply: string;
  session_id: string;
}

export interface OllamaModel {
  name: string;
}

export interface ModelsResponse {
  models: OllamaModel[];
  default: string;
}

export interface TranscribeResponse {
  text: string;
}

export interface UploadResponse {
  message: string;
}
