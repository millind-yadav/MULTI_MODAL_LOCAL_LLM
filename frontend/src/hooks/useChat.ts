// hooks/useChat.ts — Core chat state & actions hook
import { useState, useEffect, useCallback, useRef } from 'react';
import type { Session, Message, Source, ResearchStep, ResearchDonePayload } from '../types';
import * as api from '../api';

export function useChat(initialSessionId?: string) {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const activeIdRef = useRef<string | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  activeIdRef.current = activeSessionId;

  // Load sessions on mount — URL param takes priority over localStorage
  useEffect(() => {
    (async () => {
      try {
        const data = await api.listSessions();
        setSessions(data);
        if (data.length > 0) {
          const fromUrl = initialSessionId && data.some(s => s.id === initialSessionId);
          if (fromUrl) {
            setActiveSessionId(initialSessionId!);
          } else {
            const saved = localStorage.getItem('activeSessionId');
            const exists = saved && data.some(s => s.id === saved);
            setActiveSessionId(exists ? saved : data[0].id);
          }
        }
      } catch (err) {
        console.error('Failed to load sessions:', err);
      }
    })();
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Load messages when active session changes
  useEffect(() => {
    if (!activeSessionId) {
      setMessages([]);
      return;
    }
    (async () => {
      try {
        const data = await api.getMessages(activeSessionId);
        setMessages(data);
      } catch (err) {
        console.error('Failed to load messages:', err);
      }
    })();
  }, [activeSessionId]);

  const startNewChat = useCallback(async () => {
    try {
      const session = await api.createSession('New Chat');
      setSessions(prev => [session, ...prev]);
      setActiveSessionId(session.id);
      setMessages([]);
      return session.id;
    } catch (err) {
      console.error('Failed to create session:', err);
      return null;
    }
  }, []);

  const selectSession = useCallback((id: string) => {
    setActiveSessionId(id);
  }, []);

  /** Abort the currently streaming response */
  const stopGeneration = useCallback(() => {
    abortControllerRef.current?.abort();
    abortControllerRef.current = null;
    setIsLoading(false);
    // Turn any in-flight loading bubble into a real (possibly partial) message
    setMessages(prev =>
      prev.map(m =>
        m.id === '__loading__'
          ? { ...m, id: crypto.randomUUID(), status: undefined }
          : m
      )
    );
  }, []);

  const sendMessage = useCallback(async (text: string, model?: string, imageB64?: string) => {
    if (!text.trim() && !imageB64 || isLoading) return;

    let sessionId = activeIdRef.current;

    // Auto-create session if none active
    if (!sessionId) {
      const newId = await (async () => {
        try {
          const session = await api.createSession(text.slice(0, 60));
          setSessions(prev => [session, ...prev]);
          setActiveSessionId(session.id);
          setMessages([]);
          return session.id;
        } catch {
          return null;
        }
      })();
      if (!newId) return;
      sessionId = newId;
    }

    const sid = sessionId;
    const assistantMsgId = crypto.randomUUID();

    // Optimistic user bubble + loading assistant bubble
    const userMsg: Message = {
      id: crypto.randomUUID(),
      session_id: sid,
      role: 'user',
      content: text,
      created_at: new Date().toISOString(),
      image_b64: imageB64,
    };
    const loadingMsg: Message = {
      id: '__loading__',
      session_id: sid,
      role: 'assistant',
      content: '',
      status: 'Thinking\u2026',
      created_at: new Date().toISOString(),
    };
    setMessages(prev => [...prev, userMsg, loadingMsg]);
    setIsLoading(true);

    const abortController = new AbortController();
    abortControllerRef.current = abortController;
    let firstToken = true;

    try {
      await api.streamMessage(
        { session_id: sid, message: text, model, image_b64: imageB64 },
        // onStatus — update the loading bubble's status text
        (status) => {
          setMessages(prev =>
            prev.map(m => m.id === '__loading__' ? { ...m, status } : m)
          );
        },
        // onToken — replace placeholder on first token, then append.
        // IMPORTANT: firstToken = false must be set OUTSIDE the setMessages updater.
        // React 18 StrictMode double-invokes updaters to detect side effects.
        // Setting a closure variable inside an updater causes the flag to flip on
        // the first (discarded) invocation so the second invocation always misses,
        // leaving the __loading__ bubble in place for the entire stream duration.
        (token) => {
          if (firstToken) {
            firstToken = false;
            setMessages(prev => prev.map(m =>
              m.id === '__loading__'
                ? { ...m, id: assistantMsgId, content: token, status: undefined }
                : m
            ));
          } else {
            setMessages(prev => prev.map(m =>
              m.id === assistantMsgId
                ? { ...m, content: m.content + token }
                : m
            ));
          }
        },
        // onSources — attach to the assistant message
        (sources: Source[]) => {
          setMessages(prev =>
            prev.map(m =>
              m.id === assistantMsgId || m.id === '__loading__'
                ? { ...m, sources }
                : m
            )
          );
        },
        abortController.signal,
        // onThinkingToken — append each live thinking token to the message
        (token: string) => {
          setMessages(prev =>
            prev.map(m =>
              m.id === assistantMsgId || m.id === '__loading__'
                ? { ...m, thinking: (m.thinking ?? '') + token }
                : m
            )
          );
        },
        // onThinkingDone — set the duration once thinking finishes
        (duration_s: number) => {
          setMessages(prev =>
            prev.map(m =>
              m.id === assistantMsgId || m.id === '__loading__'
                ? { ...m, thinkingDuration: duration_s }
                : m
            )
          );
        },
        // onToolResult — append streaming tool results
        (toolResult) => {
          setMessages(prev =>
            prev.map(m =>
              m.id === assistantMsgId || m.id === '__loading__'
                ? {
                    ...m,
                    toolResults: {
                      ...(m.toolResults ?? {}),
                      [toolResult.tool]: [
                        ...(m.toolResults?.[toolResult.tool] ?? []),
                        toolResult.chunk
                      ]
                    }
                  }
                : m
            )
          );
        },
      );
    } catch (err: any) {
      if (err.name !== 'AbortError') {
        setMessages(prev => prev.filter(m => m.id !== '__loading__'));
        console.error('Stream error:', err);
      }
    } finally {
      setIsLoading(false);
      abortControllerRef.current = null;
      // Clean up loading placeholder if it still exists (e.g. stream ended before first token)
      setMessages(prev =>
        prev.map(m =>
          m.id === '__loading__'
            ? { ...m, id: assistantMsgId, status: undefined }
            : m
        )
      );
      // Update session title on first message (locally + persist to backend)
      setSessions(prev => {
        const needsRename = prev.some(s => s.id === sid && s.title === 'New Chat');
        if (needsRename) {
          // Fire-and-forget — don't block UI on this
          api.renameSession(sid, text.slice(0, 60)).catch(() => {});
        }
        return prev.map(s =>
          s.id === sid && s.title === 'New Chat'
            ? { ...s, title: text.slice(0, 60) }
            : s
        );
      });
    }
  }, [isLoading]);

  /**
   * Send a message through the Deep Research pipeline.
   * The caller supplies callbacks from useResearch() to update the canvas.
   */
  const sendResearch = useCallback(async (
    text: string,
    model: string | undefined,
    callbacks: {
      startNew:     ()                         => void;
      addStep:      (step: ResearchStep)        => void;
      appendToken:  (token: string)             => void;
      finish:       (done: ResearchDonePayload) => void;
    },
  ) => {
    if (!text.trim() || isLoading) return;

    let sessionId = activeIdRef.current;

    // Auto-create session if none active
    if (!sessionId) {
      const newId = await (async () => {
        try {
          const session = await api.createSession(text.slice(0, 60));
          setSessions(prev => [session, ...prev]);
          setActiveSessionId(session.id);
          setMessages([]);
          return session.id;
        } catch {
          return null;
        }
      })();
      if (!newId) return;
      sessionId = newId;
    }

    const sid = sessionId;

    // Optimistic user bubble
    const userMsg: Message = {
      id:         crypto.randomUUID(),
      session_id: sid,
      role:       'user',
      content:    text,
      created_at: new Date().toISOString(),
    };
    setMessages(prev => [...prev, userMsg]);
    setIsLoading(true);

    // Open canvas and reset its state
    callbacks.startNew();

    const abortController = new AbortController();
    abortControllerRef.current = abortController;
    let accumulatedContent = '';
    const assistantMsgId = crypto.randomUUID();

    try {
      await api.streamResearch(
        { session_id: sid, message: text, model },
        // onStep
        (step: ResearchStep) => callbacks.addStep(step),
        // onToken
        (token: string) => {
          accumulatedContent += token;
          callbacks.appendToken(token);
        },
        // onDone
        (done: ResearchDonePayload) => {
          callbacks.finish(done);
          // Add the completed assistant message to the chat with research metadata
          const assistantMsg: Message = {
            id:               done.message_id || assistantMsgId,
            session_id:       sid,
            role:             'assistant',
            content:          accumulatedContent,
            is_research:      true,
            research_sources: done.sources,
            created_at:       new Date().toISOString(),
          };
          setMessages(prev => [...prev, assistantMsg]);
          // Update session title if still default (locally + persist)
          setSessions(prev => {
            const newTitle = `Research: ${text.slice(0, 50)}`;
            const needsRename = prev.some(s => s.id === sid && s.title === 'New Chat');
            if (needsRename) {
              api.renameSession(sid, newTitle).catch(() => {});
            }
            return prev.map(s =>
              s.id === sid && s.title === 'New Chat'
                ? { ...s, title: newTitle }
                : s
            );
          });
        },
        abortController.signal,
      );
    } catch (err: any) {
      if (err.name !== 'AbortError') {
        console.error('Research stream error:', err);
      }
    } finally {
      setIsLoading(false);
      abortControllerRef.current = null;
    }
  }, [isLoading]);

  const deleteSession = useCallback(async (id: string) => {
    try {
      await api.deleteSession(id);
      setSessions(prev => prev.filter(s => s.id !== id));
      if (activeIdRef.current === id) {
        setActiveSessionId(null);
        setMessages([]);
      }
    } catch (err) {
      console.error('Failed to delete session:', err);
    }
  }, []);

  return {
    sessions,
    activeSessionId,
    messages,
    isLoading,
    startNewChat,
    selectSession,
    sendMessage,
    sendResearch,
    stopGeneration,
    deleteSession,
  };
}
