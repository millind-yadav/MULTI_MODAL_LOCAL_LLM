import React, { useState, useRef, useCallback, useEffect } from 'react';
import { Menu, X, AlertTriangle, Bot } from 'lucide-react';
import { useParams, useNavigate } from 'react-router-dom';
import Sidebar from './components/Sidebar';
import ChatArea from './components/ChatArea';
import InputArea from './components/InputArea';
import { ResearchCanvas } from './components/ResearchCanvas';
import { ToastProvider } from './components/Toast';
import { useChat } from './hooks/useChat';
import { useResearch } from './hooks/useResearch';
import * as api from './api';

function AppInner() {
  const { sessionId: urlSessionId } = useParams<{ sessionId?: string }>();
  const navigate = useNavigate();

  const {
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
  } = useChat(urlSessionId);

  // Keep URL in sync with active session
  useEffect(() => {
    if (activeSessionId && activeSessionId !== urlSessionId) {
      navigate(`/v1/${activeSessionId}`, { replace: true });
    }
  }, [activeSessionId]);

  const research = useResearch();

  const [sidebarOpen, setSidebarOpen]         = useState(false);
  const [inputText,   setInputText]           = useState('');
  const [isRecording, setIsRecording]         = useState(false);
  const [isTranscribing, setIsTranscribing]   = useState(false);
  const [selectedModel, setSelectedModel]     = useState('llama3.2');
  const [researchMode, setResearchMode]       = useState(false);
  const [showSmallModelModal, setShowSmallModelModal] = useState(false);
  const [uploadCount, setUploadCount]         = useState(0);

  /** Returns true for tiny models unsuitable for deep research. */
  const isTooSmall = (model: string) => /1\.5b|:1b|\b3b\b/i.test(model);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef   = useRef<Blob[]>([]);

  const activeSession = sessions.find(s => s.id === activeSessionId);

  const handleSend = (text: string, imageB64?: string) => {
    setInputText('');
    if (researchMode) {
      if (isTooSmall(selectedModel)) {
        setShowSmallModelModal(true);
        return;
      }
      sendResearch(text, selectedModel, {
        startNew:    research.startNew,
        addStep:     research.addStep,
        appendToken: research.appendToken,
        finish:      research.finish,
      });
    } else {
      sendMessage(text, selectedModel, imageB64);
    }
  };

  const handleSuggestion = (text: string) => {
    setInputText(text);
  };

  const handleNewChat = async () => {
    const newId = await startNewChat();
    if (newId) navigate(`/v1/${newId}`);
    setSidebarOpen(false);
  };

  const handleSelect = (id: string) => {
    selectSession(id);
    navigate(`/v1/${id}`);
    setSidebarOpen(false);
  };

  const toggleRecording = useCallback(async () => {
    if (isRecording) {
      recorderRef.current?.stop();
      setIsRecording(false);
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      recorderRef.current = recorder;
      chunksRef.current = [];

      recorder.ondataavailable = e => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach(t => t.stop());
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        chunksRef.current = [];
        setIsTranscribing(true);
        try {
          const { text } = await api.transcribeAudio(blob);
          setInputText(prev => prev ? `${prev} ${text}` : text);
        } catch {
          console.error('Transcription failed');
        } finally {
          setIsTranscribing(false);
        }
      };
      recorder.start();
      setIsRecording(true);
    } catch {
      alert('Microphone access denied.');
    }
  }, [isRecording]);

  return (
    <div className="flex h-screen bg-surface overflow-hidden text-txtprimary">
      {/* Mobile overlay */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 bg-void/70 backdrop-blur-sm z-20 md:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* Small model warning modal */}
      {showSmallModelModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-void/70 backdrop-blur-sm">
          <div className="bg-card border border-border rounded-2xl shadow-card-hover p-6 max-w-sm w-full mx-4 animate-fade-in">
            <div className="flex items-start gap-3 mb-4">
              <div className="w-9 h-9 rounded-xl bg-yellow-500/10 border border-yellow-500/20 flex items-center justify-center shrink-0">
                <AlertTriangle size={18} className="text-yellow-400" />
              </div>
              <div>
                <h3 className="text-sm font-semibold text-txtprimary mb-1">Model too small for Deep Research</h3>
                <p className="text-xs text-txtsecondary leading-relaxed">
                  Deep Research requires a capable model to plan, search, and synthesise complex reports.
                  Please switch to <span className="text-accent font-medium">llama3.1:8b</span>,{' '}
                  <span className="text-accent font-medium">deepseek-r1:7b</span>, or a larger model.
                </p>
              </div>
            </div>
            <div className="flex gap-2 justify-end">
              <button
                onClick={() => setShowSmallModelModal(false)}
                className="px-3 py-1.5 text-xs text-txtsecondary hover:text-txtprimary transition-colors"
              >
                Cancel
              </button>
              <button
                onClick={() => setShowSmallModelModal(false)}
                className="px-3 py-1.5 text-xs bg-accent text-void rounded-lg font-medium
                           hover:opacity-90 active:scale-95 transition-all flex items-center gap-1.5"
              >
                <Bot size={12} />
                Change Model
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Sidebar */}
      <div className={`
        fixed inset-y-0 left-0 z-30 md:relative md:z-auto
        transform transition-transform duration-200
        ${sidebarOpen ? 'translate-x-0' : '-translate-x-full'}
        md:translate-x-0
      `}>
        <Sidebar
          sessions={sessions}
          activeSessionId={activeSessionId}
          onSelect={handleSelect}
          onNewChat={handleNewChat}
          onDelete={deleteSession}
          onRename={(id, title) => api.renameSession(id, title).catch(() => {})}
          isOpen={true}
          selectedModel={selectedModel}
          uploadCount={uploadCount}
        />
      </div>

      {/* Main column + Research canvas */}
      <div className="flex flex-1 min-w-0 overflow-hidden">
        {/* Main chat column */}
        <div className={`flex flex-col overflow-hidden transition-all duration-300 ${
          research.canvasOpen ? 'flex-1 min-w-0' : 'flex-1'
        }`}>
          {/* Header */}
          <header className="flex items-center gap-3 px-4 py-3 border-b border-border/60 bg-surface/80 backdrop-blur-sm shrink-0">
            <button
              onClick={() => setSidebarOpen(v => !v)}
              className="md:hidden p-1.5 rounded-lg text-txtsecondary hover:text-txtprimary hover:bg-card transition-colors"
            >
              {sidebarOpen ? <X size={18} /> : <Menu size={18} />}
            </button>

            <h1 className="text-sm font-semibold text-txtprimary truncate flex-1">
              {activeSession?.title ?? 'New Conversation'}
            </h1>

            <div className="flex items-center gap-1.5 text-xs text-txtsecondary shrink-0">
              <span className="w-1.5 h-1.5 rounded-full bg-accent shadow-accent-glow animate-pulse" />
              {selectedModel.replace(/:latest$/, '')}
            </div>
          </header>

          {/* Chat area */}
          <ChatArea
            messages={messages}
            isLoading={isLoading}
            onSuggestion={handleSuggestion}
            onViewInCanvas={(content, sources, messageId) =>
              research.viewHistorical(content, sources, messageId)
            }
          />

          {/* Input */}
          <InputArea
            value={inputText}
            onChange={setInputText}
            onSend={handleSend}
            onStop={stopGeneration}
            isLoading={isLoading}
            isRecording={isRecording}
            isTranscribing={isTranscribing}
            onToggleRecording={toggleRecording}
            selectedModel={selectedModel}
            onModelChange={setSelectedModel}
            researchMode={researchMode}
            onToggleResearch={() => setResearchMode(v => !v)}
            onUpload={() => setUploadCount(c => c + 1)}
          />
        </div>

        {/* Research canvas — slides in from right */}
        {research.canvasOpen && (
          <ResearchCanvas
            isResearching={research.isResearching}
            content={research.content}
            sources={research.sources}
            steps={research.steps}
            duration={research.duration}
            rounds={research.rounds}
            onClose={research.closeCanvas}
          />
        )}
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ToastProvider>
      <AppInner />
    </ToastProvider>
  );
}
