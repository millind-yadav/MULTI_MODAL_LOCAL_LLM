import React, { useState, useRef, useEffect } from 'react';
import { X, Loader, CheckCircle, AlertCircle } from 'lucide-react';
import * as api from '../api';
import { useToast } from './Toast';

interface IngestionEvent {
  stage: string;
  message?: string;
  progress?: string;
  chunks?: number;
  error?: string;
}

interface Props {
  isOpen: boolean;
  type: 'url' | 'youtube'; // 'url' or 'youtube'
  onClose: () => void;
  onSuccess?: () => void;
}

export default function IngestionDialog({ isOpen, type, onClose, onSuccess }: Props) {
  const [input, setInput] = useState('');
  const [isIngesting, setIsIngesting] = useState(false);
  const [progress, setProgress] = useState<IngestionEvent | null>(null);
  const abortControllerRef = useRef<AbortController | null>(null);
  const { toast } = useToast();

  useEffect(() => {
    if (!isOpen) {
      setInput('');
      setProgress(null);
      setIsIngesting(false);
    }
  }, [isOpen]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!input.trim() || isIngesting) return;

    setIsIngesting(true);
    setProgress({ stage: 'starting', message: `Starting ${type === 'youtube' ? 'YouTube' : 'URL'} ingestion…` });
    abortControllerRef.current = new AbortController();

    try {
      if (type === 'youtube') {
        await api.streamIngestYoutube(
          input.trim(),
          (event) => setProgress(event),
          abortControllerRef.current.signal,
        );
      } else {
        await api.streamIngestUrl(
          input.trim(),
          (event) => setProgress(event),
          abortControllerRef.current.signal,
        );
      }
      
      // Wait a moment before closing to show completion state
      await new Promise(resolve => setTimeout(resolve, 800));
      toast(`${type === 'youtube' ? 'YouTube' : 'URL'} ingestion complete!`, 'success');
      onSuccess?.();
      onClose();
    } catch (error) {
      if (abortControllerRef.current?.signal.aborted) {
        toast('Ingestion cancelled', 'info');
      } else {
        const message = error instanceof Error ? error.message : 'Ingestion failed';
        toast(message, 'error');
        setProgress({ stage: 'error', error: message });
      }
    } finally {
      setIsIngesting(false);
    }
  };

  const handleCancel = () => {
    abortControllerRef.current?.abort();
    setIsIngesting(false);
    onClose();
  };

  if (!isOpen) return null;

  const isDone = progress?.stage === 'done';
  const isError = progress?.stage === 'error';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/40 backdrop-blur-sm">
      <div className="w-full max-w-md bg-card border border-border rounded-2xl shadow-2xl p-6 mx-4">
        {/* Header */}
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-lg font-semibold text-txtprimary">
            {type === 'youtube' ? 'Ingest YouTube Video' : 'Ingest URL'}
          </h2>
          <button
            onClick={handleCancel}
            className="text-txtmuted hover:text-txtprimary transition-colors"
          >
            <X size={20} />
          </button>
        </div>

        {/* Form */}
        {!isIngesting && !isDone && (
          <form onSubmit={handleSubmit}>
            <div className="space-y-4 mb-6">
              <div>
                <label className="block text-xs font-semibold text-txtsecondary mb-2 uppercase tracking-wide">
                  {type === 'youtube' ? 'YouTube Video URL' : 'Website URL'}
                </label>
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder={
                    type === 'youtube'
                      ? 'e.g., https://www.youtube.com/watch?v=...'
                      : 'e.g., https://example.com/article'
                  }
                  className="w-full px-3 py-2.5 bg-void border border-border rounded-xl
                             text-txtprimary placeholder-txtmuted
                             focus:outline-none focus:ring-2 focus:ring-accent/50 focus:border-accent
                             transition-all"
                  autoFocus
                  disabled={isIngesting}
                />
              </div>
            </div>

            {/* Actions */}
            <div className="flex gap-3">
              <button
                type="button"
                onClick={handleCancel}
                className="flex-1 px-4 py-2.5 rounded-xl border border-border text-txtprimary
                           hover:bg-void hover:border-border/80 transition-all"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={!input.trim() || isIngesting}
                className="flex-1 px-4 py-2.5 rounded-xl bg-gradient-accent text-void font-medium
                           hover:opacity-90 disabled:opacity-40 disabled:cursor-not-allowed
                           transition-all"
              >
                Ingest
              </button>
            </div>
          </form>
        )}

        {/* Progress */}
        {isIngesting && progress && (
          <div className="space-y-4">
            <div className="space-y-2">
              <div className="flex items-center gap-2">
                <Loader size={16} className="animate-spin text-accent" />
                <span className="text-sm font-medium text-txtprimary capitalize">
                  {progress.stage === 'fetching' && 'Fetching content…'}
                  {progress.stage === 'parsing' && 'Parsing HTML…'}
                  {progress.stage === 'chunking' && 'Splitting into chunks…'}
                  {progress.stage === 'embedding' && 'Embedding chunks…'}
                  {progress.stage === 'starting' && 'Starting…'}
                </span>
              </div>
              {progress.message && (
                <p className="text-xs text-txtsecondary">{progress.message}</p>
              )}
              {progress.progress && (
                <p className="text-xs text-accent font-mono">{progress.progress}</p>
              )}
            </div>
          </div>
        )}

        {/* Done state */}
        {isDone && (
          <div className="space-y-4">
            <div className="flex items-center gap-3 p-3 rounded-xl bg-emerald-500/10 border border-emerald-500/20">
              <CheckCircle size={20} className="text-emerald-400 shrink-0" />
              <div>
                <p className="text-sm font-semibold text-emerald-400">Success!</p>
                <p className="text-xs text-emerald-300/80">
                  {progress.message}
                  {progress.chunks && ` (${progress.chunks} chunks)`}
                </p>
              </div>
            </div>
            <button
              onClick={onClose}
              className="w-full px-4 py-2.5 rounded-xl bg-gradient-accent text-void font-medium
                         hover:opacity-90 transition-all"
            >
              Done
            </button>
          </div>
        )}

        {/* Error state */}
        {isError && (
          <div className="space-y-4">
            <div className="flex items-center gap-3 p-3 rounded-xl bg-red-500/10 border border-red-500/20">
              <AlertCircle size={20} className="text-red-400 shrink-0" />
              <div>
                <p className="text-sm font-semibold text-red-400">Error</p>
                <p className="text-xs text-red-300/80">{progress.error}</p>
              </div>
            </div>
            <button
              onClick={handleCancel}
              className="w-full px-4 py-2.5 rounded-xl bg-gradient-accent text-void font-medium
                         hover:opacity-90 transition-all"
            >
              Close
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
