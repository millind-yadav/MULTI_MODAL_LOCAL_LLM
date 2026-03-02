import React, { useRef, useCallback, useEffect, useState } from 'react';
import { Send, Paperclip, Mic, MicOff, ChevronDown, Check, Bot, Square, Microscope, FileText, X, ImageIcon, Globe, Youtube } from 'lucide-react';
import * as api from '../api';
import type { OllamaModel } from '../types';
import { useToast } from './Toast';
import IngestionDialog from './IngestionDialog';
import logoNeuranest from '../assets/logo-neuranest.png'; // Add NEURANEST logo

interface DocChip {
  filename: string;
  chunks: number;
}

interface Props {
  value: string;
  onChange: (v: string) => void;
  onSend: (text: string, imageB64?: string) => void;
  onStop: () => void;
  isLoading: boolean;
  isRecording: boolean;
  isTranscribing: boolean;
  onToggleRecording: () => void;
  selectedModel: string;
  onModelChange: (model: string) => void;
  researchMode: boolean;
  onToggleResearch: () => void;
  onUpload?: () => void;
}

export default function InputArea({
  value, onChange, onSend, onStop, isLoading,
  isRecording, isTranscribing, onToggleRecording,
  selectedModel, onModelChange,
  researchMode, onToggleResearch, onUpload,
}: Props) {
  const [models, setModels]               = useState<OllamaModel[]>([]);
  const [modelPickerOpen, setModelPickerOpen] = useState(false);
  const [modelsLoading, setModelsLoading] = useState(false);
  const [docs, setDocs]                   = useState<DocChip[]>([]);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [imageB64, setImageB64]           = useState<string | null>(null);
  const [urlDialogOpen, setUrlDialogOpen] = useState(false);
  const [youtubeDialogOpen, setYoutubeDialogOpen] = useState(false);
  const { toast } = useToast();

  const fileRef      = useRef<HTMLInputElement>(null);
  const imageRef     = useRef<HTMLInputElement>(null);
  const textareaRef  = useRef<HTMLTextAreaElement>(null);
  const pickerRef    = useRef<HTMLDivElement>(null);

  // Auto-grow textarea
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = Math.min(el.scrollHeight, 160) + 'px';
  }, [value]);

  // Close picker on outside click
  useEffect(() => {
    const handler = (e: MouseEvent) => {
      if (pickerRef.current && !pickerRef.current.contains(e.target as Node)) {
        setModelPickerOpen(false);
      }
    };
    document.addEventListener('mousedown', handler);
    return () => document.removeEventListener('mousedown', handler);
  }, []);

  // Fetch models when picker opens (lazy)
  const openPicker = async () => {
    setModelPickerOpen(v => !v);
    if (models.length > 0) return;
    setModelsLoading(true);
    try {
      const { models: list } = await api.listModels();
      setModels(list);
    } catch {
      setModels([{ name: selectedModel }]);
    } finally {
      setModelsLoading(false);
    }
  };

  const handleSend = useCallback(() => {
    if ((!value.trim() && !imageB64) || isLoading) return;
    onSend(value.trim(), imageB64 ?? undefined);
    onChange('');
    // Clear image after send
    setImagePreviewUrl(null);
    setImageB64(null);
    if (imageRef.current) imageRef.current.value = '';
  }, [value, imageB64, isLoading, onSend, onChange]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); handleSend(); }
  };

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    toast(`Uploading ${file.name}…`, 'info');
    try {
      await api.uploadPdf(file);
      toast(`${file.name} ready for Q&A`, 'success');
      onUpload?.();
      // Refresh doc chips
      api.listDocuments().then(r => setDocs(r.documents)).catch(() => {});
    } catch {
      toast('Upload failed', 'error');
    }
    if (fileRef.current) fileRef.current.value = '';
  };

  const handleImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = reader.result as string;
      // Extract pure base64 (strip the data:image/*;base64, prefix)
      const b64 = dataUrl.split(',')[1];
      setImageB64(b64);
      setImagePreviewUrl(dataUrl);
    };
    reader.readAsDataURL(file);
  };

  const clearImage = () => {
    setImagePreviewUrl(null);
    setImageB64(null);
    if (imageRef.current) imageRef.current.value = '';
  };

  const handleDeleteDoc = async (filename: string) => {
    try {
      await api.deleteDocument(filename);
      setDocs(prev => prev.filter(d => d.filename !== filename));
    } catch {
      toast('Failed to remove document', 'error');
    }
  };

  // Load existing docs on mount
  useEffect(() => {
    api.listDocuments().then(r => setDocs(r.documents)).catch(() => {});
  }, []);

  // Short display name: strip ":latest" suffix
  const displayName = (name: string) => name.replace(/:latest$/, '');

  const canSend = (value.trim().length > 0 || !!imageB64) && !isLoading && !isTranscribing;

  return (
    <div className="shrink-0 px-4 pb-4 pt-2">
      {/* NEURANEST brand bar above input */}
      

      {/* Model picker row */}
      <div className="flex items-center gap-2 mb-2 px-1">
        <div ref={pickerRef} className="relative">
          <button
            onClick={openPicker}
            className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg
                       bg-card border border-border text-xs text-txtsecondary
                       hover:border-accent/50 hover:text-txtprimary hover:bg-card/80
                       transition-all duration-150 group"
          >
            <Bot size={12} className="text-accent shrink-0" />
            <span className="max-w-[140px] truncate font-medium">{displayName(selectedModel)}</span>
            <ChevronDown
              size={11}
              className={`text-txtmuted transition-transform duration-150 ${modelPickerOpen ? 'rotate-180' : ''}`}
            />
          </button>

          {/* Dropdown */}
          {modelPickerOpen && (
            <div className="absolute bottom-full left-0 mb-1.5 w-56 bg-card border border-border
                            rounded-xl shadow-card-hover overflow-hidden z-50 animate-fade-in">
              {/* Header */}
              <div className="px-3 py-2 border-b border-border">
                <p className="text-[11px] font-semibold text-txtsecondary uppercase tracking-wider">Ollama Models</p>
              </div>

              {/* List */}
              <div className="max-h-48 overflow-y-auto py-1">
                {modelsLoading ? (
                  <div className="flex items-center justify-center py-4 gap-2 text-xs text-txtmuted">
                    <span className="w-1.5 h-1.5 rounded-full bg-accent animate-pulse" />
                    Fetching models…
                  </div>
                ) : models.length === 0 ? (
                  <p className="text-xs text-txtmuted text-center py-4">No models found</p>
                ) : (
                  models.map(m => {
                    const active = m.name === selectedModel;
                    return (
                      <button
                        key={m.name}
                        onClick={() => { onModelChange(m.name); setModelPickerOpen(false); }}
                        className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-left
                                    transition-all duration-100
                                    ${active
                                      ? 'bg-accent/10 text-txtprimary'
                                      : 'text-txtsecondary hover:bg-void hover:text-txtprimary'}`}
                      >
                        <div className={`w-1.5 h-1.5 rounded-full shrink-0 ${active ? 'bg-accent shadow-accent-glow' : 'bg-border'}`} />
                        <span className="text-xs font-medium flex-1 truncate">{displayName(m.name)}</span>
                        {active && <Check size={12} className="text-accent shrink-0" />}
                      </button>
                    );
                  })
                )}
              </div>
            </div>
          )}
        </div>

        {/* Subtle separator */}
        <div className="h-3 w-px bg-border" />
        <p className="text-[11px] text-txtmuted">Running locally · private</p>
      </div>

      {/* Uploaded docs chips */}
      {docs.length > 0 && (
        <div className="flex flex-wrap gap-1.5 mb-2 px-1">
          {docs.map(doc => (
            <div
              key={doc.filename}
              className="group flex items-center gap-1.5 px-2.5 py-1 rounded-lg
                         bg-accent/10 border border-accent/25 text-xs text-accent
                         hover:bg-accent/15 transition-all duration-150"
            >
              <FileText size={11} className="shrink-0" />
              <span className="max-w-[160px] truncate font-medium">{doc.filename}</span>
              <span className="text-accent/50 text-[10px]">{doc.chunks}c</span>
              <button
                onClick={() => handleDeleteDoc(doc.filename)}
                className="ml-0.5 text-accent/50 hover:text-red-400 transition-colors rounded"
                title="Remove"
              >
                <X size={10} />
              </button>
            </div>
          ))}
        </div>
      )}

      {/* Image preview chip */}
      {imagePreviewUrl && (
        <div className="flex items-start gap-2 mb-2 px-1">
          <div className="relative group">
            <img
              src={imagePreviewUrl}
              alt="Attached"
              className="h-20 w-auto max-w-[160px] rounded-xl object-cover border border-border shadow-card"
            />
            <button
              onClick={clearImage}
              className="absolute -top-1.5 -right-1.5 w-5 h-5 rounded-full
                         bg-card border border-border text-txtmuted hover:text-red-400
                         flex items-center justify-center transition-colors"
              title="Remove image"
            >
              <X size={10} />
            </button>
          </div>
        </div>
      )}

      {/* Glass input row */}
      <div className="glass-input flex items-end gap-1 px-3 py-2.5">
        {/* PDF upload */}
        <button
          onClick={() => fileRef.current?.click()}
          className="p-2 rounded-lg text-txtmuted hover:text-accent hover:bg-accent/10 transition-all shrink-0 mb-0.5"
          title="Upload PDF"
          type="button"
        >
          <Paperclip size={16} />
        </button>
        <input ref={fileRef} type="file" accept=".pdf" className="hidden" onChange={handleFileChange} />

        {/* URL ingestion button */}
        <button
          onClick={() => setUrlDialogOpen(true)}
          className="p-2 rounded-lg text-txtmuted hover:text-blue-400 hover:bg-blue-500/10 transition-all shrink-0 mb-0.5"
          title="Ingest from URL"
          type="button"
        >
          <Globe size={16} />
        </button>

        {/* YouTube ingestion button */}
        <button
          onClick={() => setYoutubeDialogOpen(true)}
          className="p-2 rounded-lg text-txtmuted hover:text-red-400 hover:bg-red-500/10 transition-all shrink-0 mb-0.5"
          title="Ingest YouTube video"
          type="button"
        >
          <Youtube size={16} />
        </button>

        {/* Image upload */}
        <button
          onClick={() => imageRef.current?.click()}
          className={`p-2 rounded-lg transition-all shrink-0 mb-0.5
            ${imageB64
              ? 'text-emerald-400 bg-emerald-500/10 ring-1 ring-emerald-500/30'
              : 'text-txtmuted hover:text-emerald-400 hover:bg-emerald-500/10'}`}
          title="Attach image (PNG/JPG/WEBP)"
          type="button"
        >
          <ImageIcon size={16} />
        </button>
        <input
          ref={imageRef}
          type="file"
          accept="image/png,image/jpeg,image/webp,image/gif"
          className="hidden"
          onChange={handleImageChange}
        />

        {/* Textarea */}
        <textarea
          ref={textareaRef}
          className="flex-1 bg-transparent text-sm text-txtprimary placeholder-txtmuted resize-none
                     focus:outline-none leading-relaxed py-1 min-h-[28px] max-h-[160px]"
          rows={1}
          placeholder={
            isTranscribing ? 'Transcribing audio…'
            : isLoading    ? 'Waiting for response…'
            : `Message ${displayName(selectedModel)}…`
          }
          value={value}
          onChange={e => onChange(e.target.value)}
          onKeyDown={handleKeyDown}
          disabled={isLoading || isTranscribing}
        />

        {/* Mic */}
        <button
          onClick={onToggleRecording}
          disabled={isTranscribing || isLoading}
          title={isRecording ? 'Stop recording' : 'Voice input'}
          type="button"
          className={`p-2 rounded-lg transition-all shrink-0 mb-0.5 disabled:opacity-30
            ${isRecording
              ? 'bg-red-500/20 text-red-400 animate-pulse ring-1 ring-red-500/40'
              : 'text-txtmuted hover:text-accent hover:bg-accent/10'}`}
        >
          {isRecording ? <MicOff size={16} /> : <Mic size={16} />}
        </button>

        {/* Deep Research toggle */}
        <button
          onClick={onToggleResearch}
          disabled={isLoading}
          type="button"
          title={researchMode ? 'Deep Research ON (click to toggle off)' : 'Enable Deep Research'}
          className={`p-2 rounded-lg transition-all shrink-0 mb-0.5 disabled:opacity-30
            ${researchMode
              ? 'bg-violet-500/20 text-violet-400 ring-1 ring-violet-500/40 hover:bg-violet-500/30'
              : 'text-txtmuted hover:text-violet-400 hover:bg-violet-500/10'}`}
        >
          <Microscope size={16} />
        </button>

        {/* Send / Stop */}
        {isLoading ? (
          <button
            onClick={onStop}
            type="button"
            title="Stop generating"
            className="p-2 rounded-xl mb-0.5 transition-all duration-150 shrink-0
              bg-red-500/20 text-red-400 hover:bg-red-500/30 hover:text-red-300
              ring-1 ring-red-500/40 active:scale-95"
          >
            <Square size={15} fill="currentColor" />
          </button>
        ) : (
          <button
            onClick={handleSend}
            disabled={!canSend}
            type="button"
            title="Send"
            className={`p-2 rounded-xl mb-0.5 transition-all duration-150 shrink-0
              ${canSend
                ? 'bg-gradient-accent text-void shadow-accent-glow hover:opacity-90 active:scale-95'
                : 'bg-border/40 text-txtmuted cursor-not-allowed'}`}
          >
            <Send size={15} />
          </button>
        )}
      </div>

      {/* Ingestion dialogs */}
      <IngestionDialog
        isOpen={urlDialogOpen}
        type="url"
        onClose={() => setUrlDialogOpen(false)}
        onSuccess={() => {
          api.listDocuments().then(r => setDocs(r.documents)).catch(() => {});
        }}
      />
      <IngestionDialog
        isOpen={youtubeDialogOpen}
        type="youtube"
        onClose={() => setYoutubeDialogOpen(false)}
        onSuccess={() => {
          api.listDocuments().then(r => setDocs(r.documents)).catch(() => {});
        }}
      />
    </div>
  );
}
