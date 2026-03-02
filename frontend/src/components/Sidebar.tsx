import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import type { Session } from '../types';
import { Plus, Trash2, MessageSquare, Activity, Download, FileText } from 'lucide-react';
import logoNeuranest from 'frontend/src/assets/logo-neuranest.png';
import * as api from '../api';
import { useToast } from './Toast';

interface Props {
  sessions: Session[];
  activeSessionId: string | null;
  onSelect: (id: string) => void;
  onNewChat: () => void;
  onDelete: (id: string) => void;
  onRename: (id: string, title: string) => void;
  isOpen: boolean;
  selectedModel: string;
  uploadCount: number;
}

function formatDate(iso: string) {
  const d = new Date(iso);
  const now = new Date();
  const diff = (now.getTime() - d.getTime()) / 1000;
  if (diff < 60)    return 'just now';
  if (diff < 3600)  return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return d.toLocaleDateString();
}
function groupSessions(sessions: Session[]) {
  const now = new Date();
  const today     = sessions.filter(s => (now.getTime() - new Date(s.created_at).getTime()) < 86400_000);
  const yesterday = sessions.filter(s => {
    const age = (now.getTime() - new Date(s.created_at).getTime()) / 86400_000;
    return age >= 1 && age < 2;
  });
  const older = sessions.filter(s => (now.getTime() - new Date(s.created_at).getTime()) >= 172800_000);
  return [
    { label: 'Today',     items: today },
    { label: 'Yesterday', items: yesterday },
    { label: 'Older',     items: older },
  ].filter(g => g.items.length > 0);
}

export default function Sidebar({ sessions, activeSessionId, onSelect, onNewChat, onDelete, onRename, selectedModel }: Props) {
  const displayModel = selectedModel.replace(/:latest$/, '');
  const navigate = useNavigate();
  const { toast } = useToast();
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editValue, setEditValue] = useState('');
  const [exporting, setExporting] = useState(false);

  const commitEdit = () => {
    if (editingId && editValue.trim()) onRename(editingId, editValue.trim());
    setEditingId(null);
  };

  const handleExport = async (format: 'markdown' | 'pdf') => {
    if (!activeSessionId) {
      toast('No active session to export', 'info');
      return;
    }

    setExporting(true);
    try {
      if (format === 'markdown') {
        await api.exportSessionMarkdown(activeSessionId);
        toast('Conversation exported as Markdown', 'success');
      } else {
        await api.exportSessionPdf(activeSessionId);
        toast('Conversation exported as PDF', 'success');
      }
    } catch (error) {
      toast(`Export failed: ${error instanceof Error ? error.message : 'Unknown error'}`, 'error');
    } finally {
      setExporting(false);
    }
  };
  return (
    <aside className="flex flex-col w-64 shrink-0 h-full bg-gradient-sidebar border-r border-border relative overflow-hidden">
      {/* Ambient glow */}
      <div className="absolute top-0 left-1/2 -translate-x-1/2 w-40 h-40 bg-accent/5 rounded-full blur-3xl pointer-events-none" />

      {/* Logo */}
      <div className="relative px-5 py-5 flex items-center gap-3">
        <div className="w-8 h-8 rounded-xl bg-white flex items-center justify-center animate-glow-pulse shrink-0 overflow-hidden">
          <img src="../src/assets/logo-circuit.png" alt="Neuranest" className="w-8 h-8 object-contain" />
        </div>
        <div>
          <p className="font-bold text-base tracking-tight gradient-text">NEURANEST</p>
          <p className="text-[10px] text-txtmuted leading-none">{displayModel} · Private</p>
        </div>
      </div>

      {/* Divider */}
      <div className="mx-4 h-px bg-gradient-to-r from-transparent via-border to-transparent mb-2" />

      {/* New Chat */}
      <div className="px-3 mb-2">
        <button
          onClick={onNewChat}
          className="w-full flex items-center justify-center gap-2 py-2.5 rounded-xl
                     bg-accent/10 border border-accent/25 text-accent text-sm font-semibold
                     hover:bg-accent/20 hover:border-accent/50 hover:shadow-accent-glow
                     active:scale-[0.98] transition-all duration-150"
        >
          <Plus size={14} strokeWidth={2.5} />
          New Chat
        </button>
      </div>

      {/* Session list */}
      <div className="flex-1 overflow-y-auto px-2 space-y-0.5 pb-4">
        {sessions.length === 0 ? (
          <div className="flex flex-col items-center justify-center py-12 px-4 text-center">
            <MessageSquare size={24} className="text-border mb-3" />
            <p className="text-txtsecondary text-xs font-medium">No chats yet</p>
            <p className="text-txtmuted text-[11px] mt-1">Start a new conversation</p>
          </div>
        ) : (
          groupSessions(sessions).map(group => (
            <div key={group.label}>
              <p className="px-3 pt-3 pb-1 text-[10px] font-semibold uppercase tracking-wider text-txtmuted">
                {group.label}
              </p>
              {group.items.map(session => {
                const isActive = session.id === activeSessionId;
                return (
                  <div
                    key={session.id}
                    onClick={() => onSelect(session.id)}
                    className={`group flex items-start gap-2.5 px-3 py-2.5 rounded-xl cursor-pointer
                                 transition-all duration-150 border
                                 ${isActive
                                   ? 'session-active border-accent/25'
                                   : 'border-transparent hover:bg-card hover:border-border'}`}
                  >
                    <MessageSquare
                      size={13}
                      className={`mt-0.5 shrink-0 transition-colors ${isActive ? 'text-accent' : 'text-txtmuted group-hover:text-txtsecondary'}`}
                    />
                    <div className="flex-1 min-w-0">
                      {editingId === session.id ? (
                        <input
                          autoFocus
                          value={editValue}
                          onChange={e => setEditValue(e.target.value)}
                          onBlur={commitEdit}
                          onKeyDown={e => { if (e.key === 'Enter') commitEdit(); if (e.key === 'Escape') setEditingId(null); }}
                          onClick={e => e.stopPropagation()}
                          className="bg-transparent border-b border-accent text-xs text-txtprimary outline-none w-full"
                        />
                      ) : (
                        <p onDoubleClick={e => { e.stopPropagation(); setEditingId(session.id); setEditValue(session.title); }}
                          className={`text-xs truncate font-medium ${isActive ? 'text-txtprimary' : 'text-txtsecondary group-hover:text-txtprimary'}`}>
                          {session.title}
                        </p>
                      )}
                      <p className="text-[10px] text-txtmuted mt-0.5">{formatDate(session.created_at)}</p>
                    </div>
                    <button
                      onClick={e => { e.stopPropagation(); onDelete(session.id); }}
                      className="opacity-0 group-hover:opacity-100 p-1 rounded-md text-txtmuted
                                 hover:bg-red-500/20 hover:text-red-400 transition-all duration-100 shrink-0"
                    >
                      <Trash2 size={11} />
                    </button>
                  </div>
                );
              })}
            </div>
          ))
        )}
      </div>

      {/* Footer */}
      <div className="px-4 py-3 border-t border-border/50 space-y-2">
        {activeSessionId && (
          <>
            <div className="flex gap-2">
              <button
                onClick={() => handleExport('markdown')}
                disabled={exporting}
                className="flex-1 flex items-center justify-center gap-1.5 px-2 py-2 rounded-lg text-txtsecondary text-xs
                           hover:bg-blue-500/10 hover:text-blue-400 hover:border-blue-500/25 border border-transparent
                           transition-all duration-150 disabled:opacity-50 disabled:cursor-not-allowed"
                title="Export as Markdown"
              >
                <FileText size={11} />
                <span className="hidden sm:inline">MD</span>
              </button>
              <button
                onClick={() => handleExport('pdf')}
                disabled={exporting}
                className="flex-1 flex items-center justify-center gap-1.5 px-2 py-2 rounded-lg text-txtsecondary text-xs
                           hover:bg-red-500/10 hover:text-red-400 hover:border-red-500/25 border border-transparent
                           transition-all duration-150 disabled:opacity-50 disabled:cursor-not-allowed"
                title="Export as PDF"
              >
                <Download size={11} />
                <span className="hidden sm:inline">PDF</span>
              </button>
            </div>
          </>
        )}
        <button
          onClick={() => navigate('/traces')}
          className="w-full flex items-center gap-2 px-3 py-2 rounded-xl text-txtsecondary text-xs
                     hover:bg-card hover:text-txtprimary border border-transparent hover:border-border
                     transition-all duration-150"
        >
          <Activity size={12} className="text-txtmuted" />
          Agent Traces
        </button>
        <div className="flex items-center gap-1.5">
          <span className="w-1.5 h-1.5 rounded-full bg-accent shadow-accent-glow animate-pulse" />
          <p className="text-[11px] text-txtmuted">100% Local &amp; Private</p>
        </div>
      </div>
    </aside>
  );
}
