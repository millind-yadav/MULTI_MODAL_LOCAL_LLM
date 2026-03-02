import React, { useEffect, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  Activity, ChevronDown, ChevronRight, ArrowLeft,
  Globe, FileText, Brain, Clock, Zap, AlertCircle,
} from 'lucide-react';
import * as api from '../api';
import type { Trace, TraceStep } from '../api';

// ── Helpers ───────────────────────────────────────────────────────────────────

function fmtMs(ms: number): string {
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function fmtDate(iso: string): string {
  const d = new Date(iso);
  const now = new Date();
  const diff = (now.getTime() - d.getTime()) / 1000;
  if (diff < 60)    return `${Math.floor(diff)}s ago`;
  if (diff < 3600)  return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

// ── Step card ─────────────────────────────────────────────────────────────────

function StepCard({ step }: { step: TraceStep }) {
  const [obsOpen, setObsOpen] = useState(false);
  const hasTool = !!step.tool;
  const isWeb   = step.tool?.includes('web');

  return (
    <div className="relative pl-8">
      {/* Timeline dot */}
      <div className={`absolute left-2.5 top-3 w-2.5 h-2.5 rounded-full border-2 shrink-0
                       ${hasTool
                         ? (isWeb ? 'bg-green-500/30 border-green-500' : 'bg-accent/30 border-accent')
                         : 'bg-border border-border'}`} />

      <div className="bg-card border border-border rounded-xl p-3.5 mb-2.5">
        {/* Thought */}
        <div className="flex items-start gap-2 mb-2">
          <Brain size={12} className="text-txtsecondary mt-0.5 shrink-0" />
          <p className="text-xs text-txtsecondary italic leading-relaxed">{step.thought}</p>
        </div>

        {/* Tool row */}
        {hasTool && (
          <div className="flex flex-wrap items-center gap-2 mb-2">
            <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-semibold
                              ${isWeb
                                ? 'bg-green-500/10 text-green-400 border border-green-500/20'
                                : 'bg-accent/10 text-accent border border-accent/20'}`}>
              {isWeb ? <Globe size={9} /> : <FileText size={9} />}
              {step.tool}
            </span>
            <span className="text-xs text-txtprimary font-mono bg-surface px-2 py-0.5 rounded border border-border truncate max-w-xs">
              {step.tool_input}
            </span>
          </div>
        )}

        {/* Observation */}
        {step.observation && (
          <div className="mt-1.5">
            <button
              onClick={() => setObsOpen(v => !v)}
              className="flex items-center gap-1 text-[10px] text-txtmuted hover:text-txtsecondary transition-colors"
            >
              {obsOpen ? <ChevronDown size={10} /> : <ChevronRight size={10} />}
              Observation {obsOpen ? '(collapse)' : '(expand)'}
            </button>
            {obsOpen && (
              <pre className="mt-1.5 text-[10px] text-txtsecondary bg-surface border border-border
                              rounded-lg p-2.5 whitespace-pre-wrap break-words leading-relaxed max-h-48 overflow-y-auto">
                {step.observation}
              </pre>
            )}
          </div>
        )}

        {/* Duration chip */}
        <div className="flex justify-end mt-1">
          <span className="text-[10px] text-txtmuted flex items-center gap-1">
            <Clock size={9} /> {fmtMs(step.duration_ms)}
          </span>
        </div>
      </div>
    </div>
  );
}

// ── Trace row (accordion) ─────────────────────────────────────────────────────

function TraceRow({ trace }: { trace: Trace }) {
  const [open, setOpen] = useState(false);
  const toolSteps = trace.steps.filter(s => s.tool !== null);

  return (
    <div className={`border rounded-xl transition-colors duration-150
                     ${open ? 'border-accent/30 bg-card/60' : 'border-border bg-card hover:border-border/80'}`}>
      {/* Header row */}
      <button
        onClick={() => setOpen(v => !v)}
        className="w-full flex items-center gap-3 px-4 py-3.5 text-left"
      >
        <div className={`w-6 h-6 rounded-lg flex items-center justify-center shrink-0 transition-colors
                         ${open ? 'bg-accent/15 text-accent' : 'bg-surface text-txtsecondary'}`}>
          {open ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
        </div>

        {/* Query */}
        <p className="flex-1 text-sm text-txtprimary truncate font-medium">{trace.user_query}</p>

        {/* Badges */}
        <div className="flex items-center gap-2 shrink-0">
          {/* Step count */}
          <span className="hidden sm:flex items-center gap-1 text-[10px] text-txtsecondary bg-surface
                           border border-border px-1.5 py-0.5 rounded-md">
            <Activity size={9} /> {trace.steps.length} step{trace.steps.length !== 1 ? 's' : ''}
          </span>
          {/* Tools used */}
          {toolSteps.length > 0 && (
            <span className="hidden sm:flex items-center gap-1 text-[10px] text-green-400
                             bg-green-500/10 border border-green-500/20 px-1.5 py-0.5 rounded-md">
              {toolSteps.length} tool call{toolSteps.length !== 1 ? 's' : ''}
            </span>
          )}
          {/* Model */}
          <span className="text-[10px] text-accent bg-accent/10 border border-accent/20 px-1.5 py-0.5 rounded-md">
            {trace.model.replace(/:latest$/, '')}
          </span>
          {/* TTFT */}
          <span className="text-[10px] text-txtmuted flex items-center gap-1" title="Time to first token">
            <Zap size={9} />{fmtMs(trace.ttft_ms ?? trace.total_ms)}
          </span>
          {/* Timestamp */}
          <span className="hidden md:block text-[10px] text-txtmuted">{fmtDate(trace.created_at)}</span>
        </div>
      </button>

      {/* Step timeline */}
      {open && (
        <div className="px-4 pb-4 border-t border-border/50 pt-3">
          {/* Timeline line */}
          <div className="relative border-l border-border/40 ml-2.5">
            {trace.steps.length === 0 ? (
              <p className="pl-6 text-xs text-txtmuted italic">No steps recorded — direct answer (no tools needed).</p>
            ) : (
              trace.steps.map((step, i) => <StepCard key={i} step={step} />)
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Main page ─────────────────────────────────────────────────────────────────

export default function TracesPage() {
  const navigate = useNavigate();
  const [traces, setTraces]   = useState<Trace[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState<string | null>(null);

  useEffect(() => {
    api.listTraces(100)
      .then(setTraces)
      .catch(e => setError(e.message))
      .finally(() => setLoading(false));
  }, []);

  return (
    <div className="flex flex-col h-screen bg-surface text-txtprimary overflow-hidden">
      {/* Header */}
      <header className="flex items-center gap-3 px-5 py-4 border-b border-border/60
                         bg-surface/80 backdrop-blur-sm shrink-0">
        <button
          onClick={() => navigate(-1)}
          className="p-1.5 rounded-lg text-txtsecondary hover:text-txtprimary hover:bg-card transition-colors"
        >
          <ArrowLeft size={16} />
        </button>

        <div className="flex items-center gap-2.5">
          <div className="w-7 h-7 rounded-xl bg-accent/10 border border-accent/25 flex items-center justify-center">
            <Activity size={13} className="text-accent" />
          </div>
          <div>
            <h1 className="text-sm font-bold text-txtprimary">Agent Traces</h1>
            <p className="text-[10px] text-txtmuted leading-none">ReAct decision log — every thought, tool call &amp; observation</p>
          </div>
        </div>

        <div className="ml-auto flex items-center gap-1.5">
          <Zap size={11} className="text-accent animate-pulse" />
          <span className="text-[10px] text-txtmuted">{traces.length} trace{traces.length !== 1 ? 's' : ''}</span>
        </div>
      </header>

      {/* Body */}
      <main className="flex-1 overflow-y-auto px-4 py-4">
        {loading && (
          <div className="flex items-center justify-center h-48 gap-2 text-txtsecondary text-sm">
            <div className="w-4 h-4 border-2 border-accent border-t-transparent rounded-full animate-spin" />
            Loading traces…
          </div>
        )}

        {error && !loading && (
          <div className="flex items-center gap-2 p-4 bg-red-500/10 border border-red-500/20 rounded-xl text-red-400 text-sm">
            <AlertCircle size={15} />
            {error}
          </div>
        )}

        {!loading && !error && traces.length === 0 && (
          <div className="flex flex-col items-center justify-center h-64 text-center">
            <div className="w-14 h-14 rounded-2xl bg-card border border-border flex items-center justify-center mb-4">
              <Activity size={22} className="text-border" />
            </div>
            <p className="text-txtsecondary font-medium text-sm">No traces yet</p>
            <p className="text-txtmuted text-xs mt-1 max-w-xs">
              Send a message in chat — each turn will be recorded here showing
              the agent's full reasoning chain.
            </p>
          </div>
        )}

        {!loading && !error && traces.length > 0 && (
          <div className="max-w-4xl mx-auto space-y-2">
            {traces.map(trace => <TraceRow key={trace.id} trace={trace} />)}
          </div>
        )}
      </main>
    </div>
  );
}
