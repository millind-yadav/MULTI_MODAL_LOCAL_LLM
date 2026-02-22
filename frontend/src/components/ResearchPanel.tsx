// components/ResearchPanel.tsx — Live research step progress panel
import React from 'react';
import { CheckCircle2, Globe, FileText, RefreshCw, Loader2, PenLine, Brain } from 'lucide-react';
import type { ResearchStep } from '../types';

interface Props {
  steps: ResearchStep[];
  isResearching: boolean;
  defaultExpanded?: boolean;
}

function StepRow({ step, isLast, isResearching }: {
  step: ResearchStep;
  isLast: boolean;
  isResearching: boolean;
}) {
  const spinning = isLast && isResearching;

  if (step.step === 'plan') {
    const queriesPreview = (step.queries ?? []).slice(0, 3).map(q => `"${q}"`).join(', ');
    const extra = (step.queries?.length ?? 0) > 3
      ? ` +${step.queries!.length - 3} more`
      : '';
    return (
      <div className="flex items-start gap-2 py-1 text-sm">
        {spinning
          ? <Loader2 size={15} className="mt-0.5 shrink-0 text-violet-400 animate-spin" />
          : <Brain size={15} className="mt-0.5 shrink-0 text-violet-400" />
        }
        <span className="text-gray-300">
          Generated {step.queries?.length ?? 0} queries
          {queriesPreview ? <span className="text-gray-500">: {queriesPreview}{extra}</span> : ''}
        </span>
      </div>
    );
  }

  if (step.step === 'search') {
    const isPdf = step.source === 'pdf';
    return (
      <div className="flex items-start gap-2 py-1 text-sm">
        {isPdf
          ? <FileText size={15} className="mt-0.5 shrink-0 text-blue-400" />
          : <Globe size={15} className="mt-0.5 shrink-0 text-green-400" />
        }
        <span className="text-gray-300">
          <span className="text-gray-500">{isPdf ? 'Documents' : 'Web'}:</span>{' '}
          &ldquo;{step.query}&rdquo;
        </span>
      </div>
    );
  }

  if (step.step === 'round') {
    return (
      <div className="flex items-start gap-2 py-1 text-sm">
        {spinning
          ? <Loader2 size={15} className="mt-0.5 shrink-0 text-yellow-400 animate-spin" />
          : <RefreshCw size={15} className="mt-0.5 shrink-0 text-yellow-400" />
        }
        <span className="text-gray-300">
          Round {step.round} &mdash; deeper search
        </span>
      </div>
    );
  }

  if (step.step === 'evaluate') {
    if (step.needs_more) {
      return (
        <div className="flex items-start gap-2 py-1 text-sm">
          {spinning
            ? <Loader2 size={15} className="mt-0.5 shrink-0 text-yellow-400 animate-spin" />
            : <RefreshCw size={15} className="mt-0.5 shrink-0 text-yellow-400" />
          }
          <span className="text-gray-300">
            Need more info
            {step.reason ? <span className="text-gray-500"> — {step.reason}</span> : ''}
          </span>
        </div>
      );
    }
    return (
      <div className="flex items-start gap-2 py-1 text-sm">
        <CheckCircle2 size={15} className="mt-0.5 shrink-0 text-green-400" />
        <span className="text-gray-300">Sufficient information gathered</span>
      </div>
    );
  }

  if (step.step === 'synthesize') {
    return (
      <div className="flex items-start gap-2 py-1 text-sm">
        {spinning
          ? <Loader2 size={15} className="mt-0.5 shrink-0 text-violet-400 animate-spin" />
          : <PenLine size={15} className="mt-0.5 shrink-0 text-violet-400" />
        }
        <span className="text-gray-300">Writing research report…</span>
      </div>
    );
  }

  return null;
}

export function ResearchPanel({ steps, isResearching, defaultExpanded = true }: Props) {
  const [expanded, setExpanded] = React.useState(defaultExpanded);

  if (steps.length === 0 && !isResearching) return null;

  return (
    <div className="border border-white/10 rounded-lg overflow-hidden mb-3">
      <button
        onClick={() => setExpanded(v => !v)}
        className="w-full flex items-center justify-between px-3 py-2 bg-white/5 hover:bg-white/10 transition-colors text-xs font-medium text-gray-400"
      >
        <span>Research steps ({steps.length})</span>
        <span>{expanded ? '▲' : '▼'}</span>
      </button>

      {expanded && (
        <div className="px-3 py-2 space-y-0.5">
          {steps.map((step, i) => (
            <StepRow
              key={i}
              step={step}
              isLast={i === steps.length - 1}
              isResearching={isResearching}
            />
          ))}
          {isResearching && steps.length === 0 && (
            <div className="flex items-center gap-2 py-1 text-sm text-gray-400">
              <Loader2 size={15} className="animate-spin shrink-0" />
              <span>Starting research…</span>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
