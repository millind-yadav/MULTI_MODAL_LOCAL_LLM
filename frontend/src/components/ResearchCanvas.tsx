// components/ResearchCanvas.tsx — Sliding right-panel canvas for Deep Research reports
import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { X, ExternalLink, FileText, Clock, RefreshCw, Microscope } from 'lucide-react';
import type { Source, ResearchStep } from '../types';
import { ResearchPanel } from './ResearchPanel';

interface Props {
  isResearching: boolean;
  content:       string;
  sources:       Source[];
  steps:         ResearchStep[];
  duration?:     number;
  rounds?:       number;
  onClose:       () => void;
}

function SourceItem({ source, index }: { source: Source; index: number }) {
  const isPdf = source.type === 'pdf';
  return (
    <div className="flex items-start gap-2 py-1.5 border-b border-white/5 last:border-0">
      <span className="text-xs font-mono text-gray-500 mt-0.5 w-5 shrink-0">[{index + 1}]</span>
      {isPdf ? (
        <div className="flex items-start gap-1.5 min-w-0">
          <FileText size={13} className="mt-0.5 shrink-0 text-blue-400" />
          <div className="min-w-0">
            <span className="text-sm text-gray-300 break-words">{source.filename}</span>
            {source.page && (
              <span className="ml-1.5 text-xs text-gray-500">p.{source.page}</span>
            )}
            {source.snippet && (
              <p className="text-xs text-gray-500 mt-0.5 line-clamp-2">{source.snippet}</p>
            )}
          </div>
        </div>
      ) : (
        <div className="min-w-0">
          <a
            href={source.url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-sm text-violet-400 hover:text-violet-300 break-all inline-flex items-center gap-1"
          >
            {source.title || source.url}
            <ExternalLink size={11} className="shrink-0" />
          </a>
          {source.snippet && (
            <p className="text-xs text-gray-500 mt-0.5 line-clamp-2">{source.snippet}</p>
          )}
        </div>
      )}
    </div>
  );
}

export function ResearchCanvas({
  isResearching,
  content,
  sources,
  steps,
  duration,
  rounds,
  onClose,
}: Props) {
  const webSources = sources.filter(s => s.type !== 'pdf');
  const pdfSources = sources.filter(s => s.type === 'pdf');

  return (
    <div className="flex flex-col w-[45%] min-w-[380px] max-w-[680px] h-full border-l border-white/10 bg-gray-900/60 backdrop-blur-sm">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-white/10 bg-white/5 shrink-0">
        <div className="flex items-center gap-2">
          <Microscope size={16} className="text-violet-400" />
          <span className="font-semibold text-sm text-white">Deep Research</span>
        </div>
        <div className="flex items-center gap-3">
          {rounds !== undefined && (
            <div className="flex items-center gap-1 text-xs text-gray-400">
              <RefreshCw size={11} />
              <span>{rounds} {rounds === 1 ? 'round' : 'rounds'}</span>
            </div>
          )}
          {duration !== undefined && (
            <div className="flex items-center gap-1 text-xs text-gray-400">
              <Clock size={11} />
              <span>{duration < 60 ? `${Math.round(duration)}s` : `${Math.round(duration / 60)}m`}</span>
            </div>
          )}
          <button
            onClick={onClose}
            className="p-1 rounded hover:bg-white/10 text-gray-400 hover:text-white transition-colors"
            aria-label="Close canvas"
          >
            <X size={16} />
          </button>
        </div>
      </div>

      {/* Scrollable body */}
      <div className="flex-1 overflow-y-auto">
        {/* Research steps panel */}
        {(steps.length > 0 || isResearching) && (
          <div className="px-4 pt-4">
            <ResearchPanel steps={steps} isResearching={isResearching} />
          </div>
        )}

        {/* Report content */}
        {content ? (
          <div className="px-4 pt-2 pb-4">
            <article className="prose prose-invert prose-sm max-w-none
              prose-headings:text-white prose-headings:font-semibold
              prose-h2:text-base prose-h3:text-sm
              prose-p:text-gray-300 prose-p:leading-relaxed
              prose-a:text-violet-400 prose-a:no-underline hover:prose-a:underline
              prose-code:text-violet-300 prose-code:bg-white/5 prose-code:px-1 prose-code:rounded
              prose-blockquote:border-violet-500 prose-blockquote:text-gray-400
              prose-strong:text-white prose-li:text-gray-300">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {content}
              </ReactMarkdown>
            </article>
          </div>
        ) : isResearching && steps.length > 0 && (
          <div className="px-4 py-8 flex items-center justify-center text-sm text-gray-500">
            Generating report…
          </div>
        )}

        {/* Sources */}
        {sources.length > 0 && (
          <div className="px-4 pb-6">
            <div className="border border-white/10 rounded-lg overflow-hidden">
              <div className="px-3 py-2 bg-white/5 text-xs font-medium text-gray-400">
                Sources ({sources.length})
              </div>
              <div className="px-3 py-1 divide-y divide-white/5">
                {webSources.map((s, i) => (
                  <SourceItem key={i} source={s} index={i} />
                ))}
                {pdfSources.map((s, i) => (
                  <SourceItem key={webSources.length + i} source={s} index={webSources.length + i} />
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
