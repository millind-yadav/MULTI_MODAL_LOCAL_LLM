import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism';
import { Globe, FileText, Search, Loader2, Microscope, Copy, ChevronDown, Brain, Check, Zap } from 'lucide-react';
import type { Message, Source } from '../types';
import { useToast } from './Toast';
import logoCircuit from '../assets/logo-circuit.png';
import logoNeuranest from '../assets/logo-neuranest.png';

interface Props {
  message: Message;
  onViewInCanvas?: (content: string, sources: Source[], messageId: string) => void;
}

// ── Tool Results block ──────────────────────────────────────────────────────
function ToolResultsBlock({ toolResults }: { toolResults: Record<string, string[]> }) {
  const [openTools, setOpenTools] = useState<Record<string, boolean>>({});

  const toggleTool = (toolName: string) => {
    setOpenTools(prev => ({ ...prev, [toolName]: !prev[toolName] }));
  };

  const toolNames = Object.keys(toolResults);
  if (toolNames.length === 0) return null;

  return (
    <div className="mb-3 space-y-2">
      {toolNames.map(toolName => {
        const chunks = toolResults[toolName] || [];
        const isOpen = openTools[toolName] ?? true;

        return (
          <div
            key={toolName}
            className="rounded-xl border border-emerald-400/20 bg-emerald-400/[0.06] overflow-hidden"
          >
            <button
              onClick={() => toggleTool(toolName)}
              className="w-full flex items-center gap-2 px-3 py-2 text-xs text-emerald-400 hover:text-emerald-200 transition-colors"
            >
              <Zap size={12} className="shrink-0 text-emerald-400/70" />
              <span className="flex-1 text-left font-medium capitalize">{toolName}</span>
              <span className="text-[10px] text-emerald-400/60 bg-emerald-400/10 px-1.5 py-0.5 rounded">
                {chunks.length} result{chunks.length !== 1 ? 's' : ''}
              </span>
              <ChevronDown
                size={12}
                className={`shrink-0 transition-transform duration-200 ${isOpen ? 'rotate-180' : ''}`}
              />
            </button>
            {isOpen && (
              <div className="px-3 pb-3 pt-2 border-t border-emerald-400/20">
                <div className="space-y-2">
                  {chunks.map((chunk, i) => (
                    <div
                      key={i}
                      className="text-[11px] leading-relaxed text-emerald-200 font-mono whitespace-pre-wrap max-h-48 overflow-y-auto
                                 bg-slate-900/50 rounded-lg p-2.5 border border-emerald-400/10"
                    >
                      {chunk}
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}

// ── Thinking block ───────────────────────────────────────────────────────────
function ThinkingBlock({ content, duration }: { content: string; duration?: number }) {
  const isStreaming = duration === undefined;
  const [open, setOpen] = useState(true);

  const label = isStreaming
    ? 'Thinking…'
    : duration && duration > 0
      ? `Thought for ${duration}s`
      : 'Thinking process';

  return (
    <div className="mb-3 rounded-xl border border-violet-400/20 bg-violet-400/[0.06] overflow-hidden">
      <button
        onClick={() => setOpen(o => !o)}
        className="w-full flex items-center gap-2 px-3 py-2 text-xs text-violet-400 hover:text-white transition-colors"
      >
        <Brain size={12} className={`shrink-0 text-violet-400/70 ${isStreaming ? 'animate-pulse' : ''}`} />
        <span className="flex-1 text-left font-medium">{label}</span>
        <ChevronDown size={12} className={`shrink-0 transition-transform duration-200 ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div className="px-3 pb-3 pt-0 border-t border-violet-400/20">
          <div className="mt-2 text-[11px] leading-relaxed text-violet-300 font-mono whitespace-pre-wrap max-h-64 overflow-y-auto">
            {content}
            {isStreaming && (
              <span className="inline-block w-1.5 h-3 bg-violet-400/60 ml-0.5 animate-pulse rounded-sm" />
            )}
          </div>
        </div>
      )}
    </div>
  );
}

// ── Copy button with check feedback ─────────────────────────────────────────
function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);
  const { toast } = useToast();

  const handleCopy = () => {
    navigator.clipboard.writeText(text);
    setCopied(true);
    toast('Copied to clipboard', 'success');
    setTimeout(() => setCopied(false), 2000);
  };

  return (
    <button
      onClick={handleCopy}
      title="Copy"
      className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg
                 bg-slate-800/80 border border-slate-700/60
                 text-slate-400 hover:text-white hover:border-violet-400/40
                 text-[11px] font-medium transition-all duration-150"
    >
      {copied ? (
        <>
          <Check size={11} className="text-emerald-400" />
          <span className="text-emerald-400">Copied</span>
        </>
      ) : (
        <>
          <Copy size={11} />
          <span>Copy</span>
        </>
      )}
    </button>
  );
}

export default function MessageBubble({ message, onViewInCanvas }: Props) {
  const isUser    = message.role === 'user';
  const isLoading = message.id === '__loading__' || (message.role === 'assistant' && message.content === '' && !!message.status);
  const { toast } = useToast();

  const handleCopy = () => {
    navigator.clipboard.writeText(message.content);
    toast('Copied to clipboard', 'success');
  };

  const StatusIcon = () => {
    const s = message.status ?? '';
    if (s.includes('web'))      return <Globe size={11} className="shrink-0 text-accent animate-pulse" />;
    if (s.includes('document')) return <Search size={11} className="shrink-0 text-accent animate-pulse" />;
    return <Loader2 size={11} className="shrink-0 text-accent animate-spin" />;
  };

  return (
    <div className={`flex gap-3 py-4 message-enter border-b border-slate-800/40 last:border-b-0 ${isUser ? 'flex-row-reverse' : 'flex-row'}`}>

      {/* Avatar */}
      <div className="w-7 h-7 flex items-center justify-center shrink-0 mt-1 select-none">
        {isUser ? (
          <div className="w-7 h-7 rounded-full bg-gradient-to-br from-violet-500 to-indigo-600 flex items-center justify-center text-white text-xs font-bold">
            U
          </div>
        ) : (
          <img
            src={logoCircuit}
            alt="Neuranest"
            className={`w-7 h-7 object-contain rounded-full transition-all duration-300 ${isLoading ? 'animate-spin-slow' : ''}`}
            style={{ mixBlendMode: 'screen' }}
          />
        )}
      </div>

      {/* Bubble */}
      <div className={`relative group flex flex-col gap-2 max-w-[82%]
        ${isUser
          ? 'items-end'
          : 'items-start w-full'}
      `}>
        {isLoading && !message.content ? (
          <div className="px-5 py-4 bg-slate-900/70 border border-slate-800 rounded-2xl flex flex-col gap-2">
            {message.thinking && (
              <ThinkingBlock content={message.thinking} duration={message.thinkingDuration} />
            )}
            {message.status && !message.thinking ? (
              <div className="flex items-center gap-1.5 text-xs text-txtsecondary">
                <StatusIcon />
                <span>{message.status}</span>
              </div>
            ) : !message.thinking ? (
              <div className="dot-blink flex gap-1.5 items-center h-4">
                <span className="w-2 h-2 rounded-full bg-accent inline-block" />
                <span className="w-2 h-2 rounded-full bg-accent inline-block" />
                <span className="w-2 h-2 rounded-full bg-accent inline-block" />
              </div>
            ) : null}
          </div>

        ) : isUser ? (
          /* ── User bubble ── */
          <div className="px-4 py-3 text-sm bg-gradient-to-br from-violet-600 to-indigo-700 text-white rounded-[1.25rem_1.25rem_0.25rem_1.25rem] shadow-lg shadow-violet-900/20">
            <div className="flex flex-col gap-2">
              {message.image_b64 && (
                <img
                  src={`data:${message.image_media_type ?? 'image/png'};base64,${message.image_b64}`}
                  alt="Attached"
                  className="max-h-48 max-w-[240px] rounded-xl object-cover border border-white/10 shadow"
                />
              )}
              {message.content && <p className="whitespace-pre-wrap leading-relaxed">{message.content}</p>}
            </div>
          </div>

        ) : (
          /* ── Assistant bubble ── */
          <div className="w-full flex flex-col gap-1">
            <div className="px-5 py-4 text-sm bg-slate-900/60 border border-slate-800/80 rounded-2xl">

              {/* Status chip */}
              {message.status && (
                <div className="flex items-center gap-1.5 text-xs text-txtsecondary mb-3 pb-2 border-b border-slate-700/30">
                  <StatusIcon />
                  <span>{message.status}</span>
                </div>
              )}

              {/* Thinking block */}
              {message.thinking && (
                <ThinkingBlock content={message.thinking} duration={message.thinkingDuration} />
              )}

              {/* Tool Results block */}
              {message.toolResults && Object.keys(message.toolResults).length > 0 && (
                <ToolResultsBlock toolResults={message.toolResults} />
              )}

              {/* ── Markdown content ── */}
              <div className="markdown-body">
                <ReactMarkdown
                  remarkPlugins={[remarkGfm]}
                  components={{
                    // Code blocks & inline code
                    code({ node, inline, className, children, ...props }: any) {
                      const match = /language-(\w+)/.exec(className || '');
                      return !inline && match ? (
                        <SyntaxHighlighter
                          style={vscDarkPlus as any}
                          language={match[1]}
                          PreTag="div"
                          className="!rounded-xl !my-3 !text-xs !bg-[#0d1117]"
                          {...props}
                        >
                          {String(children).replace(/\n$/, '')}
                        </SyntaxHighlighter>
                      ) : (
                        <code className="bg-slate-800/80 text-violet-300 px-1.5 py-0.5 rounded text-[11px] font-mono" {...props}>
                          {children}
                        </code>
                      );
                    },

                    // Paragraphs
                    p: ({ children }) => (
                      <p className="mb-3 last:mb-0 leading-7 text-slate-300">{children}</p>
                    ),

                    // ── Ordered list — fixes bare "1." "2." "3." issue ──
                    ol: ({ children }) => (
                      <ol className="list-decimal list-outside ml-5 mb-4 space-y-2 text-slate-300 marker:text-violet-400 marker:font-semibold">
                        {children}
                      </ol>
                    ),

                    // Unordered list
                    ul: ({ children }) => (
                      <ul className="list-disc list-outside ml-5 mb-4 space-y-1.5 text-slate-300 marker:text-violet-400">
                        {children}
                      </ul>
                    ),

                    // List items — consistent spacing
                    li: ({ children }) => (
                      <li className="pl-1.5 leading-7 text-slate-300">{children}</li>
                    ),

                    // Blockquote — styled callout for "Final Note" etc
                    blockquote: ({ children }) => (
                      <blockquote className="border-l-[3px] border-amber-400/60 bg-amber-400/[0.05] pl-4 py-2.5 my-4 rounded-r-xl text-slate-300 not-italic">
                        <div className="flex gap-2 items-start">
                          <span className="text-amber-400 text-base leading-none mt-0.5">⚠</span>
                          <div>{children}</div>
                        </div>
                      </blockquote>
                    ),

                    // Headings
                    h1: ({ children }) => (
                      <h1 className="text-xl font-bold mb-3 text-white mt-6 first:mt-0">{children}</h1>
                    ),
                    h2: ({ children }) => (
                      <h2 className="text-lg font-semibold mb-2 pb-1.5 text-white border-b border-slate-700/50 mt-5 first:mt-0">{children}</h2>
                    ),
                    h3: ({ children }) => (
                      <h3 className="text-base font-semibold mb-2 text-slate-100 mt-4 first:mt-0">{children}</h3>
                    ),

                    // Text formatting
                    strong: ({ children }) => (
                      <strong className="font-semibold text-white">{children}</strong>
                    ),
                    em: ({ children }) => (
                      <em className="text-slate-400 not-italic font-normal">{children}</em>
                    ),

                    // Links — blue, distinct from violet accent
                    a: ({ children, href }) => (
                      <a
                        href={href}
                        target="_blank"
                        rel="noreferrer"
                        className="text-blue-400 underline underline-offset-2 decoration-blue-400/30 hover:text-blue-300 hover:decoration-blue-300/60 transition-colors"
                      >
                        {children}
                      </a>
                    ),

                    // HR
                    hr: () => <hr className="border-slate-700/50 my-5" />,

                    // Tables
                    table: ({ children }) => (
                      <div className="overflow-x-auto my-4 rounded-xl border border-slate-700/50">
                        <table className="w-full text-sm">{children}</table>
                      </div>
                    ),
                    thead: ({ children }) => (
                      <thead className="bg-violet-600/20 border-b-2 border-violet-500/30">{children}</thead>
                    ),
                    th: ({ children }) => (
                      <th className="px-4 py-3 text-left text-violet-200 font-semibold text-xs uppercase tracking-wider">
                        {children}
                      </th>
                    ),
                    tbody: ({ children }) => (
                      <tbody className="divide-y divide-slate-800/60">{children}</tbody>
                    ),
                    tr: ({ children }) => (
                      <tr className="hover:bg-slate-800/30 transition-colors">{children}</tr>
                    ),
                    td: ({ children }) => (
                      <td className="px-4 py-2.5 text-slate-300 text-sm">{children}</td>
                    ),
                  }}
                >
                  {message.content}
                </ReactMarkdown>
              </div>

              {/* Sources panel */}
              {message.sources && message.sources.length > 0 && (
                <div className="mt-4 pt-3 border-t border-slate-700/40">
                  <p className="text-[10px] font-semibold text-slate-500 uppercase tracking-wider mb-2">Sources</p>
                  <div className="flex flex-col gap-1.5">
                    {message.sources.map((s, i) =>
                      s.type === 'web' ? (
                        <a key={i} href={s.url} target="_blank" rel="noreferrer"
                          className="flex items-center gap-1.5 text-[11px] text-blue-400 hover:text-blue-300 hover:underline truncate">
                          <Globe size={10} className="shrink-0" />
                          <span className="truncate">{s.url}</span>
                        </a>
                      ) : (
                        <div key={i} className="flex items-center gap-1.5 text-[11px] text-slate-400">
                          <FileText size={10} className="shrink-0" />
                          <span className="truncate">{s.title}</span>
                          {s.page && <span className="text-slate-500 shrink-0">· p.{s.page}</span>}
                        </div>
                      )
                    )}
                  </div>
                </div>
              )}

              {/* View in Canvas */}
              {message.is_research && onViewInCanvas && (
                <div className="mt-3 pt-2.5 border-t border-slate-700/40">
                  <button
                    onClick={() => onViewInCanvas(message.content, message.research_sources ?? [], message.id)}
                    className="flex items-center gap-1.5 text-xs text-violet-400 hover:text-violet-300 transition-colors"
                  >
                    <Microscope size={12} />
                    <span>View in Canvas</span>
                  </button>
                </div>
              )}
            </div>

            {/* ── Copy button — always visible below bubble, not overlapping ── */}
            <div className="flex justify-end px-1">
              <CopyButton text={message.content} />
            </div>
          </div>
        )}
      </div>
    </div>
  );
}