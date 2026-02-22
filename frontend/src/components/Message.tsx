import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { vscDarkPlus } from 'react-syntax-highlighter/dist/esm/styles/prism';
import { Globe, FileText, Search, Loader2, Microscope, Copy } from 'lucide-react';
import type { Message, Source } from '../types';
import { useToast } from './Toast';

interface Props {
  message: Message;
  onViewInCanvas?: (content: string, sources: Source[], messageId: string) => void;
}

export default function MessageBubble({ message, onViewInCanvas }: Props) {
  
  const isUser    = message.role === 'user';
  const isLoading = message.id === '__loading__' || (message.role === 'assistant' && message.content === '' && !!message.status);
  const { toast } = useToast();
  const handleCopy = () => {
    navigator.clipboard.writeText(message.content);
    toast('Copied to clipboard', 'success');
  };


  // Pick the right icon for the current status
  const StatusIcon = () => {
    const s = message.status ?? '';
    if (s.includes('web'))       return <Globe size={11} className="shrink-0 text-accent animate-pulse" />;
    if (s.includes('document'))  return <Search size={11} className="shrink-0 text-accent animate-pulse" />;
    return <Loader2 size={11} className="shrink-0 text-accent animate-spin" />;
  };

  return (
    <div className={`flex gap-3 my-2 message-enter ${isUser ? 'flex-row-reverse' : 'flex-row'}`}>

      {/* Avatar */}
      <div className={`
        w-7 h-7 rounded-lg flex items-center justify-center shrink-0 mt-0.5 text-[11px] font-bold select-none
        ${isUser
          ? 'bg-gradient-user text-white shadow-purple-glow'
          : isLoading
            ? 'bg-gradient-accent text-void shadow-accent-glow animate-glow-pulse'
            : 'bg-gradient-accent text-void shadow-accent-glow'}
      `}>
        {isUser ? 'U' : 'AI'}
      </div>

      {/* Bubble */}
      <div className={`
        relative group max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-relaxed shadow-card
        ${isUser
          ? 'bg-gradient-user text-white rounded-tr-none'
          : 'bg-card border border-border text-txtprimary rounded-tl-none'}
      `}>
        {isLoading && !message.content ? (
          /* Pure loading state — no content yet */
          <div className="flex flex-col gap-2">
            {message.status ? (
              <div className="flex items-center gap-1.5 text-xs text-txtsecondary">
                <StatusIcon />
                <span>{message.status}</span>
              </div>
            ) : (
              <div className="dot-blink flex gap-1.5 items-center h-4">
                <span className="w-2 h-2 rounded-full bg-accent inline-block" />
                <span className="w-2 h-2 rounded-full bg-accent inline-block" />
                <span className="w-2 h-2 rounded-full bg-accent inline-block" />
              </div>
            )}
          </div>
        ) : isUser ? (
          <p className="whitespace-pre-wrap">{message.content}</p>
        ) : (
          <>
            {/* Status chip while still streaming content */}
            {message.status && (
              <div className="flex items-center gap-1.5 text-xs text-txtsecondary mb-2 pb-2 border-b border-border/30">
                <StatusIcon />
                <span>{message.status}</span>
              </div>
            )}

            {/* Message body */}
            <div className="prose-custom">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  code({ node, inline, className, children, ...props }: any) {
                    const match = /language-(\w+)/.exec(className || '');
                    return !inline && match ? (
                      <SyntaxHighlighter
                        style={vscDarkPlus as any}
                        language={match[1]}
                        PreTag="div"
                        className="!rounded-xl !my-3 !text-xs !bg-void"
                        {...props}
                      >
                        {String(children).replace(/\n$/, '')}
                      </SyntaxHighlighter>
                    ) : (
                      <code className="bg-void/80 text-accent px-1.5 py-0.5 rounded-md text-[11px] font-mono" {...props}>
                        {children}
                      </code>
                    );
                  },
                  p: ({ children }) => <p className="mb-2 last:mb-0 leading-relaxed">{children}</p>,
                  ul: ({ children }) => <ul className="list-disc list-inside mb-2 space-y-1">{children}</ul>,
                  ol: ({ children }) => <ol className="list-decimal list-inside mb-2 space-y-1">{children}</ol>,
                  li: ({ children }) => <li className="text-txtsecondary">{children}</li>,
                  blockquote: ({ children }) => (
                    <blockquote className="border-l-2 border-accent pl-3 italic text-txtsecondary my-2">{children}</blockquote>
                  ),
                  h1: ({ children }) => <h1 className="text-base font-bold mb-2 gradient-text">{children}</h1>,
                  h2: ({ children }) => <h2 className="text-sm font-semibold mb-2 text-accent">{children}</h2>,
                  h3: ({ children }) => <h3 className="text-sm font-medium mb-1 text-txtsecondary">{children}</h3>,
                  strong: ({ children }) => <strong className="font-semibold text-txtprimary">{children}</strong>,
                  a: ({ children, href }) => (
                    <a href={href} target="_blank" rel="noreferrer" className="text-accent underline underline-offset-2 hover:text-accent-hover">{children}</a>
                  ),
                  table: ({ children }) => (
                    <div className="overflow-x-auto my-3">
                      <table className="w-full text-xs border-collapse">{children}</table>
                    </div>
                  ),
                  th: ({ children }) => <th className="border border-border px-3 py-1.5 text-left font-semibold bg-void text-accent">{children}</th>,
                  td: ({ children }) => <td className="border border-border px-3 py-1.5 text-txtsecondary">{children}</td>,
                }}
              >
                {message.content}
              </ReactMarkdown>
            </div>

            {/* Sources panel */}
            {message.sources && message.sources.length > 0 && (
              <div className="mt-3 pt-2.5 border-t border-border/40">
                <p className="text-[10px] font-semibold text-txtmuted uppercase tracking-wider mb-2">Sources</p>
                <div className="flex flex-col gap-1.5">
                  {message.sources.map((s, i) =>
                    s.type === 'web' ? (
                      <a
                        key={i}
                        href={s.url}
                        target="_blank"
                        rel="noreferrer"
                        className="flex items-center gap-1.5 text-[11px] text-accent hover:text-accent-hover hover:underline truncate"
                      >
                        <Globe size={10} className="shrink-0" />
                        <span className="truncate">{s.url}</span>
                      </a>
                    ) : (
                      <div key={i} className="flex items-center gap-1.5 text-[11px] text-txtsecondary">
                        <FileText size={10} className="shrink-0" />
                        <span className="truncate">{s.title}</span>
                        {s.page && <span className="text-txtmuted shrink-0">· p.{s.page}</span>}
                      </div>
                    )
                  )}
                </div>
              </div>
            )}

            {/* View in Canvas button for research messages */}
            {message.is_research && onViewInCanvas && (
              <div className="mt-3 pt-2.5 border-t border-border/40">
                <button
                  onClick={() =>
                    onViewInCanvas(
                      message.content,
                      message.research_sources ?? [],
                      message.id,
                    )
                  }
                  className="flex items-center gap-1.5 text-xs text-violet-400
                             hover:text-violet-300 transition-colors"
                >
                  <Microscope size={12} />
                  <span>View in Canvas</span>
                </button>
              </div>
            )}
          </>
        )}

        {/* Copy button — appears on hover, only for assistant messages */}
        {!isUser && !isLoading && (
          <button
            onClick={handleCopy}
            title="Copy"
            className="absolute bottom-2 right-2 opacity-0 group-hover:opacity-100
                       p-1.5 rounded-lg bg-card border border-border
                       text-txtsecondary hover:text-txtprimary hover:border-accent/40
                       transition-all duration-150"
          >
            {<Copy size={13} />}
          </button>
        )}
      </div>
    </div>
  );
}
