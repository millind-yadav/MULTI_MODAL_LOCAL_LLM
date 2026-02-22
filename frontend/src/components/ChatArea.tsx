import React, { useState, useEffect, useRef } from 'react';
import type { Message, Source } from '../types';
import MessageBubble from './Message';
import { Zap, ArrowUpRight,ArrowDown } from 'lucide-react';

interface Props {
  messages: Message[];
  isLoading: boolean;
  onSuggestion: (text: string) => void;
  onViewInCanvas?: (content: string, sources: Source[], messageId: string) => void;
}

const HINTS = [
  { label: 'Explain quantum computing',  icon: '⚛️' },
  { label: 'Write a Python function',     icon: '🐍' },
  { label: 'Summarise my PDF',            icon: '📄' },
  { label: 'What is LangChain?',          icon: '🔗' },
];

export default function ChatArea({ messages, isLoading, onSuggestion, onViewInCanvas }: Props) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const [showScrollBtn, setShowScrollBtn] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);

  const handleScroll = () => {
  const el = containerRef.current;
  if (!el) return;
  const distFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
  setShowScrollBtn(distFromBottom > 100);
};

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);

  if (messages.length === 0 && !isLoading) {
    return (
      <main ref={containerRef} onScroll={handleScroll} className="flex-1 flex flex-col items-center justify-center px-6 text-center overflow-y-auto dot-bg bg-black relative">
        {/* Radial ambient glow */}
        <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
          <div className="w-96 h-96 bg-accent/5 rounded-full blur-3xl" />
        </div>

        <div className="relative z-10 flex flex-col items-center animate-fade-in">
          {/* Icon */}
          <div className="w-20 h-20 rounded-3xl bg-gradient-black flex items-center justify-center shadow-accent-glow-lg mb-6 animate-glow-pulse">
            <Zap size={36} className="text-void fill-void" />
          </div>

          <h2 className="text-3xl font-bold mb-2">
            <span className="gradient-text">Local AI</span>
          </h2>
          <p className="text-txtsecondary text-sm max-w-xs leading-relaxed mb-8">
            Powered by Llama 3.2 — fully private, no cloud, no tracking.
          </p>

          {/* Hint pills */}
          <div className="grid grid-cols-2 gap-2.5 w-full max-w-md">
            {HINTS.map(({ label, icon }) => (
              <button
                key={label}
                onClick={() => onSuggestion(label)}
                className="group flex items-center gap-2.5 bg-card border border-border rounded-xl p-3.5
                           text-left text-xs text-txtsecondary font-medium
                           hover:border-accent/40 hover:bg-card/80 hover:text-txtprimary hover:shadow-accent-glow
                           active:scale-[0.98] transition-all duration-150"
              >
                <span className="text-base leading-none">{icon}</span>
                <span className="flex-1">{label}</span>
                <ArrowUpRight size={12} className="opacity-0 group-hover:opacity-100 text-accent transition-opacity shrink-0" />
              </button>
            ))}
          </div>
        </div>
      </main>
    );
  }

  return (
    <main ref={containerRef} onScroll={handleScroll} className="flex-1 overflow-y-auto px-4 py-6 dot-bg bg-black relative">
      <div className="max-w-3xl mx-auto space-y-1">
        {messages.map(msg => (
          <MessageBubble key={msg.id} message={msg} onViewInCanvas={onViewInCanvas} />
        ))}
        <div ref={bottomRef} />
      </div>
      {showScrollBtn && (
  <button
    onClick={() => bottomRef.current?.scrollIntoView({ behavior: 'smooth' })}
    className="fixed bottom-24 right-6 z-10 p-2 rounded-full bg-accent text-void shadow-accent-glow"
  >
    <ArrowDown size={16} />
  </button>
)}
    </main>
  );
}
