"""
research.py — Deep Research Engine
────────────────────────────────────
Multi-step research loop:
  1. PLAN      — LLM generates targeted search queries
  2. SEARCH    — Web search + PDF search per query
  3. EVALUATE  — LLM decides if enough info gathered, or requests more queries
  4. SYNTHESIZE — LLM streams a structured, cited report
  5. DONE      — Save report + metadata to DB, emit research_done event

SSE events emitted:
  {"event": "research_step", "data": "{...}"}
  {"event": "token",         "data": "word "}
  {"event": "research_done", "data": "{...}"}
  {"event": "error",         "data": "message"}
"""

import asyncio
import json
import re
import time
from typing import AsyncGenerator

from langchain_core.messages import HumanMessage, SystemMessage

from .llm_engine import get_llm
from .tools import _web_search_searxng, _pdf_search
from . import storage


# ── Prompts ───────────────────────────────────────────────────────────────────

_PLAN_PROMPT = """\
You are a research assistant. Given the user's research question, generate {n} specific,
targeted search queries that together will gather comprehensive information.

Return ONLY a valid JSON array of query strings. No explanation, no markdown, just the array.
Example: ["query one", "query two", "query three"]

Research question: {question}"""

_EVALUATE_PROMPT = """\
You are a research evaluator.

Research question: {question}
Topics covered so far: {topics}

Decide: is there enough information to write a comprehensive, well-cited report?

If YES: respond with exactly: {{"enough": true}}
If NO:  respond with exactly: {{"enough": false, "queries": ["specific new query 1", "specific new query 2"]}}

Return ONLY the JSON object, nothing else."""

_SYNTHESIZE_PROMPT = """\
You are an expert research analyst. Write a comprehensive, well-structured research report.

Question: {question}

Gathered information:
{context}

REQUIREMENTS:
- Start with a 2-3 sentence executive summary
- Use ## headings for each major section (minimum 3 sections)
- Add inline citations like [1] [2] after facts that come from sources
- End with a ## Sources section listing: [N] Title — URL
- Be factual and specific, drawing from the gathered information
- Professional, clear tone

Available sources (use these for your ## Sources section):
{sources_list}"""


# ── Research Engine ───────────────────────────────────────────────────────────

class ResearchEngine:
    def __init__(self, max_rounds: int = 3, queries_per_round: int = 4):
        self.max_rounds = max_rounds
        self.queries_per_round = queries_per_round

    async def run(
        self,
        query: str,
        session_id: str,
        model: str | None = None,
    ) -> AsyncGenerator[dict, None]:
        start_time  = time.time()
        llm_fast    = get_llm(streaming=False, model=model)
        llm_stream  = get_llm(streaming=True,  model=model)
        loop        = asyncio.get_running_loop()

        all_results:  list[dict] = []   # accumulated search results
        all_queries:  list[str]  = []   # every query tried
        rounds_done               = 0

        # ── Step 1: PLAN ──────────────────────────────────────────────────────
        try:
            plan_resp = llm_fast.invoke([
                SystemMessage(content="You are a precise research planner. Return only valid JSON."),
                HumanMessage(content=_PLAN_PROMPT.format(
                    n=self.queries_per_round, question=query
                )),
            ])
            queries = _parse_json_list(plan_resp.content)
            if not queries:
                queries = [query]
        except Exception as e:
            yield {"event": "error", "data": f"Planning failed: {e}"}
            return

        yield {"event": "research_step", "data": json.dumps({
            "step": "plan", "queries": queries
        })}

        # ── Steps 2 & 3: SEARCH + EVALUATE LOOP ──────────────────────────────
        current_queries = queries
        for round_num in range(1, self.max_rounds + 1):
            rounds_done = round_num

            if round_num > 1:
                yield {"event": "research_step", "data": json.dumps({
                    "step": "round", "round": round_num
                })}

            for q in current_queries:
                all_queries.append(q)

                # Web search
                yield {"event": "research_step", "data": json.dumps({
                    "step": "search", "query": q, "source": "web"
                })}
                try:
                    web_text = await loop.run_in_executor(None, _web_search_searxng, q)
                    web_results = _parse_web_results(web_text, q)
                    all_results.extend(web_results)
                except Exception:
                    pass

                # PDF search — only emit step if documents are actually found
                try:
                    pdf_text = await loop.run_in_executor(None, _pdf_search, q)
                    if "No documents found" not in pdf_text:
                        yield {"event": "research_step", "data": json.dumps({
                            "step": "search", "query": q, "source": "pdf"
                        })}
                        pdf_results = _parse_pdf_results(pdf_text, q)
                        all_results.extend(pdf_results)
                except Exception:
                    pass

            # Evaluate (not on final round)
            if round_num < self.max_rounds:
                topics = "; ".join(r["query"] for r in all_results[-12:])
                try:
                    eval_resp = llm_fast.invoke([
                        SystemMessage(content="You are a research evaluator. Return only valid JSON."),
                        HumanMessage(content=_EVALUATE_PROMPT.format(
                            question=query, topics=topics
                        )),
                    ])
                    eval_data   = _parse_json_obj(eval_resp.content)
                    enough      = eval_data.get("enough", True)
                    new_queries = eval_data.get("queries", [])
                except Exception:
                    enough      = True
                    new_queries = []

                yield {"event": "research_step", "data": json.dumps({
                    "step":      "evaluate",
                    "needs_more": not enough,
                    "reason":    "Gathering more information" if not enough else "Sufficient information gathered",
                })}

                if enough or not new_queries:
                    break
                current_queries = new_queries[:2]
            else:
                yield {"event": "research_step", "data": json.dumps({
                    "step":      "evaluate",
                    "needs_more": False,
                    "reason":    "Maximum research rounds reached",
                })}

        # ── Step 4: SYNTHESIZE ────────────────────────────────────────────────
        yield {"event": "research_step", "data": json.dumps({"step": "synthesize"})}

        sources       = _deduplicate_sources(all_results)
        serial_sources = _to_serializable_sources(sources)

        context_parts = []
        for i, src in enumerate(sources, 1):
            label = src.get("title") or src.get("filename", "Source")
            ref   = src.get("url") or src.get("filename", "")
            context_parts.append(
                f"[{i}] {label} — {ref}\n{src['text'][:800]}"
            )
        context = "\n\n---\n\n".join(context_parts)

        sources_list = "\n".join(
            f"[{i}] {s.get('title', s.get('filename', 'Source'))} — "
            f"{s.get('url', s.get('filename', ''))}"
            for i, s in enumerate(sources, 1)
        )

        synth_messages = [
            SystemMessage(content="You are an expert research analyst who writes "
                                  "comprehensive, well-cited research reports."),
            HumanMessage(content=_SYNTHESIZE_PROMPT.format(
                question=query,
                context=context if context else "No sources found.",
                sources_list=sources_list if sources_list else "No sources available.",
            )),
        ]

        full_report_parts: list[str] = []
        try:
            async for chunk in llm_stream.astream(synth_messages):
                token = chunk.content if hasattr(chunk, "content") else str(chunk)
                if token:
                    full_report_parts.append(token)
                    yield {"event": "token", "data": token}
        except Exception as e:
            yield {"event": "error", "data": f"Synthesis failed: {e}"}
            return

        full_report = "".join(full_report_parts)
        duration    = round(time.time() - start_time, 1)

        # ── Step 5: SAVE + DONE ───────────────────────────────────────────────
        saved_msg = await storage.save_message(
            session_id, "assistant", full_report, is_research=True
        )
        await storage.save_research_report(
            session_id  = session_id,
            message_id  = saved_msg["id"],
            queries_used= all_queries,
            sources     = serial_sources,
            rounds      = rounds_done,
            duration_s  = duration,
        )

        yield {"event": "research_done", "data": json.dumps({
            "sources":     serial_sources,
            "queries_used": all_queries,
            "rounds":      rounds_done,
            "duration_s":  duration,
            "message_id":  saved_msg["id"],
        })}


# ── JSON parsing helpers ──────────────────────────────────────────────────────

def _parse_json_list(text: str) -> list[str]:
    m = re.search(r'\[.*?\]', text, re.DOTALL)
    if m:
        try:
            result = json.loads(m.group())
            if isinstance(result, list):
                return [str(x) for x in result if x]
        except Exception:
            pass
    # Fallback: extract quoted strings
    return re.findall(r'"([^"]{5,})"', text)[:6]


def _parse_json_obj(text: str) -> dict:
    m = re.search(r'\{.*?\}', text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass
    return {}


# ── Result parsers ───────────────────────────────────────────────────────────

def _parse_web_results(text: str, query: str) -> list[dict]:
    results = []
    for block in text.split("---"):
        if not block.strip():
            continue
        url_m   = re.search(r'Source:\s*(https?://\S+)', block)
        title_m = re.search(r'\*\*(.+?)\*\*', block)
        url     = url_m.group(1).strip()   if url_m   else ""
        title   = title_m.group(1).strip() if title_m else "Web Result"
        body    = re.sub(r'\*\*.+?\*\*', '', block)
        body    = re.sub(r'Source:\s*https?://\S+', '', body).strip()
        if body:
            results.append({
                "type": "web", "query": query,
                "title": title, "url": url, "text": body[:1000],
            })
    return results


def _parse_pdf_results(text: str, query: str) -> list[dict]:
    results = []
    for block in text.split("---"):
        if not block.strip():
            continue
        m        = re.match(r'\[Source:\s*(.+?)\s*\|\s*Page\s*(.+?)\]', block.strip())
        filename = m.group(1).strip() if m else "Document"
        page     = m.group(2).strip() if m else "?"
        body     = re.sub(r'\[Source:.*?\]', '', block).strip()
        if body:
            results.append({
                "type": "pdf", "query": query,
                "filename": filename, "page": page, "text": body[:1000],
            })
    return results


def _deduplicate_sources(results: list[dict]) -> list[dict]:
    seen: set[str] = set()
    out:  list[dict] = []
    for r in results:
        key = r.get("url") or f"{r.get('filename')}:{r.get('page')}"
        if key and key not in seen:
            seen.add(key)
            out.append(r)
    return out


def _to_serializable_sources(sources: list[dict]) -> list[dict]:
    """Strip internal fields (text, query) before emitting to frontend."""
    out = []
    for s in sources:
        if s["type"] == "web":
            snippet = (s.get("text") or s.get("snippet", ""))[:200] or None
            out.append({
                "type":    "web",
                "url":     s.get("url", ""),
                "title":   s.get("title", ""),
                "snippet": snippet,
            })
        else:
            snippet = (s.get("text") or "")[:200] or None
            out.append({
                "type":     "pdf",
                "filename": s.get("filename", ""),
                "page":     s.get("page", "?"),
                "snippet":  snippet,
            })
    return out
