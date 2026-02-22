"""
agent.py — ReAct (Reasoning + Acting) agent
──────────────────────────────────────────────
Architecture:

  Phase 1 — Planning loop (non-streaming, fast)
  ─────────────────────────────────────────────
  The LLM is given _REACT_SYSTEM describing available tools.
  It outputs a Thought/Action/Input block or "Done".
  We parse the output, run the requested tool, feed "Observation: <result>"
  back to the LLM, and repeat up to _MAX_REACT_ITER times.

  Status events are emitted so the user sees each reasoning + tool step.

  Phase 2 — Streaming answer
  ──────────────────────────
  All tool observations are bundled into _FINAL_ANSWER_SYSTEM and
  a single streaming LLM call produces the final answer.
  If no tools were called, responds directly with conversation history.

Why this beats static routing:
  • LLM decides which tools to call based on its own reasoning
  • Can call pdf_search AND web_search in the same turn
  • Can issue multiple queries to the same tool with different phrasings
  • Reasoning is visible to the user via status events
"""

# ── Imports ────────────────────────────────────────────────────────────────────
import asyncio
import json
import re
import time
import uuid
import warnings
from typing import AsyncGenerator

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain")

from .llm_engine import get_llm
from .tool_registry import REGISTRY
from .tools import has_documents
from . import storage


# ── Constants ──────────────────────────────────────────────────────────────────

_MAX_REACT_ITER  = 4     # max tool calls per user turn
_TOKEN_THRESHOLD = 3000  # estimated tokens; compress history beyond this
_KEEP_RECENT     = 6     # messages to always keep verbatim (= 3 full turns)


# ── System prompts ─────────────────────────────────────────────────────────────

def _build_react_system(has_docs: bool) -> str:
    """
    Build the ReAct system prompt dynamically from the tool REGISTRY.
    Tool descriptions and names are read at call-time so adding a new tool to
    REGISTRY automatically updates every agent prompt.
    """
    docs_status = (
        """⚠️  IMPORTANT: The user HAS uploaded documents (CV, resume, PDF files) to the knowledge base.
   You MUST call pdf_search for ANY question about the user's background, CV, resume, skills,
   experience, education, projects, or documents. Do NOT say you don't have access — use the tool."""
        if has_docs else
        "NOTE: No documents have been uploaded yet. pdf_search will return nothing; use web_search or Done."
    )
    tool_lines = "\n".join(
        f"  {name:<12} — {t.description}" for name, t in REGISTRY.items()
    )
    return f"""You are a reasoning agent. Your job is to decide whether any tools are needed
to answer the user's question, then call them one at a time.

{docs_status}

⚠️  YOUR TRAINING DATA IS OUTDATED. You do NOT have access to current news, events, prices,
or anything that happened recently. For any such question you MUST call web_search — do NOT
answer from memory, as your information will be wrong or outdated.

Available tools:
{tool_lines}

━━━━━━━━━ RESPONSE FORMAT ━━━━━━━━━

If you need a tool, respond EXACTLY like this (nothing else):
Thought: <one sentence explaining why you need this tool>
Action: <tool_name>
Action Input: <specific input for the tool>

Replace <tool_name> with one of the names listed in Available tools above.

If you do NOT need any tool (general knowledge, simple factual answer you are certain of):
Thought: This question can be answered without tools.
Done

━━━━━━━━━ RULES ━━━━━━━━━

MUST use web_search for ANY of these — no exceptions:
  • news, trending topics, recent events, latest updates
  • current prices, stock values, cryptocurrency rates
  • recent product launches, releases, announcements
  • sports scores, election results, weather
  • anything with words like: "latest", "recent", "current", "today", "now", "trending", "top N"

MUST use calculator for: arithmetic, algebraic expressions, unit conversions, any math calculation.
  → Input must be a valid math expression, e.g. "sqrt(2 ** 10) + pi".

MUST use code_exec for: generating sequences/series, running algorithms, verifying code output.
  → Input must be Python code that prints its result.

MUST use pdf_search first when the user asks about their CV, resume, skills, experience, or any uploaded file.

  → If you are even slightly unsure whether web_search is needed, call web_search.

You may call tools up to 4 times total with different queries.
Action Input must be specific and precise — not the raw user question."""


_DIRECT_SYSTEM = """You are a helpful, accurate AI assistant running fully locally on the user's machine.
Answer the user's question directly and factually. Be concise. Do not make up information."""


_SUMMARISE_SYSTEM = """You are a conversation memory compressor.
Your only job is to produce a concise but complete summary of the messages provided.
Preserve: all key facts, decisions made, user preferences, topics discussed, and any results returned.
Do NOT add opinions. Write plain prose, no headers or bullet points.
The summary will be injected into future turns as memory, so it must be self-contained."""

_SUMMARISE_USER = """Existing summary (may be empty):
{existing}

New messages to incorporate:
{turns}

Write the updated summary now:"""


_FINAL_ANSWER_SYSTEM = """You are a helpful AI assistant. The following search results were retrieved to answer the user's question.
Read them carefully and write a clear, direct answer using the actual content — not just the source names.

{context_block}

Instructions:
- Extract and present the ACTUAL information from the results above (headlines, facts, figures, details).
- Do NOT just list website names or tell the user where to find the answer. Give the answer directly.
- Use numbered bullets for lists (news items, results, steps, etc.).
- After your answer, add a "Sources:" line listing the URLs as [1] url, [2] url, etc.
- If the results don't contain enough information to answer properly, say so and give what you can."""


# ── Context compression ────────────────────────────────────────────────────────────

def _count_tokens(history: list[dict]) -> int:
    """Rough token estimate: 1 token ≈ 4 chars (works well for English)."""
    return sum(len(m.get("content", "")) for m in history) // 4


async def _maybe_compress(
    session_id: str,
    history: list[dict],
    model: str | None,
) -> tuple[str | None, list[dict]]:
    """
    Decide whether to compress old history into a rolling summary.

    Returns:
      (summary_or_None, recent_messages)
      — If compression is not needed, returns (existing_summary, full_history).
      — If compression fires, returns (new_summary, history[-_KEEP_RECENT:]).

    The caller injects `summary` as a memory block in the system prompt so the
    LLM has full conversational context without paying the token cost of every
    past message verbatim.
    """
    existing_summary = await storage.get_context_summary(session_id)

    if _count_tokens(history) <= _TOKEN_THRESHOLD:
        # Still within budget — no compression needed
        return existing_summary, history

    # Split: old turns to compress, recent turns to keep verbatim
    old_turns  = history[:-_KEEP_RECENT] if len(history) > _KEEP_RECENT else []
    recent     = history[-_KEEP_RECENT:] if len(history) > _KEEP_RECENT else history

    if not old_turns:
        return existing_summary, recent

    # Serialise old turns for the summariser
    turns_text = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in old_turns
    )
    prompt = _SUMMARISE_USER.format(
        existing=existing_summary or "(none yet)",
        turns=turns_text,
    )

    llm  = get_llm(streaming=False, model=model)
    loop = asyncio.get_running_loop()

    def _summarise() -> str:
        resp = llm.invoke([
            SystemMessage(content=_SUMMARISE_SYSTEM),
            HumanMessage(content=prompt),
        ])
        return resp.content.strip()

    try:
        new_summary = await loop.run_in_executor(None, _summarise)
    except Exception:
        # Summarisation failed — fall back gracefully, don't crash the turn
        return existing_summary, recent

    await storage.save_context_summary(session_id, new_summary)
    return new_summary, recent


# ── Message builders ───────────────────────────────────────────────────────────

def _with_history(
    system: str,
    history: list[dict],
    user_message: str,
    summary: str | None = None,
) -> list:
    """
    Build message list including recent conversation history.
    If a rolling summary exists, it is appended to the system prompt so the
    LLM remembers compressed older context without paying full token cost.
    """
    if summary:
        system = system + f"\n\n[📝 Conversation memory — earlier context compressed for efficiency]\n{summary}"
    msgs: list = [SystemMessage(content=system)]
    for msg in history:
        if msg["role"] == "user":
            msgs.append(HumanMessage(content=msg["content"]))
        else:
            msgs.append(AIMessage(content=msg["content"]))
    msgs.append(HumanMessage(content=user_message))
    return msgs


def _no_history(system: str, user_message: str) -> list:
    """Build message list WITHOUT history — used for RAG to avoid context pollution."""
    return [SystemMessage(content=system), HumanMessage(content=user_message)]


# ── Tool runner ────────────────────────────────────────────────────────────────

# ── Query intent detector ─────────────────────────────────────────────────────

_WEB_TRIGGERS = re.compile(
    r'\b('
    # explicit recency words
    r'latest|recent|current|today|now|trending|top\s*\d+|'
    # news / events
    r'news|update|updates|announce|announced|release|released|'
    # finance / scores
    r'price|stock|market|score|result|weather|forecast|'
    # "what's happening / going on / going on in"
    r'happen|happening|going\s+on|'
    # situation / status / state
    r'situation|status\s+of|state\s+of|'
    # "what happened"
    r'what\s+happened|'
    # world events
    r'war|conflict|crisis|election|protest|strike|disaster|earthquake|flood|fire|'
    # phrasing patterns
    r'new\s+in|what.?s\s+new|tell\s+me\s+about\s+(?:the\s+)?(?:latest|recent|new|current)'
    r')\b',
    re.IGNORECASE,
)


def _needs_web_search(query: str) -> bool:
    """
    Programmatic check: does this query clearly need live web data?
    Called BEFORE the LLM ReAct loop to bypass unreliable small-model routing.
    Returns True → skip LLM routing, run web_search immediately.
    """
    return bool(_WEB_TRIGGERS.search(query))


def _run_tool_sync(tool_name: str, query: str) -> tuple[str, list[dict]]:
    """
    Dispatch to any registered tool by name.
    Returns (output_text, sources_list).
    """
    tool = REGISTRY.get(tool_name)
    if tool is None:
        return f"Unknown tool: {tool_name}", []

    try:
        output = tool.fn(query)
    except Exception as exc:
        return f"Tool {tool_name} failed: {exc}", []

    sources: list[dict] = []
    if tool.category == "web":
        for line in output.split("\n"):
            line = line.strip()
            if line.startswith("Source: http"):
                sources.append({"type": "web", "url": line.replace("Source: ", "").strip()})
    elif tool.category == "rag":
        for line in output.split("\n"):
            m = re.match(r'\[Source: (.+?) \| Page (.+?)', line)
            if m:
                sources.append({"type": "pdf", "title": m.group(1), "page": m.group(2)})
    return output, sources


# ── ReAct output parser ────────────────────────────────────────────────────────

# Built dynamically from REGISTRY so adding a new tool automatically works.
_ACTION_RE = re.compile(
    r"Action:\s*(" + "|".join(re.escape(k) for k in REGISTRY) + r")",
    re.IGNORECASE,
)


def _parse_react(text: str) -> dict:
    """
    Parse the LLM's ReAct output.

    Returns one of:
      {"type": "action", "tool": "<registered_tool_name>", "input": "<query>"}
      {"type": "done"}
    """
    if re.search(r"^\s*Done\s*$", text, re.MULTILINE | re.IGNORECASE):
        return {"type": "done"}

    action_m = _ACTION_RE.search(text)
    input_m  = re.search(r"Action Input:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)

    if action_m and input_m:
        return {
            "type":  "action",
            "tool":  action_m.group(1).lower().strip(),
            "input": input_m.group(1).strip().strip('"').strip("'"),
        }

    return {"type": "done"}


# ── Non-streaming chat ─────────────────────────────────────────────────────────

async def chat(session_id: str, user_message: str, model: str | None = None) -> str:
    history = await storage.get_messages(session_id)
    llm     = get_llm(streaming=False, model=model)
    loop    = asyncio.get_running_loop()

    # ── Context compression: summarise old turns if history is long ──────────────
    summary, history = await _maybe_compress(session_id, history, model)

    # ── ReAct planning loop ─────────────────────────────────────────────────
    react_sys = _build_react_system(has_documents())
    if summary:
        react_sys += f"\n\n[📝 Earlier conversation summary]\n{summary}"
    react_messages: list = [SystemMessage(content=react_sys)]
    for msg in history[-6:]:
        if msg["role"] == "user":
            react_messages.append(HumanMessage(content=msg["content"]))
        else:
            react_messages.append(AIMessage(content=msg["content"]))
    react_messages.append(HumanMessage(content=user_message))

    context_parts: list[tuple[str, str, str]] = []

    # ── Pre-check: force web search for time-sensitive queries ──────────────
    # llama3.2 (3B) often ignores ReAct instructions for news queries.
    # We bypass its routing decision and run web_search directly.
    if _needs_web_search(user_message) and not has_documents():
        result, _ = await loop.run_in_executor(
            None, _run_tool_sync, "web_search", user_message
        )
        context_parts.append(("web_search", user_message, result))
        react_messages.append(HumanMessage(content=f"Observation:\n{result}"))

    for _ in range(_MAX_REACT_ITER):
        try:
            response = llm.invoke(react_messages)
            output   = response.content.strip()
        except Exception:
            break

        react_messages.append(AIMessage(content=output))
        parsed = _parse_react(output)

        if parsed["type"] == "done":
            break

        result, _ = await loop.run_in_executor(None, _run_tool_sync, parsed["tool"], parsed["input"])
        context_parts.append((parsed["tool"], parsed["input"], result))
        react_messages.append(HumanMessage(content=f"Observation:\n{result}"))

    # ── Build final answer ─────────────────────────────────────────────────────
    _SECTION_LABEL = {
        "rag":  "Document Search",
        "web":  "Web Search",
        "math": "Calculator",
        "code": "Code Execution",
    }
    if context_parts:
        sections = [
            f"[{_SECTION_LABEL.get(REGISTRY[t].category if t in REGISTRY else 'general', t)} — query: '{q}']\n{r}"
            for t, q, r in context_parts
        ]
        system   = _FINAL_ANSWER_SYSTEM.format(context_block="\n\n---\n\n".join(sections))
        messages = _no_history(system, user_message)
    else:
        messages = _with_history(_DIRECT_SYSTEM, history, user_message, summary=summary)

    try:
        response = llm.invoke(messages)
        reply    = response.content.strip() if hasattr(response, "content") else str(response).strip()
        if not reply:
            reply = "Sorry, I couldn't generate a response."
    except Exception as e:
        reply = f"Sorry, I encountered an error: {str(e)}"

    await storage.save_message(session_id, "user",      user_message)
    await storage.save_message(session_id, "assistant", reply)
    return reply


# ── Streaming chat ─────────────────────────────────────────────────────────────

async def chat_stream(
    session_id: str, user_message: str, model: str | None = None
) -> AsyncGenerator[dict, None]:

    history    = await storage.get_messages(session_id)
    llm_fast   = get_llm(streaming=False, model=model)   # planning phase
    llm_stream = get_llm(streaming=True,  model=model)   # answer phase
    loop       = asyncio.get_event_loop()
    full_reply: list[str] = []

    # ── Trace recording ─────────────────────────────────────────────────────
    trace_id    = str(uuid.uuid4())
    _t0         = time.monotonic()
    trace_steps: list[dict] = []
    _step_num   = 0

    # ── Context compression ─────────────────────────────────────────────────────
    summary, history = await _maybe_compress(session_id, history, model)
    if summary and _count_tokens(history) > _TOKEN_THRESHOLD // 2:
        yield {"event": "status", "data": "🧠 Compressing conversation history…"}

    # ── Phase 1: ReAct planning ─────────────────────────────────────────────────
    react_sys = _build_react_system(has_documents())
    if summary:
        react_sys += f"\n\n[📝 Earlier conversation summary]\n{summary}"
    react_messages: list = [SystemMessage(content=react_sys)]
    for msg in history[-6:]:
        if msg["role"] == "user":
            react_messages.append(HumanMessage(content=msg["content"]))
        else:
            react_messages.append(AIMessage(content=msg["content"]))
    react_messages.append(HumanMessage(content=user_message))

    context_parts: list[tuple[str, str, str]] = []
    all_sources:   list[dict] = []

    # ── Pre-check: force web search for time-sensitive queries ────────────────
    # Bypasses small-model routing failures for news / trending / current queries.
    if _needs_web_search(user_message) and not has_documents():
        yield {"event": "status", "data": f'Searching the web for "{user_message}"…'}
        _step_t = time.monotonic()
        result, sources = await loop.run_in_executor(
            None, _run_tool_sync, "web_search", user_message
        )
        all_sources.extend(sources)
        context_parts.append(("web_search", user_message, result))
        trace_steps.append({
            "step": 1, "thought": "Query contains time-sensitive keywords — auto-routing to web_search.",
            "tool": "web_search", "tool_input": user_message,
            "observation": result[:400],
            "duration_ms": int((time.monotonic() - _step_t) * 1000),
        })
        if sources:
            yield {"event": "sources", "data": json.dumps(sources)}
        react_messages.append(HumanMessage(content=f"Observation:\n{result}"))

    for _ in range(_MAX_REACT_ITER):
        yield {"event": "status", "data": "Thinking…"}

        try:
            response = llm_fast.invoke(react_messages)
            output   = response.content.strip()
        except Exception as e:
            yield {"event": "error", "data": str(e)}
            return

        react_messages.append(AIMessage(content=output))
        parsed = _parse_react(output)

        if parsed["type"] == "done":
            break

        # ── Execute tool ───────────────────────────────────────────────────
        tool_name  = parsed["tool"]
        tool_input = parsed["input"]
        tool_obj   = REGISTRY.get(tool_name)
        category   = tool_obj.category if tool_obj else "general"

        _STATUS_MSG = {
            "web":  f'Searching the web for "{tool_input}"…',
            "rag":  f'Searching documents for "{tool_input}"…',
            "math": f'Calculating: {tool_input}…',
            "code": f'Executing code…',
        }
        yield {"event": "status", "data": _STATUS_MSG.get(category, f'Running {tool_name}…')}

        _step_t = time.monotonic()
        result, sources = await loop.run_in_executor(
            None, _run_tool_sync, tool_name, tool_input
        )
        _step_num += 1
        all_sources.extend(sources)
        context_parts.append((tool_name, tool_input, result))
        trace_steps.append({
            "step":        _step_num,
            "thought":     output,
            "tool":        tool_name,
            "tool_input":  tool_input,
            "observation": result[:400],
            "duration_ms": int((time.monotonic() - _step_t) * 1000),
        })

        if sources:
            yield {"event": "sources", "data": json.dumps(sources)}

        react_messages.append(HumanMessage(content=f"Observation:\n{result}"))

    # ── Phase 2: Stream final answer ───────────────────────────────────────────
    _SECTION_LABEL_S = {
        "rag":  "Document Search",
        "web":  "Web Search",
        "math": "Calculator",
        "code": "Code Execution",
    }
    if context_parts:
        sections = [
            f"[{_SECTION_LABEL_S.get(REGISTRY[t].category if t in REGISTRY else 'general', t)} — query: '{q}']\n{r}"
            for t, q, r in context_parts
        ]
        system   = _FINAL_ANSWER_SYSTEM.format(context_block="\n\n---\n\n".join(sections))
        messages = _no_history(system, user_message)
    else:
        messages = _with_history(_DIRECT_SYSTEM, history, user_message, summary=summary)

    try:
        async for chunk in llm_stream.astream(messages):
            token = chunk.content if hasattr(chunk, "content") else str(chunk)
            if token:
                full_reply.append(token)
                yield {"event": "token", "data": token}
    except Exception as e:
        yield {"event": "error", "data": str(e)}

    yield {"event": "done", "data": ""}
    await storage.save_message(session_id, "user",      user_message)
    await storage.save_message(session_id, "assistant", "".join(full_reply))
    # Persist the full ReAct trace for the observability dashboard
    await storage.save_trace(
        trace_id   = trace_id,
        session_id = session_id,
        user_query = user_message,
        model      = model or "default",
        steps      = trace_steps,
        total_ms   = int((time.monotonic() - _t0) * 1000),
    )
