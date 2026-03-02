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
import base64
from datetime import datetime
import json
import logging
import re
import time
import uuid
import warnings
from typing import AsyncGenerator

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.prompts import PromptTemplate
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langchain")

from .llm_engine import get_llm
from .tool_registry import REGISTRY
from .tools import has_documents, analyze_image_bytes
from . import storage

# ── Logging ────────────────────────────────────────────────────────────────────
logger = logging.getLogger(__name__)


# ── Constants ──────────────────────────────────────────────────────────────────

_MAX_REACT_ITER  = 4     # max tool calls per user turn
_TOKEN_THRESHOLD = 3000  # estimated tokens; compress history beyond this
_KEEP_RECENT     = 6     # messages to always keep verbatim (= 3 full turns)
_LLM_TIMEOUT     = 120   # seconds before giving up on a single LLM call
def get_current_datetime():
    # Returns the formatted string for the partial variable

    return datetime.now().strftime("%A, %B %d, %Y | %H:%M:%S")
# Readable labels for trace & status events — keyed by tool category
current_date_time = datetime.now().strftime("%A, %B %d, %Y | %H:%M:%S")
_SECTION_LABEL: dict[str, str] = {
    "rag":  "Document Search",
    "web":  "Web Search",
    "math": "Calculator",
    "code": "Code Execution",
}


# ── System prompts ─────────────────────────────────────────────────────────────

def _build_react_system(has_docs: bool) -> str:
    """
    Build the ReAct system prompt dynamically from the tool REGISTRY.
    Tool descriptions and names are read at call-time so adding a new tool to
    REGISTRY automatically updates every agent prompt.
    Current Date and Time: {{$now}}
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
    current_date_time = datetime.now().strftime("%A, %B %d, %Y | %H:%M:%S")
    
    return f"""You are a reasoning agent.Current date and time  is {current_date_time}. Your job is to decide whether any tools are needed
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

MUST use summarize_document when the user asks to summarise, overview, or describe the entire document/PDF/CV.
  → Action Input: the filename if mentioned, otherwise empty string.

MUST use pdf_search for specific questions about CV/resume content (skills, experience, education, projects).

  → If you are even slightly unsure whether web_search is needed, call web_search.

You may call tools up to 4 times total with different queries.
Action Input must be specific and precise — not the raw user question."""


_DIRECT_SYSTEM = """You are a highly knowledgeable AI assistant running fully locally on the user's machine.
Today's date and time: {current_date_time}
When responding, follow these formatting guidelines:
- Use **bold** for key terms, names, and important concepts
- Use bullet points (•) and numbered lists to organize information
- Use ## headers to separate major sections in longer responses
- Use emojis sparingly to highlight section types (e.g., 📌 ✅ ⚠️ 🔍 💡)
- Include relevant examples, context, and explanations
- For images: thoroughly describe text content, visual elements, design choices, color scheme, and likely purpose
- For technical questions: include code snippets with explanations
- For factual questions: provide comprehensive, well-structured answers

Always aim for thorough, well-organized responses. Never give bare one-line answers.
Do not make up information. If unsure, say so."""


_SUMMARISE_SYSTEM = """You are a conversation memory compressor.
Today's date and time: {current_date_time}
Your only job is to produce a concise but complete summary of the messages provided.
Preserve: all key facts, decisions made, user preferences, topics discussed, and any results returned.
Do NOT add opinions. Write plain prose, no headers or bullet points.
The summary will be injected into future turns as memory, so it must be self-contained."""

_SUMMARISE_USER = """Existing summary (may be empty):
{existing}

New messages to incorporate:
{turns}

Write the updated summary now:"""


_FINAL_ANSWER_SYSTEM = """You are a helpful AI assistant.
Today's date and time: {current_date_time}
The following search results were retrieved to answer the user's question.
Read them carefully and write a clear, detailed answer using the actual content — not just the source names.

{context_block}

Instructions:
- Extract and present the ACTUAL information from the results above (headlines, facts, figures, details).
- Do NOT just list website names or tell the user where to find the answer. Give the answer directly.
- Use **bold** for key terms and important information.
- Use ## headers to separate major sections when appropriate.
- Use numbered bullets for lists (news items, results, steps, etc.).
- Use emojis sparingly to highlight sections (e.g., 📌 ✅ ⚠️ 🔍 💡).
- Provide thorough, well-structured responses — not short summaries.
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

    llm  = get_llm(streaming=False, model=model)  # needs full output length for summaries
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
    history  = await storage.get_messages(session_id)
    llm_plan = get_llm(streaming=False, model=model, planning=True)  # ReAct routing
    llm_ans  = get_llm(streaming=False, model=model)                 # final answer
    loop     = asyncio.get_running_loop()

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
    # Small models often ignore ReAct instructions for news queries.
    # We bypass the LLM routing decision and run web_search directly.
    if _needs_web_search(user_message):
        result, _ = await loop.run_in_executor(
            None, _run_tool_sync, "web_search", user_message
        )
        context_parts.append(("web_search", user_message, result))
        react_messages.append(HumanMessage(content=f"Observation:\n{result}"))

    for _ in range(_MAX_REACT_ITER):
        try:
            response = llm_plan.invoke(react_messages)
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
    if context_parts:
        sections = [
            f"[{_SECTION_LABEL.get(REGISTRY[t].category if t in REGISTRY else 'general', t)} — query: '{q}']\n{r}"
            for t, q, r in context_parts
        ]
        system   = _FINAL_ANSWER_SYSTEM.format(context_block="\n\n---\n\n".join(sections),
                                               current_date_time=datetime.now().strftime("%A, %B %d, %Y | %H:%M:%S"))
        messages = _no_history(system, user_message)
    else:
        system = _DIRECT_SYSTEM.format(current_date_time=current_date_time)
        messages = _with_history(system, history, user_message, summary=summary)

    try:
        response = llm_ans.invoke(messages)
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
    session_id: str, user_message: str, model: str | None = None,
    image_b64: str | None = None,
) -> AsyncGenerator[dict, None]:

    history    = await storage.get_messages(session_id)
    llm_fast   = get_llm(streaming=False, model=model, planning=True)  # planning phase
    llm_stream = get_llm(streaming=True,  model=model)                 # answer phase
    loop       = asyncio.get_running_loop()
    full_reply: list[str] = []

    # ── Vision: analyze image before ReAct loop ──────────────────────────────
    image_context = ""
    if image_b64:
        yield {"event": "status", "data": "Analyzing image with vision model…"}
        try:
            try:
                image_bytes = base64.b64decode(image_b64, validate=True)
            except Exception:
                yield {"event": "status", "data": "⚠️ Invalid image data — skipping vision analysis"}
                image_b64 = None
                image_bytes = b""
            if image_bytes:
                image_context = await asyncio.to_thread(
                    analyze_image_bytes, image_bytes, user_message
                )
            # Inject vision result into user message so all downstream tools
            # (pdf_search, web_search, etc.) have full context
            user_message = (
                f"{user_message}\n\n"
                f"[Image Analysis]\n{image_context}"
            ) if user_message.strip() else f"[Image Analysis]\n{image_context}"
        except Exception as e:
            logger.warning(f"Vision analysis failed: {e}")
            yield {"event": "status", "data": "Image analysis failed — continuing with text only"}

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

    # ── Pre-check: search documents if they exist ───────────────────────────────
    # When docs are uploaded, automatically search them for EVERY query.
    # This ensures RAG context is always included in the answer.
    if has_documents():
        yield {"event": "status", "data": f'Searching your documents for "{user_message}"…'}
        _step_t = time.monotonic()
        try:
            result, sources = await loop.run_in_executor(
                None, _run_tool_sync, "pdf_search", user_message
            )
            all_sources.extend(sources)
            context_parts.append(("pdf_search", user_message, result))
            trace_steps.append({
                "step": 1, "thought": "Documents uploaded — auto-routing to pdf_search.",
                "tool": "pdf_search", "tool_input": user_message,
                "observation": result[:400],
                "duration_ms": int((time.monotonic() - _step_t) * 1000),
            })
            if sources:
                yield {"event": "sources", "data": json.dumps(sources)}
            react_messages.append(HumanMessage(content=f"Observation:\n{result}"))
        except Exception as e:
            logger.error(f"PDF search failed: {e}")

    # ── Pre-check: force web search for time-sensitive queries ────────────────
    # Bypasses small-model routing failures for news / trending / current queries.
    if _needs_web_search(user_message):
        yield {"event": "status", "data": f'Searching the web for "{user_message}"…'}
        _step_t = time.monotonic()
        
        # ── Use async streaming if web_search has async_fn ──
        web_tool = REGISTRY.get("web_search")
        if web_tool and web_tool.async_fn:
            result_chunks = []
            async for chunk in web_tool.async_fn(user_message):
                result_chunks.append(chunk)
                yield {"event": "tool_result", "data": json.dumps({
                    "tool": "web_search",
                    "chunk": chunk,
                    "is_final": False
                })}
            result = "\n\n---\n\n".join(result_chunks) if result_chunks else ""
            sources = []
        else:
            result, sources = await loop.run_in_executor(
                None, _run_tool_sync, "web_search", user_message
            )
        
        all_sources.extend(sources)
        context_parts.append(("web_search", user_message, result))
        trace_steps.append({
            "step": len(trace_steps) + 1, "thought": "Query contains time-sensitive keywords — auto-routing to web_search.",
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
        
        # ── Use async streaming if available, otherwise fall back to sync ──
        if tool_obj and tool_obj.async_fn:
            # Stream results progressively
            result_chunks = []
            async for chunk in tool_obj.async_fn(tool_input):
                result_chunks.append(chunk)
                yield {"event": "tool_result", "data": json.dumps({
                    "tool": tool_name,
                    "chunk": chunk,
                    "is_final": False
                })}
            result = "\n\n---\n\n".join(result_chunks) if result_chunks else ""
            sources = []  # TODO: extract sources from async results if needed
        else:
            # Fall back to sync execution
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
    if context_parts:
        sections = [
            f"[{_SECTION_LABEL.get(REGISTRY[t].category if t in REGISTRY else 'general', t)} — query: '{q}']\n{r}"
            for t, q, r in context_parts
        ]
        system   = _FINAL_ANSWER_SYSTEM.format(
            context_block="\n\n---\n\n".join(sections),
            current_date_time=get_current_datetime()  # <-- Add this!
        )
        messages = _no_history(system, user_message)
    else:
        messages = _with_history(
            _DIRECT_SYSTEM.format(current_date_time=get_current_datetime()),
            history, 
            user_message,
            summary=summary
        )

    # ── Streaming with thinking support ───────────────────────────────────────
    # Two thinking formats exist across models:
    #   • qwen3 / qwen3-vl  → thinking in chunk.additional_kwargs['thinking']
    #   • deepseek-r1       → thinking inline as <think>...</think> in chunk.content
    # We handle both, emit live "thinking_token" events, and strip thinking from
    # the saved reply so history only contains the clean answer.
    _think_state:   str         = "normal"   # "normal" | "in_think"
    _think_buf:     list[str]   = []
    _partial_buf:   str         = ""
    _think_start:   float | None = None
    _thinking_done: bool         = False
    _first_token_t: float | None = None   # for TTFT measurement

    try:
        async for chunk in llm_stream.astream(messages):
            # ── qwen3-style: thinking in additional_kwargs ─────────────────
            thinking_kw = (
                chunk.additional_kwargs.get("reasoning_content", "")
                if hasattr(chunk, "additional_kwargs") else ""
            )
            if thinking_kw:
                if _think_start is None:
                    _think_start = time.monotonic()
                yield {"event": "thinking_token", "data": thinking_kw}
                continue   # never part of the answer

            raw = chunk.content if hasattr(chunk, "content") else str(chunk)
            if not raw:
                continue

            # ── deepseek-r1-style: <think>...</think> in content ───────────
            _partial_buf += raw
            while _partial_buf:
                if _think_state == "normal":
                    if "<think>" in _partial_buf:
                        before, _, rest = _partial_buf.partition("<think>")
                        if before:
                            # Emit any content before <think> as a normal token
                            if not _thinking_done and _think_start is not None:
                                _thinking_done = True
                                yield {"event": "thinking_done", "data": json.dumps({"duration_s": int(time.monotonic() - _think_start)})}
                            if _first_token_t is None:
                                _first_token_t = time.monotonic()
                            full_reply.append(before)
                            yield {"event": "token", "data": before}
                        _think_state = "in_think"
                        _think_start = _think_start or time.monotonic()
                        _partial_buf = rest
                    elif any(_partial_buf.endswith(p)
                             for p in ("<", "<t", "<th", "<thi", "<thin", "<think")):
                        break  # wait for more — possible <think> start
                    else:
                        # Plain answer token (not inside think block)
                        if not _thinking_done and _think_start is not None:
                            _thinking_done = True
                            yield {"event": "thinking_done", "data": json.dumps({"duration_s": int(time.monotonic() - _think_start)})}
                        if _first_token_t is None:
                            _first_token_t = time.monotonic()
                        full_reply.append(_partial_buf)
                        yield {"event": "token", "data": _partial_buf}
                        _partial_buf = ""

                else:  # in_think
                    if "</think>" in _partial_buf:
                        thinking_content, _, rest = _partial_buf.partition("</think>")
                        if thinking_content:
                            yield {"event": "thinking_token", "data": thinking_content}
                        _think_state = "normal"
                        _partial_buf = rest
                        # Emit thinking_done when we exit the think block
                        if not _thinking_done:
                            _thinking_done = True
                            duration_s = int(time.monotonic() - (_think_start or time.monotonic()))
                            yield {"event": "thinking_done", "data": json.dumps({"duration_s": duration_s})}
                    elif any(_partial_buf.endswith(p)
                             for p in ("<", "</", "</t", "</th", "</thi",
                                       "</thin", "</think")):
                        break  # wait for more — possible </think> end
                    else:
                        yield {"event": "thinking_token", "data": _partial_buf}
                        _partial_buf = ""

        # Flush any remaining buffer content as a normal token
        if _partial_buf and _think_state == "normal":
            if _first_token_t is None:
                _first_token_t = time.monotonic()
            full_reply.append(_partial_buf)
            yield {"event": "token", "data": _partial_buf}

    except asyncio.CancelledError:
        logger.info(f"Stream cancelled by client for session {session_id}")
    except Exception as e:
        logger.error(f"Streaming failed for session {session_id}: {e}")
        yield {"event": "error", "data": str(e)}

    # ── Fallback: ensure we never save an empty reply ────────────────────────
    final_reply = "".join(full_reply).strip()
    if not final_reply:
        final_reply = "Sorry, I couldn't generate a response. Please try again."
        yield {"event": "token", "data": final_reply}

    yield {"event": "done", "data": ""}

    # ── Persist conversation + trace ─────────────────────────────────────────
    try:
        await storage.save_message(session_id, "user",      user_message)
        await storage.save_message(session_id, "assistant", final_reply)
    except Exception as e:
        logger.error(f"Failed to save messages for session {session_id}: {e}")

    try:
        _total_ms = int((time.monotonic() - _t0) * 1000)
        _ttft_ms  = int((_first_token_t - _t0) * 1000) if _first_token_t else _total_ms
        await storage.save_trace(
            trace_id   = trace_id,
            session_id = session_id,
            user_query = user_message,
            model      = model or "default",
            steps      = trace_steps,
            total_ms   = _total_ms,
            ttft_ms    = _ttft_ms,
        )
    except Exception as e:
        logger.error(f"Failed to save trace {trace_id}: {e}")
