"""
tool_registry.py — Plugin registry for all agent tools
────────────────────────────────────────────────────────
To add a new tool, define a sync function (query: str) -> str, wrap it in a
ToolDef, and add it to REGISTRY.  Nothing else needs to change.

Categories:
  "rag"  — local document search (ChromaDB)
  "web"  — live internet search
  "math" — safe arithmetic / math evaluation
  "code" — sandboxed Python execution
"""

from __future__ import annotations

import ast
import math
import re
import subprocess
import sys
import textwrap
import logging
from dataclasses import dataclass
from typing import Callable, Optional, AsyncGenerator, AsyncGenerator, Optional

logger = logging.getLogger(__name__)


# ── ToolDef ────────────────────────────────────────────────────────────────────

@dataclass
class ToolDef:
    name: str
    description: str                                          # shown verbatim in LLM system prompt
    fn: Callable[[str], str]                                  # sync (query: str) -> output_text
    category: str = "general"                                 # used for routing, source tagging, status messages
    async_fn: Optional[Callable[[str], AsyncGenerator[str, None]]] = None  # async generator for streaming results


# ── Tool: calculator ───────────────────────────────────────────────────────────

def _run_calculator(expression: str) -> str:
    """
    Safe math evaluator using an AST whitelist — no exec, no imports.

    Supports: arithmetic (+−*/÷×), ** (power), ^, sqrt, log, trig,
              factorial, gcd, ceil, floor, degrees, radians, pi, e, tau.
    """
    _SAFE_NAMES: dict[str, object] = {
        # constants
        "pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf,
        # builtins
        "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
        # math functions
        "sqrt":     math.sqrt,
        "cbrt":     getattr(math, "cbrt", lambda x: x ** (1 / 3)),
        "ceil":     math.ceil,
        "floor":    math.floor,
        "log":      math.log,
        "log2":     math.log2,
        "log10":    math.log10,
        "exp":      math.exp,
        "sin":      math.sin,
        "cos":      math.cos,
        "tan":      math.tan,
        "asin":     math.asin,
        "acos":     math.acos,
        "atan":     math.atan,
        "atan2":    math.atan2,
        "degrees":  math.degrees,
        "radians":  math.radians,
        "factorial": math.factorial,
        "gcd":      math.gcd,
        "pow":      math.pow,
        "hypot":    math.hypot,
    }

    # Only these AST node types are permitted
    _ALLOWED_NODES = (
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Constant,
        ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
        ast.Pow, ast.USub, ast.UAdd, ast.Name, ast.Load,
    )

    expression = expression.strip()

    # Normalise common variants
    expression = re.sub(r'\^', '**', expression)
    expression = expression.replace('×', '*').replace('÷', '/')

    # Strip trailing "= ?" hints like "2 + 2 = ?"
    expression = re.sub(r'\s*=\s*\??\s*$', '', expression)

    try:
        tree = ast.parse(expression, mode='eval')
    except SyntaxError as exc:
        return f"Calculator error: invalid expression — {exc}"

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            return f"Calculator error: disallowed operation '{type(node).__name__}'"
        if isinstance(node, ast.Name) and node.id not in _SAFE_NAMES:
            return f"Calculator error: unknown name '{node.id}'"
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in _SAFE_NAMES):
                return "Calculator error: disallowed function call"
            if node.keywords:
                return "Calculator error: keyword arguments not allowed"

    try:
        result = eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, _SAFE_NAMES)
        # Pretty-print: show int when the float is a whole number
        if isinstance(result, float) and result == int(result) and abs(result) < 1e15:
            return str(int(result))
        return str(result)
    except ZeroDivisionError:
        return "Calculator error: division by zero"
    except OverflowError:
        return "Calculator error: result too large"
    except Exception as exc:
        return f"Calculator error: {exc}"


# ── Tool: code_exec ────────────────────────────────────────────────────────────

# Dangerous patterns blocked before subprocess is spawned
_CODE_BLOCK_RE = re.compile(
    r'\b(import\s+os|import\s+subprocess|from\s+os\b|'
    r'import\s+shutil|import\s+socket|import\s+ctypes|'
    r'__import__|open\s*\(|eval\s*\(|exec\s*\(|compile\s*\(|'
    r'importlib|pathlib\.Path)\b',
    re.IGNORECASE,
)

_EXEC_TIMEOUT = 8  # seconds


def _run_code_exec(code: str) -> str:
    """
    Execute a Python snippet in a sandboxed subprocess.

    - Hard timeout: 8 seconds
    - Stripped environment: no credentials from parent process
    - stdout + stderr captured and truncated
    - Blocked: os, subprocess, socket, open(), eval(), exec(), ctypes
    """
    code = textwrap.dedent(code).strip()
    if not code:
        return "No code provided."

    if _CODE_BLOCK_RE.search(code):
        return (
            "Code execution blocked: the code contains restricted operations "
            "(os, subprocess, open, eval, exec, socket, etc.)."
        )

    # Minimal environment — avoids leaking env vars / secrets
    stripped_env = {"PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"}

    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=_EXEC_TIMEOUT,
            env=stripped_env,
        )
        parts: list[str] = []
        if proc.stdout.strip():
            parts.append(f"Output:\n{proc.stdout.strip()[:3000]}")
        if proc.stderr.strip():
            parts.append(f"Stderr:\n{proc.stderr.strip()[:1000]}")
        if not parts:
            parts.append("(no output)")
        if proc.returncode != 0:
            parts.append(f"Exit code: {proc.returncode}")
        return "\n\n".join(parts)

    except subprocess.TimeoutExpired:
        return f"Code execution timed out (> {_EXEC_TIMEOUT} seconds)."
    except Exception as exc:
        return f"Code execution failed: {exc}"


# ── Deferred wrappers for pdf_search / web_search ─────────────────────────────
# Imported lazily so tool_registry can be imported at module level without
# triggering ChromaDB / DDGS initialisation on startup.

def _pdf_wrapper(query: str) -> str:
    from .tools import _pdf_search
    return _pdf_search(query)


def _web_wrapper(query: str) -> str:
    from .tools import _web_search
    return _web_search(query)


async def _web_async_wrapper(query: str):
    """Async generator wrapper for streaming web search results."""
    from .tools import _web_search_async
    async for chunk in _web_search_async(query):
        yield chunk


def _summarize_wrapper(query: str) -> str:
    from .tools import summarize_document
    return summarize_document(filename_hint=query)


# ── REGISTRY ───────────────────────────────────────────────────────────────────
# Add new tools here — REGISTRY order determines the order shown in the LLM prompt.

REGISTRY: dict[str, ToolDef] = {
    "pdf_search": ToolDef(
        name="pdf_search",
        description=(
            "Search the user's uploaded PDF documents for specific information "
            "(CVs, resumes, reports, any uploaded file). "
            "Use for targeted questions like 'What are the skills?' or 'Where did they work?'."
        ),
        fn=_pdf_wrapper,
        category="rag",
    ),
    "summarize_document": ToolDef(
        name="summarize_document",
        description=(
            "Retrieve the FULL contents of an uploaded document for summarisation. "
            "Use this — NOT pdf_search — when the user asks to summarise, overview, "
            "or describe the entire document. "
            "Action Input: filename (optional) or empty string to get all documents."
        ),
        fn=_summarize_wrapper,
        category="rag",
    ),
    "web_search": ToolDef(
        name="web_search",
        description=(
            "Search the internet using SearXNG (aggregates Google, Bing, DuckDuckGo) "
            "for live/current information, news, recent events, prices, sports scores, "
            "and real-world facts. Handles typo correction and intent-based ranking."
        ),
        fn=_web_wrapper,
        async_fn=_web_async_wrapper,
        category="web",
    ),
    "calculator": ToolDef(
        name="calculator",
        description=(
            "Evaluate a math expression safely. "
            "Supports: +−×÷, ** (power), sqrt, log, sin/cos/tan, pi, e, etc. "
            "Input: the expression as a plain string, e.g. 'sqrt(144) + 2**8'."
        ),
        fn=_run_calculator,
        category="math",
    ),
    "code_exec": ToolDef(
        name="code_exec",
        description=(
            "Execute a Python code snippet and return its printed output. "
            "Useful for generating sequences, running algorithms, verifying logic. "
            "Input: valid Python code as a string. "
            "Restrictions: no file I/O, no network, no os/subprocess. "
            "Timeout: 8 seconds."
        ),
        fn=_run_code_exec,
        category="code",
    ),
}
