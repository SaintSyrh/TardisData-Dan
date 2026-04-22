"""
agent.py — Claude Data Analysis Assistant for TardisData

A conversational agent with tool use. It can:
  - Execute Python code against the BTC dataset
  - Generate and save HTML visualisations
  - List files and read outputs

Usage:
    python agent.py
    python agent.py --model claude-opus-4-6   (override model)
    python agent.py --no-exec                 (propose code only, no auto-run)

Requires:
    ANTHROPIC_API_KEY in environment or .env file
    pip install anthropic plotly
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from typing import Any

# ── Load .env ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent


def _load_env() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_env()

try:
    import anthropic
except ImportError:
    sys.exit("Missing dependency: pip install anthropic")


# ── Execution context ─────────────────────────────────────────────────────────

_EXEC_GLOBALS: dict[str, Any] = {}


def _bootstrap_exec_globals() -> None:
    """Pre-import common libs so agent code doesn't have to."""
    import importlib

    for mod in ["numpy as np", "pandas as pd", "matplotlib", "matplotlib.pyplot as plt"]:
        try:
            if " as " in mod:
                name, alias = mod.split(" as ")
                _EXEC_GLOBALS[alias.strip()] = importlib.import_module(name.strip())
            else:
                _EXEC_GLOBALS[mod] = importlib.import_module(mod)
        except ImportError:
            pass

    # Make project imports available
    sys.path.insert(0, str(ROOT))
    try:
        from config import DATA_CSV, FEE_BPS, LEVERAGE, WARMUP, TIMEOUT_7D, ALL_TFS, OUTPUT_DIR

        _EXEC_GLOBALS.update(
            {
                "DATA_CSV": DATA_CSV,
                "FEE_BPS": FEE_BPS,
                "LEVERAGE": LEVERAGE,
                "WARMUP": WARMUP,
                "TIMEOUT_7D": TIMEOUT_7D,
                "ALL_TFS": ALL_TFS,
                "OUTPUT_DIR": OUTPUT_DIR,
                "ROOT": ROOT,
            }
        )
    except ImportError:
        pass

    # Convenience: charts dir
    charts_dir = ROOT / "charts"
    charts_dir.mkdir(exist_ok=True)
    _EXEC_GLOBALS["CHARTS_DIR"] = charts_dir


_bootstrap_exec_globals()


# ── Tool implementations ───────────────────────────────────────────────────────


def tool_run_python(code: str) -> dict:
    """Execute Python code in the shared analysis context. Returns stdout + error."""
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    error = None
    try:
        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(compile(code, "<agent>", "exec"), _EXEC_GLOBALS)  # noqa: S102
    except Exception:
        error = traceback.format_exc()
    out = stdout_buf.getvalue()
    err = stderr_buf.getvalue()
    return {
        "stdout": out[:4000] if out else "",
        "stderr": err[:1000] if err else "",
        "error": error[:2000] if error else None,
    }


def tool_save_html(filename: str, html: str) -> dict:
    """Save an HTML string to charts/<filename>. Returns the saved path."""
    charts_dir = ROOT / "charts"
    charts_dir.mkdir(exist_ok=True)
    # Sanitise filename
    safe = Path(filename).name
    if not safe.endswith(".html"):
        safe += ".html"
    dest = charts_dir / safe
    dest.write_text(html, encoding="utf-8")
    return {"saved_to": str(dest)}


def tool_list_files(directory: str = ".") -> dict:
    """List files in a directory (relative to repo root, max depth 1)."""
    target = (ROOT / directory).resolve()
    if not target.is_dir():
        return {"error": f"Not a directory: {directory}"}
    entries = []
    try:
        for p in sorted(target.iterdir()):
            entries.append(
                {
                    "name": p.name,
                    "type": "dir" if p.is_dir() else "file",
                    "size": p.stat().st_size if p.is_file() else None,
                }
            )
    except PermissionError as e:
        return {"error": str(e)}
    return {"directory": str(target.relative_to(ROOT)), "entries": entries}


def tool_read_file(path: str, max_lines: int = 100) -> dict:
    """Read the first N lines of a text file."""
    target = (ROOT / path).resolve()
    if not target.is_file():
        return {"error": f"File not found: {path}"}
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        return {"path": path, "lines": lines[:max_lines], "total_lines": len(lines)}
    except Exception as e:
        return {"error": str(e)}


# ── Tool definitions (Anthropic format) ───────────────────────────────────────

TOOLS = [
    {
        "name": "run_python",
        "description": (
            "Execute Python code in the shared analysis context. "
            "Variables persist across calls (DataFrame `df`, numpy `np`, pandas `pd`, etc.). "
            "Use print() to surface results. Matplotlib figures are NOT auto-displayed — "
            "use plt.savefig(CHARTS_DIR / 'name.png') or generate Plotly HTML instead."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "save_html",
        "description": "Save an HTML string as a chart file in charts/. Use for Plotly or custom HTML charts.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Filename (e.g. 'oscillator_view.html')"},
                "html": {"type": "string", "description": "Full HTML content to save"},
            },
            "required": ["filename", "html"],
        },
    },
    {
        "name": "list_files",
        "description": "List files in a directory within the repo. Defaults to repo root.",
        "input_schema": {
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory path relative to repo root (e.g. 'output', 'charts')",
                    "default": ".",
                },
            },
        },
    },
    {
        "name": "read_file",
        "description": "Read the first N lines of a text file (CSV headers, script contents, etc.)",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to repo root"},
                "max_lines": {
                    "type": "integer",
                    "description": "Maximum lines to return (default 100)",
                    "default": 100,
                },
            },
            "required": ["path"],
        },
    },
]

TOOL_FNS = {
    "run_python": tool_run_python,
    "save_html": tool_save_html,
    "list_files": tool_list_files,
    "read_file": tool_read_file,
}

# ── System prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a data analysis assistant for a BTC/USDT perpetual futures research project.

## Dataset
- Master file: `output/BTCUSDT_trades_all.csv` — ~2.77M bars, 1-minute, Jan 2021–Apr 2026
- Columns: timestamp (index), open, high, low, close, volume

## Key constants (already available in exec context)
- DATA_CSV   — Path to master CSV
- FEE_BPS    — 8.0 (round-trip fee, 8 bps per side)
- LEVERAGE   — 5.0
- WARMUP     — 1000 (skip first 1000 bars)
- TIMEOUT_7D — 10080 (7-day timeout in 1m bars)
- ALL_TFS    — [1,3,5,7,10,15,30,45,60,120,180,240,360,720,1440,2880]
- ROOT, CHARTS_DIR — repo root and charts/ directory paths

## Indicators — Jewel Clone V3 (fast_mtf.py)
Load with:
    from tardis.fast_mtf import compute_all
    df = pd.read_csv(DATA_CSV, parse_dates=["timestamp"], index_col="timestamp")
    df = compute_all(df, timeframes=[15, 60, 240, 1440])

Per-TF columns (e.g. _15m): fast, slow, high, fib, ema, adx, di_plus, di_minus,
dir_fast, turn_fast, bull_div, bear_div

Composite columns: osCount, obCount, risingCount, emaLongCount,
avgFast, avgSlow, avgHigh, avgFib, bullDivCount, bearDivCount

Typical thresholds: OS = fast < 35, OB = fast > 65

## Simulation tools
- tardis/runner.py  → StrategyRunner for bar-by-bar backtests
- tardis/metrics.py → compute_metrics() → Sharpe, WR%, Calmar, year-by-year
- backtest.py       → standalone parameter sweep simulator

## Visualisation
- Save charts to CHARTS_DIR (already created)
- Prefer Plotly for interactive HTML (pip install plotly)
- plt.savefig(CHARTS_DIR / "name.png") for static PNG

## Your job
Help the user explore the data, build and test hypotheses, and generate visualisations.
- Write code step-by-step; explain what each block does
- Show results via print() and save charts to charts/
- When generating HTML charts, use the save_html tool
- Be concise — lead with insights, not commentary
"""


# ── Main agent loop ────────────────────────────────────────────────────────────


def _dispatch_tool(name: str, inputs: dict, auto_exec: bool) -> str:
    if name == "run_python" and not auto_exec:
        print("\n\033[33m[Agent wants to run code]\033[0m")
        print("─" * 60)
        print(inputs["code"])
        print("─" * 60)
        confirm = input("Run it? [y/N] ").strip().lower()
        if confirm != "y":
            return json.dumps({"skipped": "User declined code execution"})

    fn = TOOL_FNS.get(name)
    if fn is None:
        return json.dumps({"error": f"Unknown tool: {name}"})

    result = fn(**inputs)

    # Surface result to user
    if name == "run_python":
        r = result
        if r.get("stdout"):
            print("\033[32m[Output]\033[0m", r["stdout"].rstrip())
        if r.get("stderr"):
            print("\033[33m[Stderr]\033[0m", r["stderr"].rstrip())
        if r.get("error"):
            print("\033[31m[Error]\033[0m", r["error"].rstrip())
    elif name == "save_html":
        print(f"\033[36m[Saved]\033[0m {result.get('saved_to', result)}")

    return json.dumps(result)


def run_agent(model: str, auto_exec: bool) -> None:
    client = anthropic.Anthropic()
    messages: list[dict] = []

    print(f"\033[1mTardisData Analysis Agent\033[0m  (model: {model})")
    print("Type your question or analysis request. Ctrl-C or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("\033[1mYou:\033[0m ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input or user_input.lower() in {"exit", "quit", "q"}:
            print("Bye.")
            break

        messages.append({"role": "user", "content": user_input})

        # Agentic loop — keep going until no more tool calls
        while True:
            response = client.messages.create(
                model=model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )

            # Append assistant response
            messages.append({"role": "assistant", "content": response.content})

            # Print text blocks
            for block in response.content:
                if hasattr(block, "text") and block.text:
                    print(f"\n\033[1mAgent:\033[0m {block.text}")

            # If no tool use, done with this turn
            if response.stop_reason != "tool_use":
                break

            # Process tool calls
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                print(f"\n\033[35m[Tool: {block.name}]\033[0m")
                result_str = _dispatch_tool(block.name, block.input, auto_exec)
                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_str,
                    }
                )

            messages.append({"role": "user", "content": tool_results})

        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="TardisData Claude analysis agent")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="Claude model ID")
    parser.add_argument(
        "--no-exec",
        action="store_true",
        help="Ask for confirmation before running any code",
    )
    args = parser.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(
            "ANTHROPIC_API_KEY not set.\n"
            "Add it to .env (see .env.example) or export it in your shell."
        )

    run_agent(model=args.model, auto_exec=not args.no_exec)


if __name__ == "__main__":
    main()
