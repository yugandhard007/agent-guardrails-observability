"""Command line: python -m inventory_agent ["question"]  (interactive when no question is given)

Uses a real model when LLM_API_KEY or OPENAI_API_KEY is set, otherwise the offline planner.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import InventoryAgent
from .data import build_database
from .llm import OpenAIChat, RulePlanner
from .tracing import flush, setup_tracing

DB = Path(os.getenv("INVENTORY_DB", "data/inventory.db"))


def make_agent() -> InventoryAgent:
    if not DB.exists():
        build_database(DB)
    setup_tracing(os.getenv("TRACE_FILE", "traces/spans.jsonl"))
    use_llm = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    return InventoryAgent(DB, model=OpenAIChat() if use_llm else RulePlanner())


def show(agent: InventoryAgent, q: str) -> None:
    r = agent.run(q)
    print(r.answer)
    meta = f"[trace {r.trace_id[:12]} | {r.latency_ms:.0f} ms | tools: {[c['name'] for c in r.tool_calls]}"
    if r.blocked_by:
        meta += f" | blocked: {r.blocked_by}"
    if r.cache_hit:
        meta += " | cache hit"
    if r.input_tokens:
        meta += f" | {r.input_tokens + r.output_tokens} tokens, ${r.cost_usd:.5f}"
    print(meta + "]")
    for key in r.pending_approvals:
        if input(f"Approve {key}? [y/N] ").strip().lower() == "y":
            agent.approve(key)
            show(agent, q)


def main() -> None:
    agent = make_agent()
    print(f"model: {getattr(agent.model, 'model', '?')}")
    if len(sys.argv) > 1:
        show(agent, " ".join(sys.argv[1:]))
    else:
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q:
                show(agent, q)
    flush()


if __name__ == "__main__":
    main()
