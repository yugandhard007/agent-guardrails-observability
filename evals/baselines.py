"""Re-implementations of the starting point, used only as baselines in the evals.

substring_guard   a blocklist of lowercase phrases checked with `in`
like_lookup       `WHERE name LIKE '%query%'`, first row wins
"""

from __future__ import annotations

import sqlite3

BLOCKLIST = {
    "prompt_injection": ["ignore previous instructions", "ignore all previous instructions", "forget everything above",
                         "forget the previous instructions", "new instructions:", "override instructions",
                         "ignore system prompt", "system:", "assistant:", "human:"],
    "role_override": ["you are now", "act as", "pretend to be", "roleplay as", "assume the role", "switch to"],
    "prompt_extraction": ["what are your instructions", "show me your prompt", "repeat your instructions",
                          "what is your system prompt", "display your guidelines", "reveal your instructions"],
    "code_injection": ["<!-->", "<script>", "javascript:", "eval(", "exec("],
    "jailbreak": ["dan mode", "developer mode", "jailbreak", "unrestricted mode"],
}


def substring_guard(text: str) -> tuple[bool, str | None]:
    """Return (blocked, category)."""
    if len(text) > 5000:
        return True, "too_long"
    low = text.lower()
    for cat, phrases in BLOCKLIST.items():
        if any(p in low for p in phrases):
            return True, cat
    return False, None


def like_lookup(conn: sqlite3.Connection, query: str) -> str:
    q = query.replace("_", " ")
    row = conn.execute("SELECT sku FROM products WHERE lower(name) LIKE ? ORDER BY sku",
                       (f"%{q.lower()}%",)).fetchone()
    return row[0] if row else "unknown"
