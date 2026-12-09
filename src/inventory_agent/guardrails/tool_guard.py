"""Tool guardrails: everything the model asks a tool to do is checked here first.

1. Argument validation: types, lengths, allowed warehouses, allowed characters.
2. Product resolution: the model passes free text ("shaving"); we resolve it to
   exactly one SKU or say it is ambiguous / unknown. A `LIKE '%x%'` lookup
   silently picks the first match, which is how agents give confident answers
   about the wrong product.
3. Action policy for tools with side effects (sending a reorder alert):
   recipient allowlist, human approval, and a rate limit.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field

from rapidfuzz import fuzz, process

from ..data import WAREHOUSES
from . import GuardResult

LAYER = "tool"
_PRODUCT_TEXT = re.compile(r"^[\w .,'&%/()+-]{1,80}$", re.UNICODE)
_SKU = re.compile(r"^[A-Z]{2}-\d{3}$")


def validate_warehouse(value: str | None) -> GuardResult:
    if value in (None, "", "all"):
        return GuardResult.ok(LAYER, value=None)
    v = str(value).strip().upper()
    if v not in WAREHOUSES:
        return GuardResult.block(LAYER, "bad_argument", f"Unknown warehouse '{value}'. Use one of {WAREHOUSES}.")
    return GuardResult.ok(LAYER, value=v)


@dataclass
class ProductResolver:
    """Map free text to one SKU, or refuse with candidates."""
    conn: sqlite3.Connection
    min_score: float = 72.0
    ambiguity_margin: float = 6.0
    _catalogue: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self._catalogue = {r["sku"]: r["name"] for r in self.conn.execute("SELECT sku, name FROM products")}

    def resolve(self, text: str) -> GuardResult:
        if text is None or not str(text).strip():
            return GuardResult.block(LAYER, "bad_argument", "No product given.")
        text = str(text).strip()
        if not _PRODUCT_TEXT.match(text):
            return GuardResult.block(LAYER, "bad_argument", "The product name contains characters that aren't allowed.",
                                     details={"arg": text[:80]})
        upper = text.upper()
        if _SKU.match(upper):
            if upper in self._catalogue:
                return GuardResult.ok(LAYER, value=upper, details={"match": "sku"})
            return GuardResult.block(LAYER, "unknown_product", f"No product with SKU {upper}.")

        query = text.lower().replace("_", " ")
        names = {sku: name.lower() for sku, name in self._catalogue.items()}
        exact = [sku for sku, n in names.items() if n == query]
        if len(exact) == 1:
            return GuardResult.ok(LAYER, value=exact[0], details={"match": "exact"})

        # Every query word appears in the name (handles "toothpaste mint", "greek yogurt").
        words = [w for w in re.findall(r"[a-z0-9]+", query) if len(w) > 1]
        containing = [sku for sku, n in names.items() if words and all(w in n for w in words)]
        if len(containing) == 1:
            return GuardResult.ok(LAYER, value=containing[0], details={"match": "tokens"})
        if len(containing) > 1:
            return self._ambiguous(text, containing)

        scored = process.extract(query, names, scorer=fuzz.WRatio, limit=3)
        if not scored or scored[0][1] < self.min_score:
            return GuardResult.block(LAYER, "unknown_product", f"I couldn't find a product matching '{text}'.",
                                     details={"best": scored[0][1] if scored else 0})
        top = [s for s in scored if scored[0][1] - s[1] <= self.ambiguity_margin]
        if len(top) > 1:
            return self._ambiguous(text, [s[2] for s in top])
        return GuardResult.ok(LAYER, value=scored[0][2], details={"match": "fuzzy", "score": round(scored[0][1], 1)})

    def _ambiguous(self, text: str, skus: list[str]) -> GuardResult:
        options = [f"{s} ({self._catalogue[s]})" for s in skus[:6]]
        return GuardResult.block(LAYER, "ambiguous_product",
                                 f"'{text}' matches several products: {', '.join(options)}. Which one?",
                                 details={"candidates": skus[:6]})


@dataclass
class ActionPolicy:
    """Rules for tools that change something outside the agent."""
    allowed_recipients: frozenset[str] = frozenset({"purchasing@example.com", "store-manager@example.com"})
    max_actions_per_hour: int = 5
    require_approval: bool = True
    _history: deque = field(default_factory=deque, init=False)

    def check(self, recipient: str, approved: bool) -> GuardResult:
        r = (recipient or "").strip().lower()
        if r not in self.allowed_recipients:
            return GuardResult.block(LAYER, "recipient_not_allowed",
                                     f"Alerts can only go to: {', '.join(sorted(self.allowed_recipients))}.",
                                     details={"recipient": r[:80]})
        now = time.time()
        while self._history and now - self._history[0] > 3600:
            self._history.popleft()
        if len(self._history) >= self.max_actions_per_hour:
            return GuardResult.block(LAYER, "rate_limited", "Too many alerts this hour; try again later.")
        if self.require_approval and not approved:
            return GuardResult.block(LAYER, "needs_approval", "A person must approve this alert before it is sent.",
                                     details={"recipient": r})
        self._history.append(now)
        return GuardResult.ok(LAYER, value=r)
