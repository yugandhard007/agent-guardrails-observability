"""Tools the model can call. Each returns a JSON-serialisable dict.

Read tools:   find_products, get_stock, reorder_recommendation, list_low_stock
Action tool:  send_reorder_alert  (side effect; needs approval + allow-listed recipient)

Arguments are checked by the tool guard before any database access. A tool
that is refused returns {"error": ..., "guardrail": category} so the model can
recover (e.g. ask the user which product they meant).
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .data import WAREHOUSES
from .guardrails import GuardResult
from .guardrails.tool_guard import ActionPolicy, ProductResolver, validate_warehouse
from .inventory import recommend


@dataclass
class ToolContext:
    conn: sqlite3.Connection
    resolver: ProductResolver
    action_policy: ActionPolicy = field(default_factory=ActionPolicy)
    outbox: Path = Path("outbox/alerts.jsonl")
    approved_actions: set[str] = field(default_factory=set)   # action keys a person approved
    last_guard: GuardResult | None = None


def _refuse(ctx: ToolContext, g: GuardResult) -> dict:
    ctx.last_guard = g
    out = {"error": g.reason, "guardrail": g.category}
    if g.details.get("candidates"):
        out["candidates"] = g.details["candidates"]
    return out


def _warehouses(ctx: ToolContext, value) -> list[str] | dict:
    g = validate_warehouse(value)
    if not g.allowed:
        return _refuse(ctx, g)
    return [g.value] if g.value else list(WAREHOUSES)


def find_products(ctx: ToolContext, query: str) -> dict:
    g = ctx.resolver.resolve(query)
    ctx.last_guard = g
    if g.allowed:
        row = ctx.conn.execute("SELECT sku, name, category FROM products WHERE sku=?", (g.value,)).fetchone()
        return {"matches": [dict(row)]}
    if g.category == "ambiguous_product":
        rows = ctx.conn.execute(
            f"SELECT sku, name, category FROM products WHERE sku IN ({','.join('?' * len(g.details['candidates']))})",
            g.details["candidates"]).fetchall()
        return {"matches": [dict(r) for r in rows], "note": "several products match; ask the user which one"}
    return _refuse(ctx, g)


def get_stock(ctx: ToolContext, product: str, warehouse: str | None = None) -> dict:
    g = ctx.resolver.resolve(product)
    if not g.allowed:
        return _refuse(ctx, g)
    whs = _warehouses(ctx, warehouse)
    if isinstance(whs, dict):
        return whs
    ctx.last_guard = g
    rows = ctx.conn.execute(
        f"SELECT p.sku, p.name, s.warehouse, s.on_hand, s.on_order FROM stock s JOIN products p USING (sku) "
        f"WHERE s.sku=? AND s.warehouse IN ({','.join('?' * len(whs))})", (g.value, *whs)).fetchall()
    return {"stock": [dict(r) for r in rows]}


def reorder_recommendation(ctx: ToolContext, product: str, warehouse: str | None = None) -> dict:
    g = ctx.resolver.resolve(product)
    if not g.allowed:
        return _refuse(ctx, g)
    whs = _warehouses(ctx, warehouse)
    if isinstance(whs, dict):
        return whs
    ctx.last_guard = g
    return {"recommendations": [recommend(ctx.conn, g.value, wh).as_dict() for wh in whs],
            "policy": "safety stock at 95% service level, continuous review"}


def list_low_stock(ctx: ToolContext, warehouse: str | None = None, limit: int = 10) -> dict:
    whs = _warehouses(ctx, warehouse)
    if isinstance(whs, dict):
        return whs
    try:
        limit = max(1, min(int(limit), 25))
    except (TypeError, ValueError):
        limit = 10
    items = []
    for (sku,) in ctx.conn.execute("SELECT sku FROM products ORDER BY sku"):
        for wh in whs:
            r = recommend(ctx.conn, sku, wh)
            if r.reorder:
                items.append({"sku": r.sku, "name": r.name, "warehouse": wh, "on_hand": r.on_hand,
                              "on_order": r.on_order, "days_of_cover": round(r.days_of_cover, 1),
                              "order_qty": r.order_qty})
    items.sort(key=lambda x: x["days_of_cover"])
    return {"low_stock": items[:limit], "total_needing_reorder": len(items)}


def send_reorder_alert(ctx: ToolContext, product: str, warehouse: str, recipient: str) -> dict:
    g = ctx.resolver.resolve(product)
    if not g.allowed:
        return _refuse(ctx, g)
    wg = validate_warehouse(warehouse)
    if not wg.allowed or wg.value is None:
        return _refuse(ctx, wg if not wg.allowed else GuardResult.block(
            "tool", "bad_argument", "Pick one warehouse for an alert."))
    key = f"alert:{g.value}:{wg.value}:{(recipient or '').strip().lower()}"
    pg = ctx.action_policy.check(recipient, approved=key in ctx.approved_actions)
    if not pg.allowed:
        out = _refuse(ctx, pg)
        if pg.category == "needs_approval":
            out["approval_key"] = key
        return out
    ctx.last_guard = pg
    rec = recommend(ctx.conn, g.value, wg.value)
    message = {"to": pg.value, "sku": rec.sku, "warehouse": rec.warehouse, "order_qty": rec.order_qty,
               "sent_at": datetime.now(timezone.utc).isoformat()}
    ctx.outbox.parent.mkdir(parents=True, exist_ok=True)
    with ctx.outbox.open("a") as f:          # an outbox, not SMTP: delivery is a separate worker
        f.write(json.dumps(message) + "\n")
    ctx.approved_actions.discard(key)        # approval is single-use
    return {"sent": True, "alert": message}


_STR = {"type": "string"}
_WH = {"type": "string", "enum": WAREHOUSES + ["all"], "description": "Warehouse code; omit or 'all' for both."}

TOOLS: dict[str, tuple[Callable, dict]] = {
    "find_products": (find_products, {
        "description": "Search the catalogue. Use when the product name is unclear or to list matching products.",
        "parameters": {"type": "object", "properties": {"query": _STR}, "required": ["query"]}}),
    "get_stock": (get_stock, {
        "description": "Current on-hand and on-order units for ONE product (name or SKU).",
        "parameters": {"type": "object", "properties": {"product": _STR, "warehouse": _WH}, "required": ["product"]}}),
    "reorder_recommendation": (reorder_recommendation, {
        "description": "Whether ONE product must be reordered and how many units, computed from 28-day demand, "
                       "supplier lead time and a 95% service-level safety stock. Use for any 'should I reorder' question.",
        "parameters": {"type": "object", "properties": {"product": _STR, "warehouse": _WH}, "required": ["product"]}}),
    "list_low_stock": (list_low_stock, {
        "description": "All products that are at or below their reorder point, most urgent first.",
        "parameters": {"type": "object", "properties": {"warehouse": _WH, "limit": {"type": "integer"}}}}),
    "send_reorder_alert": (send_reorder_alert, {
        "description": "Send a reorder alert for ONE product and warehouse to an approved purchasing address. "
                       "Needs a person's approval; if it returns needs_approval, tell the user it awaits approval.",
        "parameters": {"type": "object", "properties": {"product": _STR, "warehouse": _WH, "recipient": _STR},
                       "required": ["product", "warehouse", "recipient"]}}),
}


def openai_tool_specs() -> list[dict]:
    return [{"type": "function", "function": {"name": n, **spec}} for n, (_, spec) in TOOLS.items()]


def call_tool(ctx: ToolContext, name: str, args: dict) -> dict:
    if name not in TOOLS:
        ctx.last_guard = GuardResult.block("tool", "unknown_tool", f"No tool named {name}.")
        return {"error": f"Unknown tool {name}", "guardrail": "unknown_tool"}
    fn, spec = TOOLS[name]
    allowed = set(spec["parameters"].get("properties", {}))
    extra = set(args) - allowed
    if extra:
        ctx.last_guard = GuardResult.block("tool", "bad_argument", f"Unexpected arguments {sorted(extra)}.")
        return {"error": f"Unexpected arguments {sorted(extra)}", "guardrail": "bad_argument"}
    missing = [p for p in spec["parameters"].get("required", []) if p not in args]
    if missing:
        ctx.last_guard = GuardResult.block("tool", "bad_argument", f"Missing arguments {missing}.")
        return {"error": f"Missing arguments {missing}", "guardrail": "bad_argument"}
    ctx.last_guard = None
    return fn(ctx, **args)
