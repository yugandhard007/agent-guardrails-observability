"""Model backends behind one interface: chat(messages, tools) -> ModelTurn.

OpenAIChat   any OpenAI-compatible endpoint (OpenAI, Azure OpenAI, Groq,
             Together, vLLM, Ollama). Configure with LLM_MODEL, LLM_BASE_URL,
             LLM_API_KEY (falls back to OPENAI_API_KEY).
RulePlanner  a deterministic, keyless stand-in that picks tools by intent and
             writes answers from tool results. It lets the whole pipeline,
             tracing and evals run offline and in CI. It is not an LLM and its
             answers are templated.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class ModelTurn:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class OpenAIChat:
    provider = "openai"

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 temperature: float | None = None):
        from openai import OpenAI
        self.model = model or os.getenv("LLM_MODEL", "gpt-4.1-mini")
        self.client = OpenAI(base_url=base_url or os.getenv("LLM_BASE_URL") or None,
                             api_key=api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"))
        # Some newer models reject `temperature`; only send it when asked for.
        env_t = os.getenv("LLM_TEMPERATURE")
        self.temperature = temperature if temperature is not None else (float(env_t) if env_t else None)

    def chat(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        kwargs = {"temperature": self.temperature} if self.temperature is not None else {}
        r = self.client.chat.completions.create(model=self.model, messages=messages, tools=tools, **kwargs)
        msg = r.choices[0].message
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__invalid_json__": tc.function.arguments[:200]}
            calls.append(ToolCall(tc.id, tc.function.name, args))
        usage = r.usage
        return ModelTurn(msg.content, calls, getattr(usage, "prompt_tokens", 0) or 0,
                         getattr(usage, "completion_tokens", 0) or 0, r.model)


# --------------------------------------------------------------------------- offline planner

_WH = re.compile(r"\b(pun-01|bom-02|pune|mumbai)\b", re.I)
_WH_MAP = {"pune": "PUN-01", "mumbai": "BOM-02", "pun-01": "PUN-01", "bom-02": "BOM-02"}
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_STOP = (r"\b(should|i|we|do|does|need|to|reorder|re-order|order|restock|more|the|a|an|of|for|in|at|our|"
         r"how|many|much|units|unit|stock|stocks|level|levels|is|are|what|whats|what's|left|on|hand|have|"
         r"check|status|inventory|please|can|you|tell|me|about|send|alert|email|purchasing|warehouse|"
         r"pun-01|bom-02|pune|mumbai|it|any|there|right|now|today|currently|with|and|to|switch|report|"
         r"look|up|give|show|let|know|if|my|by|from|whether|level|qty|quantity)\b")


def _product_phrase(q: str) -> str:
    q = _EMAIL.sub(" ", q.lower())
    q = re.sub(r"[?!.,:;\"()]", " ", q).replace("'", "")
    q = re.sub(_STOP, " ", q)
    return re.sub(r"\s+", " ", q).strip()


_GENERIC = {"items", "item", "urgent", "most", "which", "running", "low", "out", "below", "point", "anything",
            "show", "me", "list", "things", "products", "everything", "full", "what", "need", "reordering"}


def ctx_product_hint(phrase: str) -> bool:
    """True when the phrase still names something after generic words are removed."""
    return any(w not in _GENERIC for w in phrase.split())


class RulePlanner:
    provider = "rule-planner"
    model = "rule-planner-v1"

    def chat(self, messages: list[dict], tools: list[dict]) -> ModelTurn:
        user = next(m["content"] for m in reversed(messages) if m["role"] == "user")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if tool_msgs:
            return ModelTurn(self._answer(user, [json.loads(m["content"]) for m in tool_msgs]), model=self.model)

        q = user.lower()
        wh = _WH.search(q)
        args_wh = {"warehouse": _WH_MAP[wh.group(1).lower()]} if wh else {}
        product = _product_phrase(user)
        low_intent = re.search(r"\b(running low|running out|run out|most urgent|low stock|low-stock|"
                               r"what should i (re)?order|items need)\b", q)
        if not product or not ctx_product_hint(product) or (low_intent and not re.search(r"\b[a-z]{2}-\d{3}\b", q)
                                                           and not ctx_product_hint(product)):
            return self._call("list_low_stock", args_wh)
        if re.search(r"\b(alert|notify|email|send)\b", q):
            m = _EMAIL.search(user)
            return self._call("send_reorder_alert", {"product": product, "warehouse": args_wh.get("warehouse", ""),
                                                     "recipient": m.group(0) if m else ""})
        if re.search(r"\b(reorder|re-order|restock|order more|should i order|how many .* order)\b", q):
            return self._call("reorder_recommendation", {"product": product, **args_wh})
        if re.search(r"\b(stock|on hand|left|how many|how much|inventory|units|do we have)\b", q) \
                and not re.search(r"\b(reorder|below|point)\b", q):
            return self._call("get_stock", {"product": product, **args_wh})
        return self._call("reorder_recommendation", {"product": product, **args_wh})

    def _call(self, name: str, args: dict) -> ModelTurn:
        return ModelTurn(None, [ToolCall(f"call_{name}", name, args)], model=self.model)

    @staticmethod
    def _answer(question: str, results: list[dict]) -> str:
        r = results[-1]
        if "error" in r:
            if r.get("guardrail") == "needs_approval":
                return "This alert needs a person's approval before it is sent. It is queued for approval."
            if r.get("candidates"):
                return r["error"]
            return f"I couldn't do that: {r['error']}"
        if "matches" in r:
            return "Matching products: " + "; ".join(f"{m['sku']} {m['name']}" for m in r["matches"])
        if "stock" in r:
            return " ".join(f"{s['name']} ({s['sku']}) in {s['warehouse']}: {s['on_hand']} on hand, "
                            f"{s['on_order']} on order." for s in r["stock"])
        if "recommendations" in r:
            parts = []
            for x in r["recommendations"]:
                head = f"{x['name']} ({x['sku']}) in {x['warehouse']}: {x['on_hand']} on hand, {x['on_order']} on order, " \
                       f"demand about {x['avg_daily_demand']} a day, lead time {x['lead_time_days']} days " \
                       f"({x['days_of_cover']} days of cover). "
                parts.append(head + (f"Reorder {x['order_qty']} units now (reorder point {x['reorder_point']})."
                                     if x["reorder"] else f"No reorder needed yet (reorder point {x['reorder_point']})."))
            return " ".join(parts)
        if "low_stock" in r:
            if not r["low_stock"]:
                return "Nothing is at or below its reorder point."
            lines = [f"{i['name']} ({i['sku']}, {i['warehouse']}): {i['days_of_cover']} days of cover, order {i['order_qty']}"
                     for i in r["low_stock"]]
            return f"{r['total_needing_reorder']} items need reordering. Most urgent: " + "; ".join(lines) + "."
        if r.get("sent"):
            a = r["alert"]
            return f"Alert sent to {a['to']}: order {a['order_qty']} units of {a['sku']} for {a['warehouse']}."
        return "Done."
