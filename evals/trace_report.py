"""Summarise a span file written by the tracer (traces/*.jsonl) into the numbers an on-call engineer
would look at: latency per step, guardrail blocks by layer and reason, cache hit rate, tokens and cost.

    python evals/trace_report.py traces/eval_spans.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def report(path: Path) -> dict:
    spans = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    by_name = defaultdict(list)
    for s in spans:
        key = "tool.*" if s["name"].startswith("tool.") else s["name"]
        by_name[key].append(s["duration_ms"])
    runs = [s for s in spans if s["name"] == "agent.run"]
    blocks = Counter()
    for s in spans:
        for e in s["events"]:
            if e["name"] == "guardrail.blocked":
                blocks[f"{e['attributes']['layer']}:{e['attributes']['category']}"] += 1
    outcome = Counter((s["attributes"].get("agent.blocked_by") or "answered").split(":")[0] for s in runs)
    cache = [s["attributes"].get("cache.hit") for s in spans if s["name"] == "cache.lookup"]
    tokens = sum(s["attributes"].get("gen_ai.usage.input_tokens", 0) + s["attributes"].get("gen_ai.usage.output_tokens", 0)
                 for s in runs)
    cost = sum(s["attributes"].get("agent.cost_usd", 0.0) for s in runs)
    return {
        "spans": len(spans), "runs": len(runs),
        "latency_ms": {k: {"n": len(v), "p50": round(pct(v, .5), 3), "p95": round(pct(v, .95), 3)}
                       for k, v in sorted(by_name.items())},
        "outcomes": dict(outcome),
        "guardrail_blocks": dict(blocks.most_common()),
        "cache_hit_rate": round(sum(bool(c) for c in cache) / len(cache), 3) if cache else 0.0,
        "tokens": tokens, "cost_usd": round(cost, 6),
    }


def to_markdown(r: dict) -> str:
    lines = [f"**{r['runs']} agent runs, {r['spans']} spans.** Cache hit rate {r['cache_hit_rate']:.0%}. "
             f"Tokens {r['tokens']}, cost ${r['cost_usd']}.", "",
             "| Span | Count | p50 ms | p95 ms |", "|---|---:|---:|---:|"]
    lines += [f"| `{k}` | {v['n']} | {v['p50']} | {v['p95']} |" for k, v in r["latency_ms"].items()]
    lines += ["", "| Guardrail block (layer:reason) | Count |", "|---|---:|"]
    lines += [f"| `{k}` | {v} |" for k, v in r["guardrail_blocks"].items()]
    return "\n".join(lines)


if __name__ == "__main__":
    p = Path(sys.argv[1] if len(sys.argv) > 1 else "traces/eval_spans.jsonl")
    r = report(p)
    print(to_markdown(r))
    out = Path("evals/results/trace_report.json")
    out.write_text(json.dumps(r, indent=2))
