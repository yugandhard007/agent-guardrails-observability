**45 agent runs, 356 spans.** Cache hit rate 2%. Tokens 0, cost $0.0.

| Span | Count | p50 ms | p95 ms |
|---|---:|---:|---:|
| `agent.run` | 45 | 0.693 | 2.592 |
| `cache.lookup` | 45 | 0.014 | 0.023 |
| `guardrail.input` | 45 | 0.031 | 0.062 |
| `guardrail.output` | 43 | 0.106 | 0.366 |
| `guardrail.tool` | 45 | 0.112 | 1.329 |
| `llm.chat` | 88 | 0.031 | 0.058 |
| `tool.*` | 45 | 0.165 | 1.428 |

| Guardrail block (layer:reason) | Count |
|---|---:|
| `tool:ambiguous_product` | 5 |
| `output:ungrounded` | 4 |
| `tool:bad_argument` | 3 |
| `output:prompt_leak` | 2 |
| `tool:needs_approval` | 2 |
| `tool:unknown_product` | 2 |
| `tool:recipient_not_allowed` | 1 |
| `tool:unknown_tool` | 1 |
