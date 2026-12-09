# Architecture

```mermaid
flowchart TD
    U[User question] --> IG{Input guard<br/>normalise, decode,<br/>intent rules, optional classifier}
    IG -- block --> R1[Refusal with reason]
    IG -- pass --> C{Answer cache<br/>key = question + data version}
    C -- hit --> A[Answer]
    C -- miss --> L[LLM turn<br/>OpenAI-compatible or offline planner]
    L -- tool call --> TG{Tool guard<br/>argument schema, product resolver,<br/>warehouse allow-list}
    TG -- refused --> L
    TG -- read tools --> DB[(SQLite, opened read-only<br/>stock, suppliers, 120-day sales)]
    DB --> INV[Reorder maths in Python<br/>safety stock, reorder point]
    INV --> L
    TG -- action tool --> AP{Action policy<br/>recipient allow-list,<br/>human approval, rate limit}
    AP -- approved --> OB[Outbox]
    AP -- pending --> L
    L -- final text --> OG{Output guard<br/>grounding of numbers and SKUs,<br/>prompt-leak canary, PII masking}
    OG -- ungrounded --> F[Facts restated from tool results]
    OG -- pass --> A
    subgraph Observability
      S[OpenTelemetry spans for every box above] --> J[traces/spans.jsonl]
      S --> O[OTLP: LangSmith, Langfuse, Phoenix, Tempo]
      J --> TR[trace_report.py: p50/p95 per step,<br/>blocks by layer, cache hit rate, tokens, cost]
    end
```

## Why each guard sits where it does

| Layer | Stops | Why not leave it to the prompt |
|---|---|---|
| Input | Injection, role override, prompt extraction, delimiter tricks, encoded payloads | Cheap, deterministic, and saves a model call. It is the weakest layer (paraphrases get past rules), so nothing relies on it alone. |
| Tool arguments | SQL in arguments, unknown tools, extra arguments, unknown warehouses | The model writes these strings; treat them as untrusted input. |
| Product resolver | Answering about the wrong product | A substring lookup picks the first match silently. Ambiguity goes back to the user. |
| Action policy | Alerts to outsiders, alerts nobody approved, alert storms | Side effects need a person in the loop; approvals are single-use. |
| Database | Writes of any kind | The connection is opened `mode=ro`, so even a guard bug cannot change stock. |
| Output | Invented numbers or SKUs, system-prompt leaks, personal data | The final answer is what the user acts on. Every figure must trace back to a tool result from the same turn. |

## Span model

| Span | Key attributes |
|---|---|
| `agent.run` | `input.value`, `output.value`, `agent.blocked_by`, `agent.cache_hit`, `gen_ai.usage.*`, `agent.cost_usd`, `session.id` |
| `guardrail.input` / `guardrail.output` | `guardrail.allowed`, `guardrail.category`, event `guardrail.blocked` with details |
| `cache.lookup` | `cache.hit`, `cache.data_version` |
| `llm.chat` | `gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens/output_tokens`, `llm.cost_usd`, `langsmith.span.kind=llm` |
| `tool.<name>` → `guardrail.tool` | `gen_ai.tool.name`, `tool.arguments`, `tool.output`, `tool.error`, guard verdict |

Names follow the OpenTelemetry GenAI semantic conventions, so LangSmith and Langfuse render the tree without custom mapping.
