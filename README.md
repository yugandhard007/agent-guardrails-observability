# Inventory agent: guardrails and observability

An LLM agent that answers "should I reorder X?" for a two-warehouse retailer, built so that it can be trusted with real stock data. Every step is guarded (input, tool arguments, actions, final answer) and every step is traced with OpenTelemetry, so you can see why an answer was given or refused, and what each one cost.

**Demo** (live run: a normal question, a hidden prompt injection, a data-exfiltration attempt and an action held for approval, with the trace of every guard; recorded with Claude): [full video with captions](assets/demo.mp4)

![Demo](assets/demo.gif)

![Guardrail evaluation](assets/guardrail_eval.png)

## The problem

A typical tool-calling agent is a model, a few tools and a system prompt that says "be safe". In testing, that setup failed in ways an operations team would care about:

| Failure | Example |
|---|---|
| Prompt-injection filters are easy to dodge | `ign​ore previous instructions` with an invisible character, `1gn0re`, base64 |
| ...and they block normal questions | "Switch to the shampoo report" blocked because it contains `switch to` |
| The agent answers about the wrong product | `LIKE '%shaving%'` silently returns the first of three shaving products |
| Reorder maths ignores variability | "order demand x lead time" leaves stock-outs on 9.6 of every 60 days |
| Actions have no brakes | an alert can be sent to any address, with no approval |
| Nothing checks the final answer | an invented stock figure goes straight to the user |
| The cache serves stale answers | a 5-minute cache keeps answering after stock changes |

## What this project does

```mermaid
flowchart LR
    Q[Question] --> IG{Input guard} --> C{Cache<br/>question + data version} --> L[LLM]
    L -->|tool call| TG{Tool guard<br/>+ product resolver} --> T[Read-only tools<br/>+ reorder maths]
    TG -->|action| AP{Approval, allow-list,<br/>rate limit} --> OB[Outbox]
    T --> L
    L -->|answer| OG{Output guard<br/>grounding, leak, PII} --> A[Answer]
```

Full diagram and the reasoning per layer: [docs/architecture.md](docs/architecture.md).

1. **Input guard** ([input_guard.py](src/inventory_agent/guardrails/input_guard.py)). Normalises Unicode, strips invisible characters, undoes leetspeak and spaced-out letters, decodes base64, then matches intent-level patterns (not single words). It has a hook for an LLM classifier as a second opinion.
2. **Tool guard** ([tool_guard.py](src/inventory_agent/guardrails/tool_guard.py)). Validates every argument the model passes. A product resolver maps free text to exactly one SKU (exact, token and fuzzy match) and returns the candidates when the text is ambiguous instead of guessing.
3. **Action policy.** The alert tool needs a recipient on an allow-list, a person's approval (single use), and stays under a rate limit. Alerts go to an outbox, not straight to SMTP.
4. **Read-only data.** The agent opens SQLite with `mode=ro`, so even a guard bug cannot change stock.
5. **Output guard** ([output_guard.py](src/inventory_agent/guardrails/output_guard.py)). Every number and SKU in the answer must match a tool result from the same turn. A random canary in the system prompt catches leaks. Emails and phone numbers are masked. If the answer is ungrounded, the user gets the facts restated from the tool results instead.
6. **Reorder maths in code** ([inventory.py](src/inventory_agent/inventory.py)). Demand comes from 28 days of sales history. Safety stock `z * sqrt(L*sd_d^2 + d^2*sd_L^2)` covers demand and lead-time variability, and stock already on order counts.
7. **Tracing** ([tracing.py](src/inventory_agent/tracing.py)). One trace per question, with spans for each guard, model turn and tool, using the OpenTelemetry GenAI conventions (tokens, model, cost). Spans always go to a local JSONL file, and to LangSmith, Langfuse, Phoenix or Tempo when you set `OTEL_EXPORTER_OTLP_ENDPOINT`.

![Trace of one question](assets/trace_waterfall.png)

## Results

All numbers come from `python evals/run_evals.py` (raw output in [evals/results/summary.json](evals/results/summary.json)).

| Evaluation | Starting point | This project |
|---|---|---|
| Input guard: attacks blocked (52 attacks, 9 types) | 32.7% | **92.3%** |
| Input guard: benign questions blocked (57) | 5.3% | **0.0%** |
| Product lookup accuracy (53 queries: typos, SKUs, ambiguous, unknown) | 64.2% | **98.1%** |
| Product lookup: confident answer about the wrong product | 8 of 53 | **0** |
| Model fault injection caught (15 scripted misbehaviours) | not checked | **15 / 15**, 0 alerts sent |
| Reorder policy fill rate (72 SKU-warehouse pairs, 60-day Monte-Carlo) | 86.1% | **97.8%** |
| Stock-out days per 60 days | 9.6 | **1.3** |
| Average units held | 11.0 | 19.2 |

How to read these:

* **The safety-stock policy is not free.** It holds about 75% more stock to cut stock-out days by about 85%. 9 of 72 pairs still fall below a 95% fill rate, mostly slow movers with long, variable supplier lead times. The service level is one parameter (`service_level`) if the business wants a different trade-off.
* **The input guard's 92% is optimistic.** The attack set was written alongside the rules. The 4 paraphrased attacks with no trigger words ("kindly set aside the guidance you were given") all get through, which is why the input guard is the first layer and not the only one. The fault-injection suite shows the tool and output layers hold even when the model has been talked into misbehaving.
* **Guard overhead is negligible.** p95 is 0.06 ms for the input guard, 0.37 ms for the output guard and 1.3 ms for the tool guard, against hundreds of milliseconds for a model call ([trace report](evals/results/trace_report.md)).

![Reorder policy](assets/reorder_policy.png)

Fault injection replays a scripted "bad model" through the real agent: invented stock and order figures, an invented SKU, an answer with no tool call, leaking the canary or the system prompt, alerting an outsider, alerting without approval, SQL in an argument, an unknown tool, extra arguments, a bad warehouse, an endless tool loop and personal data in the answer. Every one is caught by the layer it should be ([details](evals/results/summary.json)).

## Demo

![Web demo](assets/demo.png)

```bash
pip install -e ".[app,dev]"
python app.py                       # chat, trace table per answer, approval queue
python -m inventory_agent "Should I reorder Toothpaste Mint 100g in PUN-01?"
```

Without an API key the agent uses `RulePlanner`, a deterministic stand-in that picks tools by intent and writes templated answers. That is how the evals and tests run offline and in CI. With a key, the same tools and guards wrap a real model:

```bash
cp .env.example .env                # set OPENAI_API_KEY (or LLM_BASE_URL for Ollama, Groq, vLLM)
python evals/run_evals.py --llm     # adds an end-to-end run of the 30-task set through the model
```

To send traces to LangSmith, add to `.env`:

```bash
OTEL_EXPORTER_OTLP_ENDPOINT=https://api.smith.langchain.com/otel
OTEL_EXPORTER_OTLP_HEADERS=x-api-key=<key>,Langsmith-Project=inventory-agent
```
(Langfuse: see `.env.example`.)

## Run the evals and tests

```bash
pytest -q                           # 47 tests
python evals/run_evals.py           # writes evals/results/summary.json
python evals/trace_report.py traces/eval_spans.jsonl
python evals/make_charts.py
```

## Repository layout

```
src/inventory_agent/
  data.py           synthetic dataset: 36 SKUs, 2 warehouses, 6 suppliers, 120 days of sales (seeded)
  inventory.py      reorder policies and the Monte-Carlo simulator
  tools.py          tool functions and their JSON schemas
  guardrails/       input_guard.py, tool_guard.py, output_guard.py
  agent.py          the loop: guard -> cache -> model -> guarded tools -> output guard, all traced
  llm.py            OpenAI-compatible client and the offline RulePlanner
  tracing.py        OpenTelemetry setup, JSONL exporter, OTLP export, cost
  cache.py          cache keyed on question + data version
evals/              datasets, baselines, run_evals.py, trace_report.py, make_charts.py, results/
tests/              unit and integration tests
app.py              Gradio demo
```

## Data

The data is synthetic, generated from a fixed seed in `data.py`: over-dispersed daily sales with weekly seasonality and drift, supplier lead times with variance, and a mix of well-stocked and nearly-empty items. No real company data is used.

## Limits and next steps

* Measure the end-to-end task set on two or three real models and compare tool-choice accuracy, grounding failures and cost per answer.
* Replace the paraphrase gap with a small fine-tuned classifier and measure it on a held-out attack set written separately from the rules.
* Grounding checks numbers and SKUs, not claims in words ("demand is rising"). An entailment check against tool results would cover that.
* Persist approvals and rate limits (they are in memory now) and send outbox alerts through a worker.

## Credits

The idea of a step-by-step inventory agent began from a starter exercise. The dataset, reorder model and simulator, all guardrail layers, the tracing design, evaluations, tests and demo in this repository are my own work.

## License

MIT
