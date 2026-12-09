"""Vendor-neutral tracing with OpenTelemetry.

Every question produces one trace:

    agent.run
    ├── guardrail.input
    ├── cache.lookup
    ├── llm.chat            (one per model turn; tokens, cost, model)
    ├── tool.<name>         (one per tool call; arguments, guard verdict, latency)
    │   └── guardrail.tool
    └── guardrail.output

Where spans go is configuration, not code:
  * always: a local JSONL file (traces/spans.jsonl) that `evals/trace_report.py` reads
  * if OTEL_EXPORTER_OTLP_ENDPOINT is set: any OTLP backend. That covers
    LangSmith (https://api.smith.langchain.com/otel, header x-api-key=...),
    Langfuse (https://cloud.langfuse.com/api/public/otel, Basic auth header),
    Arize Phoenix, Jaeger or Grafana Tempo.
Span attributes follow the OpenTelemetry GenAI conventions (gen_ai.*) plus
LangSmith's `langsmith.span.kind`, so the trace tree renders correctly there.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (BatchSpanProcessor, SimpleSpanProcessor, SpanExporter,
                                            SpanExportResult)

SERVICE_NAME = "inventory-agent"
_configured = False

# USD per 1M tokens. Override with LLM_PRICE_INPUT / LLM_PRICE_OUTPUT for your model.
PRICE_INPUT = float(os.getenv("LLM_PRICE_INPUT", "0.15"))
PRICE_OUTPUT = float(os.getenv("LLM_PRICE_OUTPUT", "0.60"))


class JsonlSpanExporter(SpanExporter):
    """Append finished spans to a JSONL file: one line per span."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            for s in spans:
                f.write(json.dumps({
                    "trace_id": f"{s.context.trace_id:032x}",
                    "span_id": f"{s.context.span_id:016x}",
                    "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
                    "name": s.name,
                    "start_ns": s.start_time,
                    "end_ns": s.end_time,
                    "duration_ms": (s.end_time - s.start_time) / 1e6,
                    "status": s.status.status_code.name,
                    "attributes": dict(s.attributes or {}),
                    "events": [{"name": e.name, "attributes": dict(e.attributes or {})} for e in s.events],
                }, default=str) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:  # pragma: no cover
        pass


def setup_tracing(jsonl_path: str | Path | None = "traces/spans.jsonl", console: bool = False) -> trace.Tracer:
    """Configure the global tracer provider once and return a tracer."""
    global _configured
    if not _configured:
        provider = TracerProvider(resource=Resource.create({
            "service.name": SERVICE_NAME,
            "deployment.environment": os.getenv("APP_ENV", "local"),
        }))
        if jsonl_path:
            provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(jsonl_path)))
        if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))   # reads OTEL_* env vars
        if console:
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter
            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _configured = True
    return trace.get_tracer(SERVICE_NAME)


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(SERVICE_NAME)


def flush() -> None:
    provider = trace.get_tracer_provider()
    if hasattr(provider, "force_flush"):
        provider.force_flush()


def llm_cost(input_tokens: int, output_tokens: int) -> float:
    return input_tokens / 1e6 * PRICE_INPUT + output_tokens / 1e6 * PRICE_OUTPUT


def record_guard(span: trace.Span, result) -> None:
    """Put a guardrail verdict on a span as attributes plus an event when it blocks."""
    span.set_attribute("guardrail.layer", result.layer)
    span.set_attribute("guardrail.allowed", result.allowed)
    if not result.allowed:
        span.set_attribute("guardrail.category", result.category or "")
        span.add_event("guardrail.blocked", {"layer": result.layer, "category": result.category or "",
                                             "details": json.dumps(result.details, default=str)[:500]})
