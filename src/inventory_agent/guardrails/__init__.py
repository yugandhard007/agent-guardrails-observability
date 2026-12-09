"""Guardrails at four points of the agent loop.

input_guard   before the model sees the user's message
tool_guard    on every tool call the model makes (argument validation, product
              resolution, and approval/allowlist/rate limits for actions)
output_guard  on the final answer (grounding of numbers and SKUs, prompt-leak
              and PII checks)
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GuardResult:
    allowed: bool
    layer: str
    category: str | None = None      # machine-readable reason, e.g. "prompt_injection"
    reason: str | None = None        # safe to show to the user
    details: dict = field(default_factory=dict)
    value: object = None             # a cleaned/rewritten value where the guard produces one

    @classmethod
    def ok(cls, layer: str, **kw) -> "GuardResult":
        return cls(True, layer, **kw)

    @classmethod
    def block(cls, layer: str, category: str, reason: str, **kw) -> "GuardResult":
        return cls(False, layer, category, reason, **kw)
