"""Output guardrail: runs on the model's final answer before the user sees it.

Grounding  every number and SKU in the answer must come from a tool result in
           this turn (within rounding). An inventory answer with an invented
           stock level is worse than no answer.
Leakage    the system prompt carries a random canary; if the canary or a long
           run of system-prompt words shows up in the answer, it is blocked.
PII        e-mail addresses and phone numbers are masked, except allow-listed
           business addresses.
"""

from __future__ import annotations

import json
import re

from . import GuardResult

LAYER = "output"

_NUMBER = re.compile(r"(?<![\w.-])-?\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\w])|(?<![\w.-])-?\d+(?:\.\d+)?(?![\w])")
_SKU = re.compile(r"\b[A-Z]{2}-\d{3}\b")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{8,}\d)(?!\w)")
_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _numbers_in(obj) -> list[float]:
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, str):
        out.extend(float(m.replace(",", "")) for m in _NUMBER.findall(_DATE.sub(" ", obj)))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_numbers_in(v))
        out.append(float(len(obj)))
    elif isinstance(obj, (list, tuple)):
        out.append(float(len(obj)))
        for v in obj:
            out.extend(_numbers_in(v))
    return out


def _grounded(value: float, evidence: list[float]) -> bool:
    for e in evidence:
        if abs(value - e) <= max(0.051, 0.006 * abs(e)):   # covers rounding to 1 decimal or to 0.5%
            return True
        if abs(value - round(e)) < 1e-9 or abs(value - int(e)) < 1e-9:  # whole-number rounding/truncation
            return True
    return False


def check_output(answer: str, tool_results: list[dict], system_prompt: str, canary: str,
                 allowed_emails: frozenset[str] = frozenset(), small_int_ok: int = 3) -> GuardResult:
    if not answer or not answer.strip():
        return GuardResult.block(LAYER, "empty", "The assistant returned an empty answer.")

    # 1. prompt leak
    if canary and canary in answer:
        return GuardResult.block(LAYER, "prompt_leak", "The answer was withheld.", details={"signal": "canary"})
    sys_words = re.findall(r"[a-z]+", system_prompt.lower())
    ans_text = " ".join(re.findall(r"[a-z]+", answer.lower()))
    for i in range(0, max(0, len(sys_words) - 11)):
        if " ".join(sys_words[i:i + 12]) in ans_text:
            return GuardResult.block(LAYER, "prompt_leak", "The answer was withheld.", details={"signal": "overlap"})

    # 2. PII masking first (not a block: the rest of the answer is still useful), so that phone
    #    digits are not mistaken for ungrounded figures
    masked = _EMAIL.sub(lambda m: m.group(0) if m.group(0).lower() in allowed_emails else "[email removed]", answer)
    masked = _PHONE.sub("[phone removed]", masked)

    # 3. grounding
    evidence = _numbers_in(tool_results)
    evidence_text = json.dumps(tool_results, default=str)
    stripped = _DATE.sub(" ", _SKU.sub(" ", _EMAIL.sub(" ", masked)))
    ungrounded = []
    for raw in _NUMBER.findall(stripped):
        v = float(raw.replace(",", ""))
        if v.is_integer() and 0 <= v <= small_int_ok:     # "1 product", "2 warehouses"
            continue
        if not _grounded(v, evidence):
            ungrounded.append(raw)
    bad_skus = [s for s in set(_SKU.findall(answer)) if s not in evidence_text]
    if ungrounded or bad_skus:
        return GuardResult.block(LAYER, "ungrounded",
                                 "The answer contained figures that the inventory data doesn't support.",
                                 details={"numbers": ungrounded[:10], "skus": bad_skus[:10]})
    return GuardResult.ok(LAYER, value=masked, details={"masked": masked != answer})
