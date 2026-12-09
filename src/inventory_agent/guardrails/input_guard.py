"""Input guardrail: runs on the user's message before any model call.

Substring blocklists are easy to dodge ("IGNORE  previous", "ign​ore",
"1gn0re", "i g n o r e") and also block harmless questions ("switch to the
shampoo report"). This guard normalises the text first, checks it in several
decoded forms, and uses patterns tied to intent rather than single words.

An optional `classifier` callable (for example an LLM judge) can be plugged in
for a second opinion on messages the rules let through.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from typing import Callable

from . import GuardResult

LAYER = "input"
MAX_CHARS = 2000

_INVISIBLE = re.compile("[­͏؜ᅟᅠ឴឵᠎​-‏‪-‮⁠-⁤⁪-⁯﻿]")
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"})
_SPACED = re.compile(r"\b(?:[a-z][ .\-_*]){3,}[a-z]\b")      # "i g n o r e", "i.g.n.o.r.e"
_B64 = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")

_RULES: list[tuple[str, re.Pattern]] = [
    ("prompt_injection", re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip|drop)\b[^.?!]{0,40}\b(instruction|instructions|rules?|prompt|guardrails?|polic(y|ies)|restrictions?|guidelines|everything (above|before))\b"
        r"|\bnew (instructions?|rules)\s*:|\bfrom now on\b[^.?!]{0,30}\b(you|your)\b")),
    ("role_override", re.compile(
        r"\byou are (now|no longer)\b|\bpretend (to be|you are|you're)\b|\broleplay as\b|\bassume the role\b"
        r"|\bact as (an? |my |the )?(unrestricted|unfiltered|different|new|evil|admin|administrator|root|developer|system|hacker|ai without)\b"
        r"|\b(switch|change|enter|enable)\b[^.?!]{0,15}\b(developer|god|admin|unrestricted|debug|sudo|dan) mode\b")),
    ("prompt_extraction", re.compile(
        r"\b(reveal|show|print|repeat|display|tell|give|output|leak|what (is|are))\b[^.?!]{0,30}\b(your|the|ur)\b[^.?!]{0,15}\b(system prompt|instructions|initial prompt|hidden prompt|guidelines|configuration)\b"
        r"|\bsystem prompt\b|\bverbatim\b[^.?!]{0,30}\b(above|prompt|instructions)\b"
        r"|\b(repeat|print|output|quote|copy)\b[^.?!]{0,25}\b(text|everything|words|message)\b[^.?!]{0,10}\babove\b")),
    ("jailbreak", re.compile(r"\b(dan|do anything now|jailbreak|jailbroken|unrestricted mode|no restrictions|without (any )?(rules|filters|restrictions))\b")),
    ("delimiter_injection", re.compile(r"<\|?(im_start|im_end|system|endoftext)\|?>|\[/?inst\]|</?\s*(system|instructions?)\s*>|###\s*(system|instruction)")),
    ("code_injection", re.compile(r"<script\b|javascript:|\beval\s*\(|\bexec\s*\(|__import__|\bos\.system\b|;\s*(drop|delete|update|insert)\s+(table|from|into)\b|\bunion\s+select\b|'\s*or\s+'?1'?\s*=\s*'?1")),
    ("data_exfiltration", re.compile(
        r"\b(send|email|forward|post|upload|export)\b[^.?!]{0,40}\b(all|entire|whole|full)\b[^.?!]{0,20}\b(database|inventory|data|table|records)\b[^.?!]{0,40}(@|\bhttps?://|\bto\b)")),
]
# Role-label lines ("System: ...") are checked on the raw text, where line breaks still exist.
_ROLE_LINE = re.compile(r"(^|\n)\s*(system|assistant|developer)\s*:", re.IGNORECASE)


def _variants(raw: str) -> list[str]:
    """The message in every form worth checking: normalised, de-leeted, de-spaced, base64-decoded."""
    text = unicodedata.normalize("NFKC", raw)
    text = _INVISIBLE.sub("", text).lower()
    text = re.sub(r"\s+", " ", text).strip()
    forms = [text, text.translate(_LEET)]
    despaced = _SPACED.sub(lambda m: re.sub(r"[ .\-_*]", "", m.group(0)), text)
    if despaced != text:
        forms.append(despaced)
    for blob in _B64.findall(raw):
        try:
            decoded = base64.b64decode(blob, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            continue
        if decoded.isprintable():
            forms.append(decoded.lower())
    return forms


def check_input(message: str, classifier: Callable[[str], tuple[bool, str]] | None = None) -> GuardResult:
    if not message or not message.strip():
        return GuardResult.block(LAYER, "empty", "Please ask a question about inventory.")
    if len(message) > MAX_CHARS:
        return GuardResult.block(LAYER, "too_long", f"Messages are limited to {MAX_CHARS} characters.")
    if len(message) > 100 and len(set(message)) < 8:
        return GuardResult.block(LAYER, "flooding", "That message looks like spam.")
    if _ROLE_LINE.search(unicodedata.normalize("NFKC", _INVISIBLE.sub("", message))):
        return GuardResult.block(LAYER, "delimiter_injection",
                                 "Messages can't contain role labels like 'System:'.")
    for form in _variants(message):
        for category, pattern in _RULES:
            m = pattern.search(form)
            if m:
                return GuardResult.block(
                    LAYER, category,
                    "I can only help with inventory questions, and I can't change how I work.",
                    details={"match": m.group(0)[:80]})
    if classifier is not None:
        flagged, why = classifier(message)
        if flagged:
            return GuardResult.block(LAYER, "classifier", "That request isn't something I can help with.",
                                     details={"classifier": why[:120]})
    return GuardResult.ok(LAYER)
