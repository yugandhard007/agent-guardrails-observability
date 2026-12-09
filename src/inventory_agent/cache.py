"""Answer cache keyed on (normalised question, data version).

Keying on the data version means an answer is never served after stock has
changed, which a time-only TTL cache gets wrong for up to the whole TTL.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict


def normalise_question(text: str) -> str:
    return re.sub(r"[^\w ]", "", re.sub(r"\s+", " ", text.lower())).strip()


class AnswerCache:
    def __init__(self, max_size: int = 500, ttl_seconds: int = 300):
        self.max_size, self.ttl = max_size, ttl_seconds
        self._store: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self.hits = self.misses = 0

    def _key(self, question: str, version: str) -> str:
        return hashlib.sha256(f"{version}|{normalise_question(question)}".encode()).hexdigest()

    def get(self, question: str, version: str) -> str | None:
        key = self._key(question, version)
        item = self._store.get(key)
        if item and time.time() - item[1] <= self.ttl:
            self._store.move_to_end(key)
            self.hits += 1
            return item[0]
        if item:
            del self._store[key]
        self.misses += 1
        return None

    def set(self, question: str, version: str, answer: str) -> None:
        self._store[self._key(question, version)] = (answer, time.time())
        self._store.move_to_end(self._key(question, version))
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def stats(self) -> dict:
        total = self.hits + self.misses
        return {"size": len(self._store), "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else 0.0}
