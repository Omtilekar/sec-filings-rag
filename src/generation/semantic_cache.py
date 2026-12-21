"""Conservative, process-local cache for grounded answers to paraphrased questions."""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

import numpy as np


# Keep the factual terms, their order, numbers, and negation: vectors alone can rate
# "revenue" and "net income" questions as close despite different answers.
_QUESTION_WORDS = frozenset({
    "a", "an", "the", "what", "which", "how", "much", "many", "was", "were",
    "is", "are", "did", "does", "do", "have", "has", "had", "in", "for",
    "of", "to", "from", "tell", "me", "please", "reported", "report",
})
_COMPARISON_WORDS = frozenset({"and", "versus", "vs", "than", "between", "compared", "difference"})


def _terms(question: str) -> tuple[str, ...] | None:
    words = re.findall(r"-?\d+(?:[.,]\d+)*|[^\W\d_]+", question.casefold())
    starts_with_amount_question = words[:2] in (["how", "much"], ["how", "many"])
    if not words or (words[0] not in {"what", "which"} and not starts_with_amount_question):
        return None
    if any(word in _COMPARISON_WORDS for word in words):
        return None
    terms = tuple(word for word in words if word not in _QUESTION_WORDS)
    return terms or None


@dataclass(frozen=True)
class _Entry:
    expires_at: float
    terms: tuple[str, ...]
    vector: np.ndarray
    answer: str
    citations: tuple[str, ...]


class SemanticPromptCache:
    """Reuse a checked answer only for the same guarded evidence and query terms.

    The caller supplies a fingerprint of its exact scope, evidence and prompt.
    Each provider/model owns a separate cache instance.
    """

    # shortcut: lexical term equality misses synonym paraphrases, revisit after a measured false-hit evaluation.

    def __init__(self, embed: Callable[[str], np.ndarray], *, max_entries: int = 128,
                 ttl_seconds: int = 900, similarity: float = 0.98, clock=time.monotonic):
        if max_entries <= 0 or ttl_seconds <= 0 or not 0 < similarity <= 1:
            raise ValueError("invalid semantic cache bounds")
        self._embed = embed
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._similarity = similarity
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, tuple[str, _Entry]] = OrderedDict()
        self._next_id = 0
        self._hits = 0
        self._misses = 0

    def lookup(self, scope: str, question: str) -> tuple[tuple[str, list[str]] | None, np.ndarray | None]:
        terms = _terms(question)
        if terms is None:
            return None, None
        try:
            vector = np.asarray(self._embed(question), dtype=np.float32).reshape(-1)
            norm = np.linalg.norm(vector)
            if not vector.size or not np.isfinite(norm) or norm == 0:
                return None, None
            vector = vector / norm
        except Exception:  # cache failure must not prevent live generation
            return None, None

        with self._lock:
            now = self._clock()
            for key, (entry_scope, entry) in list(self._entries.items()):
                if entry.expires_at <= now:
                    del self._entries[key]
                    continue
                if entry_scope == scope and entry.terms == terms and entry.vector.shape == vector.shape:
                    if float(np.dot(entry.vector, vector)) >= self._similarity:
                        self._entries.move_to_end(key)
                        self._hits += 1
                        return (entry.answer, list(entry.citations)), vector
            self._misses += 1
        return None, vector

    def store(self, scope: str, question: str, vector: np.ndarray | None,
              answer: str, citations: list[str]) -> None:
        terms = _terms(question)
        if vector is None or not citations or terms is None:
            return
        with self._lock:
            self._next_id += 1
            self._entries[self._next_id] = (scope, _Entry(
                self._clock() + self._ttl, terms, vector.copy(), answer, tuple(citations),
            ))
            if len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def stats(self) -> dict[str, bool | int | float]:
        with self._lock:
            return {"enabled": True, "entries": len(self._entries), "hits": self._hits,
                    "misses": self._misses, "similarity": self._similarity}
