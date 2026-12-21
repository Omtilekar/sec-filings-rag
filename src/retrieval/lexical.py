"""Task 5.1w - in-filter lexical (Okapi BM25) ranking and RRF fusion.

Operates on an already-filtered candidate slice (one CIK + fiscal year), so
the scope filter is never relaxed: it can only reorder chunks the dense
filtered search already returned. Textbook parameters (k1=1.2, b=0.75,
RRF k=60) are fixed constants, not tuned on any evaluation set.
Pure functions: no I/O, no model.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Sequence

BM25_K1 = 1.2
BM25_B = 0.75
RRF_K = 60
LEXICAL_VERSION = "bm25_okapi_v1_k1_1.2_b_0.75"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset((
    "a an and are as at be been but by did do does for from had has have how in into is it its of on or our "
    "that the their them they this to was we were what when where which who whom why will with you your "
    "according per report reported describe described say says said").split())


def tokenize(text: str) -> list[str]:
    out = []
    for tok in _TOKEN_RE.findall(text.casefold()):
        if tok in _STOP:
            continue
        if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]                       # light plural folding only (employees -> employee)
        out.append(tok)
    return out


def bm25_scores(query: str, texts: Sequence[str], *, k1: float = BM25_K1, b: float = BM25_B) -> list[float]:
    """BM25 score of `query` against each text; IDF is computed over `texts` (the filtered slice)."""
    docs = [tokenize(t) for t in texts]
    n = len(docs)
    if n == 0:
        return []
    avgdl = sum(len(d) for d in docs) / n or 1.0
    df: Counter = Counter()
    for d in docs:
        df.update(set(d))
    q_terms = list(dict.fromkeys(tokenize(query)))
    scores = []
    for d in docs:
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for term in q_terms:
            f = tf.get(term, 0)
            if not f:
                continue
            idf = math.log(1.0 + (n - df[term] + 0.5) / (df[term] + 0.5))
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl))
        scores.append(s)
    return scores


def rank_order(scores: Sequence[float]) -> list[int]:
    """Indices sorted by descending score; ties keep input order (deterministic)."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def rrf_order(*rankings: Sequence[int], k: int = RRF_K) -> list[int]:
    """Reciprocal-rank fusion of several index rankings over the same candidate list.
    Ties are broken by the first ranking's order (deterministic)."""
    if not rankings:
        return []
    fused: dict[int, float] = {}
    for ranking in rankings:
        for pos, idx in enumerate(ranking, 1):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + pos)
    first = {idx: pos for pos, idx in enumerate(rankings[0])}
    return sorted(fused, key=lambda i: (-fused[i], first.get(i, len(first)), i))


__all__ = ["BM25_K1", "BM25_B", "RRF_K", "LEXICAL_VERSION", "tokenize", "bm25_scores", "rank_order", "rrf_order"]
