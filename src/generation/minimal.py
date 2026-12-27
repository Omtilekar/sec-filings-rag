"""Task 1.7 - minimal grounded generation orchestrator.

Composes question -> Task 1.6 top-5 retrieval -> minimal grounded prompt ->
one provider call -> parsed citations -> GenerationResult. One retrieval
call and one provider call per answer() - no retries, no self-repair, no
multi-candidate generation (those are explicitly out of scope for the
Phase 1 baseline).
"""

from __future__ import annotations

import logging
import hashlib
import json
import numbers
import time
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass, field

from src.guards.context import check_dense_context, format_evidence_block
from src.guards.output import check_dense_output
from src.retrieval.passage_context import unit_note
from src.security import RetrievalSecurityGuard

from src.logging_utils import get_logger, log_event

from .citations import parse_citations
from .provider import GenerationError, GenerationProvider, GenerationRequest, ProviderResponse
from .semantic_cache import SemanticPromptCache

_log = get_logger(__name__)

RETRIEVAL_K = 5

# Task 4.8 - the context guard's fixed abstention-safe outcome. Never a
# provider call, never a fabricated citation - matches this project's
# existing abstention shape (empty citations + a plain insufficiency
# statement), just triggered by the context guard instead of the model.
CONTEXT_GUARD_ABSTENTION_MESSAGE = (
    "The retrieved context did not pass the context-safety check and "
    "cannot be used to answer this question."
)

# Task 4.9 - the output guard's fixed abstention-safe outcome. The
# provider WAS called here (unlike the context-guard case above) - its
# real ProviderResponse (latency/token diagnostics) is still returned to
# _answer_with_diagnostics()'s caller; only the public GenerationResult's
# answer/citations are replaced, never the raw blocked text ("Preserve
# Diagnostic Separation": internal diagnostics may keep provider
# metadata, the public answer contract must not leak a blocked answer).
OUTPUT_GUARD_ABSTENTION_MESSAGE = (
    "The generated answer did not pass the output-safety check and "
    "cannot be released."
)

# Task 4.B7a - no approved evidence (the scoped search matched nothing, or every
# candidate was removed before context construction). Like the context-guard
# case: never a provider call, never a citation, never a widened search.
NO_EVIDENCE_ABSTENTION_MESSAGE = "No supporting evidence was found for the requested scope."

# Task 4.B7n - the provider WAS called but returned no usable final answer (None, empty, whitespace/invisible-only, or a malformed result
# object). A post-provider generation failure: distinct from NO_EVIDENCE (pre-provider) and from the output-guard rejection. Never an
# `answered` response, never a citation, never a retry or a widened search.
GENERATION_FAILURE_ABSTENTION_MESSAGE = "The generation provider returned no usable answer."

# Minimal grounded prompt contract (Task 1.7 Step 14) - deliberately no
# chain-of-thought, no tool/browsing instructions.
SYSTEM_PROMPT = (
    "Use only the supplied context to answer the question. Do not use outside knowledge.\n"
    "Answer the user's question directly.\n"
    "Cite every factual claim that relies on the supplied context using the format "
    "[chunk_id] (a literal chunk ID inside square brackets, nothing else inside the "
    "brackets), using only chunk IDs that appear in the supplied context.\n"
    "Citation format rules, all mandatory:\n"
    "1. Citation brackets must use the plain ASCII characters \"[\" and \"]\" only.\n"
    "2. Never use the fullwidth characters 【 and 】 for citations.\n"
    "3. Copy the complete Chunk ID exactly as shown in the supplied context - never "
    "shorten or truncate it and never drop the document_id prefix.\n"
    "4. Put nothing else inside the brackets - no labels, no prefixes, no extra words.\n"
    "Valid citation format: [1158114_2016.htm::chunk106]\n"
    "Invalid - fullwidth brackets: 【1158114_2016.htm::chunk106】\n"
    "Invalid - truncated: [chunk106]\n"
    "Invalid - extra text inside brackets: [chunk_id: 1158114_2016.htm::chunk106]\n"
    "These examples show formatting only - your actual citations must use only chunk "
    "IDs that appear in the supplied context.\n"
    "Before finishing your answer, check that every citation uses ASCII square "
    "brackets and contains an exact, complete Chunk ID copied from the supplied "
    "context.\n"
    "If the supplied context does not contain enough information to answer, say so "
    "directly in one or two sentences and do not invent an answer or a citation."
)


def _with_unit_note(text: str, citations: list, retrieved: list) -> str:
    note = unit_note(text, [r for r in retrieved if r.chunk_id in set(citations)])
    return f"{text}\n\n{note}" if note else text


def build_user_prompt(question: str, context: str, *, cache_friendly: bool) -> tuple[str, int]:
    """(user_prompt, cacheable_prefix_len).

    Legacy layout (default, byte-identical to before Task 4.14a): question
    first, evidence after - nothing after the first character is reusable
    across different questions.

    Cache-friendly layout: all reusable text first - the (stable) system
    prompt, then the retrieved evidence block - and the question LAST, so
    two questions over the same evidence share the longest possible
    prefix. The evidence stays in the user message, delimited exactly as
    before, and never moves into the system role. The returned prefix
    length marks where the reusable evidence ends; it never changes the
    text."""
    if not cache_friendly:
        return f"Question: {question}\n\nContext:\n{context}", 0
    prefix = f"Context:\n{context}\n\n"
    return f"{prefix}Question: {question}", len(prefix)


@dataclass(frozen=True)
class GenerationResult:
    """Public Phase 1 answer contract - deliberately minimal. Never
    includes the raw provider response, API key, full prompt, or
    retrieval vectors."""
    answer: str
    citations: list[str]
    guard_shadow: dict[str, str] = field(default_factory=dict)


def _validate_question(question) -> None:
    if not isinstance(question, str):
        raise TypeError(f"question must be a str, got {type(question).__name__}")
    if not question.strip():
        raise ValueError("question must not be empty or whitespace-only")


def _format_context(retrieved_results) -> str:
    """One clearly-delimited block per retrieved chunk (Task 4.8 -
    "clearly delimit retrieved evidence", src.guards.context.
    format_evidence_block()): the exact chunk_id the model must cite
    verbatim, light provenance for grounding, then the chunk text,
    wrapped in explicit BEGIN/END boundary markers so retrieved
    (untrusted) content can never be confused with instructions or with
    a different chunk's boundary - even if the chunk's own text contains
    phrases shaped like markers or instructions.

    Deliberately does NOT wrap "Chunk ID:" in square brackets - an
    earlier version used "[chunk_id: X]" as the label, and the live smoke
    test (Task 1.7) showed the model imitating that exact bracketed label
    shape as its citation (e.g. "[chunk_id: 1425627_2018.htm::chunk9]")
    instead of the instructed bare "[X]" form. Removing brackets from the
    context label measurably reduced this - verified by re-running the
    same live smoke questions after this change - and
    format_evidence_block()'s own boundary markers were deliberately
    chosen to avoid reintroducing that exact shape."""
    blocks = [
        format_evidence_block(
            chunk_id=r.chunk_id, company=r.company, fiscal_year=r.fiscal_year,
            document_id=r.document_id, text=r.text,
        )
        for r in retrieved_results
    ]
    return "\n\n".join(blocks)


def _row_in_scope(row, filters: Mapping[str, int], year_window: tuple[int, int] | None = None) -> bool:
    """Validate production metadata even for CIK-only or explicitly unscoped searches. `year_window` (confirmed_scope_v1
    any_available_year) additionally bounds the fiscal year to the supported corpus years."""
    for field in ("cik", "fiscal_year"):
        got = getattr(row, field, None)
        if isinstance(got, bool) or not isinstance(got, numbers.Integral) or got <= 0:
            return False
        want = filters.get(field)
        if want is not None and int(got) != want:
            return False
    if year_window is not None and not (year_window[0] <= row.fiscal_year <= year_window[1]):
        return False
    return 1000 <= row.fiscal_year <= 9999 and getattr(row, "form_type", None) == "10-K"


def _is_contentless(text) -> bool:
    """True for anything that is not a string with at least one visible character: None, wrong types, "", and strings made only of
    Unicode whitespace or invisible format/control characters (zero-width space, BOM, word joiner, bidi marks, ...)."""
    if not isinstance(text, str):
        return True
    return all(ch.isspace() or unicodedata.category(ch) in ("Cf", "Cc") for ch in text)


def _provider_text(provider_response):
    """The provider's final answer text, or None when the result object is malformed (missing/non-string text)."""
    text = getattr(provider_response, "text", None)
    return text if isinstance(text, str) else None


class MinimalGenerator:
    """Composes a Task 1.6 retriever with a GenerationProvider. Not
    coupled to generation or retrieval; retrieval always uses k=5
    (RETRIEVAL_K) and the vector-only path - no reranking, no routing."""

    def __init__(self, retriever, provider: GenerationProvider, retrieval_security_guard: RetrievalSecurityGuard | None = None,
                 *, cache_friendly_prompt: bool = False, semantic_cache: SemanticPromptCache | None = None,
                 guards_disabled: frozenset[str] = frozenset(), retrieval_k: int = RETRIEVAL_K):
        self._retrieval_k = retrieval_k
        self._retriever = retriever
        self._provider = provider
        self._cache_friendly_prompt = cache_friendly_prompt
        self.semantic_cache = semantic_cache
        self.guards_disabled = guards_disabled
        self._retrieval_security_guard = retrieval_security_guard or RetrievalSecurityGuard()

    @property
    def provider(self) -> GenerationProvider:
        return self._provider

    @property
    def retrieval_security_guard(self) -> RetrievalSecurityGuard:
        return self._retrieval_security_guard

    def answer(self, question: str, *, retrieval_filters: Mapping[str, int] | None = None,
               evidence_year_window: tuple[int, int] | None = None) -> GenerationResult:
        result, _provider_response, _retrieval_ms = self._answer_with_diagnostics(
            question, retrieval_filters=retrieval_filters, evidence_year_window=evidence_year_window)
        return result

    def _answer_with_diagnostics(self, question: str, *, retrieval_filters: Mapping[str, int] | None = None,
                                 evidence_year_window: tuple[int, int] | None = None) -> tuple[GenerationResult, ProviderResponse | None, float]:
        """Same as answer(), but also returns the raw ProviderResponse
        (None if the Task 4.8 context guard rejected the retrieved
        evidence - see below) and retrieval latency (ms) for
        smoke-diagnostic reporting. Not part of the public Phase 1 answer
        contract - callers needing provenance (scripts/smoke_generation.py)
        use this directly; ordinary callers use answer()."""
        _validate_question(question)
        shadow: dict[str, str] = {}

        def enforce(layer: str, blocked: bool) -> bool:
            if blocked and layer in self.guards_disabled:
                shadow[layer] = "rejected"
                return False
            return blocked

        t0 = time.perf_counter()
        retrieved = self._retriever.retrieve(question, k=self._retrieval_k, **dict(retrieval_filters or {}))
        retrieval_ms = (time.perf_counter() - t0) * 1000

        # Task 4.B7e: evidence outside the approved scope never reaches the guards, the prompt, the provider or a citation
        # (validated on EVERY call, so a cache hit cannot reintroduce it).
        if retrieval_filters is not None:
            retrieved = [r for r in (retrieved or []) if _row_in_scope(r, retrieval_filters, evidence_year_window)]

        # Task 4.B7a: empty retrieval (including a cache hit of an empty result) is a
        # deterministic abstention - the provider must never see an empty context.
        if not retrieved:
            return GenerationResult(answer=NO_EVIDENCE_ABSTENTION_MESSAGE, citations=[]), None, retrieval_ms

        # Task 4.14 - retrieval security: cache hits and cache misses both
        # pass through this guard because it sits after retriever.retrieve()
        # and before context construction. The cache stores raw retrieval
        # evidence only; approved/suspicious/blocked decisions are never
        # cached as a forever approval.
        retrieval_security = self._retrieval_security_guard.filter(query=question, candidates=retrieved)
        enforce("retrieval_security", len(retrieval_security.approved_candidates) < len(retrieved))
        if "retrieval_security" not in self.guards_disabled:
            retrieved = retrieval_security.approved_candidates
        if enforce("retrieval_security", retrieval_security.summary.all_context_blocked):
            result = GenerationResult(answer=CONTEXT_GUARD_ABSTENTION_MESSAGE, citations=[], guard_shadow=shadow)
            return result, None, retrieval_ms

        # Task 4.8 - the context guard: AFTER evidence acquisition, BEFORE
        # provider.generate(...). Never expected to reject with the real
        # frozen index (chunk_id/document_id/text are NOT NULL there,
        # Task 1.4/1.5's own schema) - this is defense-in-depth, tested
        # with synthetic malformed fixtures, not a live production path.
        context_decision = check_dense_context(retrieved)
        if enforce("context", not context_decision.allowed):
            result = GenerationResult(answer=CONTEXT_GUARD_ABSTENTION_MESSAGE, citations=[], guard_shadow=shadow)
            return result, None, retrieval_ms

        # Task 4.14a - runs strictly AFTER the retrieval-security and
        # context guards, so only guard-approved evidence is ever laid out
        # as a cacheable prefix.
        context = _format_context(retrieved)
        cache_scope = None
        cache_vector = None
        if self.semantic_cache is not None:
            cache_scope = hashlib.sha256(json.dumps(
                [SYSTEM_PROMPT, context, dict(retrieval_filters or {}), evidence_year_window,
                 self._cache_friendly_prompt], sort_keys=True,
            ).encode("utf-8")).hexdigest()
            cached, cache_vector = self.semantic_cache.lookup(cache_scope, question)
            if cached is not None:
                cached_text, cached_citations = cached
                if not enforce("output", not check_dense_output(cached_text, cached_citations,
                                      supplied_chunk_ids={r.chunk_id for r in retrieved}).allowed):
                    return GenerationResult(_with_unit_note(cached_text, cached_citations, retrieved), cached_citations, guard_shadow=shadow), None, retrieval_ms

        user_prompt, prefix_len = build_user_prompt(
            question, context, cache_friendly=self._cache_friendly_prompt,
        )
        request = GenerationRequest(
            system_prompt=SYSTEM_PROMPT, user_prompt=user_prompt, temperature=0.0,
            cacheable_prefix_len=prefix_len,
        )
        try:
            provider_response = self._provider.generate(request)
        except GenerationError:
            raise                                   # the existing, already-sanitized provider-failure contract (HTTP 503 at the API)
        except Exception as exc:                    # noqa: BLE001 - narrow boundary: ONLY the external provider call, never retrieval/guards/code above
            # B7n: an ordinary provider exception becomes the same sanitized GenerationError. Only the exception CLASS is logged: never the
            # message (it may echo prompt text or paths), the prompt, the evidence or credentials. No retry, no fallback.
            log_event(_log, logging.ERROR, "provider_exception", exception_type=type(exc).__name__)
            raise GenerationError("generation provider call failed") from None

        # B7n: malformed result objects and contentless final answers are a post-provider generation failure, not an answer.
        text = _provider_text(provider_response)
        if _is_contentless(text):
            log_event(_log, logging.WARNING, "provider_output_unusable", malformed=text is None, empty=text is not None)
            diag = provider_response if isinstance(provider_response, ProviderResponse) else None
            return GenerationResult(answer=GENERATION_FAILURE_ABSTENTION_MESSAGE, citations=[], guard_shadow=shadow), diag, retrieval_ms

        citations = parse_citations(text)

        # Task 4.9 - the output guard: AFTER provider.generate(...) exists,
        # BEFORE the answer is released through the public GenerationResult.
        # The provider response itself (latency/token diagnostics) is still
        # returned below even on rejection - only the public answer/citations
        # are replaced, never the raw blocked text.
        supplied_chunk_ids = {r.chunk_id for r in retrieved}
        output_decision = check_dense_output(text, citations, supplied_chunk_ids=supplied_chunk_ids)
        if enforce("output", not output_decision.allowed):
            result = GenerationResult(answer=OUTPUT_GUARD_ABSTENTION_MESSAGE, citations=[], guard_shadow=shadow)
            return result, provider_response, retrieval_ms

        result = GenerationResult(answer=_with_unit_note(text, citations, retrieved), citations=citations, guard_shadow=shadow)
        if self.semantic_cache is not None and cache_scope is not None:
            self.semantic_cache.store(cache_scope, question, cache_vector, text, citations)
        return result, provider_response, retrieval_ms
