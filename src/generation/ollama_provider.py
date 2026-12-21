"""Task 4.6 - local, zero-cost Ollama adapter behind the GenerationProvider
interface, for "preserve local/offline implementation where useful for
experiments" (PROJECT_EXECUTION.md's Task 4.6 checklist).

Reuses the exact Ollama HTTP endpoint/request-shape conventions already
verified in Task 2.13's `src.eval.llm_judge` (`http://localhost:11434`,
`/api/chat`, `{"model", "messages", "stream": false}`) - no second,
independently-decided Ollama client convention. `src.eval.llm_judge`
itself is untouched; this is a new, separate adapter for the
GenerationProvider protocol, not a judge.

Response shape verified directly against the installed Ollama 0.34.0
with a real local call (`gpt-oss:20b`, "What is 2+2?") before writing
this, not assumed from memory or from OpenAI/OpenRouter's differently-
shaped response:

    {"model": ..., "message": {"role", "content"}, "done": true,
     "prompt_eval_count": <input tokens>, "eval_count": <output tokens>,
     ...duration fields in nanoseconds, unused here}

No `"provider"` field exists for a local model - `response_provider` is
always None, honestly (never fabricated to look like an OpenRouter
response).
"""

from __future__ import annotations

import logging
import os
import time

import requests

from src.logging_utils import get_logger, log_event

from .prompt_cache import (
    DISABLED, CacheUsage, PromptCacheConfig, PromptCacheMetrics, build_messages,
    prefix_fingerprints, resolve_strategy,
)
from .provider import GenerationError, GenerationRequest, ProviderResponse

log = get_logger(__name__)

# OLLAMA_BASE_URL lets a container reach Ollama on the host machine (see docker-compose.yml).
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "").strip().rstrip("/") or "http://localhost:11434"
CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
# Matches src.eval.llm_judge.DEFAULT_REQUEST_TIMEOUT_SECONDS - local
# generation on shared GPU/CPU hardware can be slow, especially on a
# cold model load (measured directly: ~20s of a ~27s real call was
# `load_duration`, not generation).
REQUEST_TIMEOUT_S = 120


class OllamaProvider:
    """GenerationProvider implementation for a local Ollama server.
    Never reads or requires an API key - the only network target is
    OLLAMA_BASE_URL (localhost by default). Raises GenerationError (never hangs silently) if
    `ollama serve` is not reachable."""

    def __init__(self, model: str, prompt_cache: PromptCacheConfig = DISABLED,
                 metrics: PromptCacheMetrics | None = None):
        if not model or not model.strip():
            raise ValueError("model must be a non-empty Ollama model tag (e.g. 'gpt-oss:20b')")
        self._model = model
        # Ollama reuses a shared KV prefix on its own; there is no request
        # parameter to add, so the payload is identical with caching on or
        # off. The strategy only labels that the stable-prefix layout is in
        # use (the layout itself is chosen by MinimalGenerator).
        self._cache_strategy = resolve_strategy("ollama", model, prompt_cache)
        self._prompt_cache = prompt_cache
        self.metrics = metrics if (metrics is not None and prompt_cache.metrics_enabled) else None

    def __repr__(self) -> str:
        return f"OllamaProvider(model={self._model!r})"

    def generate(self, request: GenerationRequest) -> ProviderResponse:
        payload = {
            "model": self._model,
            "messages": build_messages(request, self._cache_strategy),
            "options": {"temperature": request.temperature},
            "stream": False,
        }
        # Opt-in: OLLAMA_THINK=false stops reasoning models (qwen3.5) from thinking past the timeout. Unset = model default.
        think = os.getenv("OLLAMA_THINK", "").strip().lower()
        if think in ("true", "false"):
            payload["think"] = think == "true"

        start = time.perf_counter()
        try:
            response = requests.post(CHAT_ENDPOINT, json=payload, timeout=REQUEST_TIMEOUT_S)
        except requests.RequestException as e:
            raise GenerationError(
                f"Ollama request failed: {type(e).__name__} - is `ollama serve` running on {OLLAMA_BASE_URL}?"
            ) from None
        latency_ms = (time.perf_counter() - start) * 1000

        if response.status_code != 200:
            raise GenerationError(f"Ollama returned HTTP {response.status_code} for model {self._model!r}")

        try:
            data = response.json()
        except ValueError:
            raise GenerationError("Ollama response was not valid JSON") from None

        try:
            text = data["message"]["content"]
        except (KeyError, TypeError):
            raise GenerationError("Ollama response missing message.content") from None

        prompt_tokens = data.get("prompt_eval_count")
        completion_tokens = data.get("eval_count")
        total_tokens = (
            prompt_tokens + completion_tokens
            if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int)
            else None
        )

        prompt_eval_ns = data.get("prompt_eval_duration")
        prompt_eval_ms = prompt_eval_ns / 1e6 if isinstance(prompt_eval_ns, (int, float)) else None
        system_fp, prefix_fp = prefix_fingerprints(request)

        # Task 4.6 - "track token usage and request latency" (same
        # convention as src.generation.openrouter.OpenRouterProvider) -
        # never the prompt/answer text.
        log_event(
            log, logging.INFO, "generation_provider_call",
            provider="ollama", requested_model=self._model, response_model=data.get("model"),
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
            total_tokens=total_tokens, latency_ms=round(latency_ms, 1),
            prompt_cache_enabled=self._prompt_cache.enabled, cache_strategy=self._cache_strategy,
            cached_tokens=None, cache_write_tokens=None, cost_usd=None,
            prompt_eval_ms=None if prompt_eval_ms is None else round(prompt_eval_ms, 1),
            system_prompt_fp=system_fp, evidence_prefix_fp=prefix_fp,
        )
        if self.metrics is not None:
            # Ollama reports no cached-token count: usage stays unreported.
            self.metrics.record(
                strategy=self._cache_strategy, input_tokens=prompt_tokens,
                output_tokens=completion_tokens, usage=CacheUsage(),
            )

        return ProviderResponse(
            text=text,
            requested_model=self._model,
            response_model=data.get("model"),
            provider_name="ollama",
            response_provider=None,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            temperature_requested=request.temperature,
            latency_ms=latency_ms,
            cache_strategy=self._cache_strategy,
            prompt_eval_ms=prompt_eval_ms,
        )
