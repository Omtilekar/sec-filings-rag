"""Single, typed, environment-aware configuration boundary.

Future modules should call `get_settings()` instead of reading `os.environ`
directly. Historical `src/ingest/common.py` still reads `STORAGE_ROOT` and
`SEC_USER_AGENT` from the environment on its own (it predates this module) -
left as-is deliberately; not rewritten here.

Precedence: process environment > `.env` > code default. `load_dotenv()`'s
default behavior already implements this - it never overrides a variable
that's already set in `os.environ`, so a real shell/CI value always wins
over `.env`.

Importing this module must stay cheap: no directory creation, no network
calls, no CUDA initialization, no DB connections. `get_settings()` only
reads environment variables and validates them.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

_VALID_APP_ENVS = {"development", "test", "production"}
_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
_VALID_DEVICES = {"auto", "cuda", "cpu"}
GUARD_LAYERS = frozenset({"input", "scope", "identity", "retrieval_security", "context", "output", "coverage"})
# Single rules of the scope layer, switchable as "scope.<rule>"; plain "scope" switches off all of them.
SCOPE_RULES = frozenset({"multi_value", "company_ambiguous", "company_required", "fiscal_year", "form_type", "calculation", "period_required"})

# Task 4.7 - input-guardrail request-length hard limit. The internal spec's
# "## 8. Guardrails" table names "Length cap | Hard limit" but no concrete
# number anywhere in the repository - 2000 was an explicit user decision
# (2026-09-16), not invented silently: generous for a real financial
# question, far under Qwen3-Embedding-0.6B's 32,768-token max_seq_length
# (src.embeddings.model_registry.QWEN3_EMBEDDING), small enough to bound
# abuse/spam input.
DEFAULT_INPUT_GUARD_MAX_LENGTH = 2000
DEFAULT_RETRIEVAL_CACHE_ENABLED = True
DEFAULT_RETRIEVAL_CACHE_MAX_ENTRIES = 512
DEFAULT_RETRIEVAL_CACHE_TTL_SECONDS = 900
DEFAULT_RETRIEVAL_CACHE_SCHEMA_VERSION = "v1"

# Task 4.14a - LLM prompt-prefix caching. Off by default: enabling it
# switches the dense prompt to the cache-friendly layout (evidence before
# question) and, for providers that need it, adds cache breakpoints.
# Mirrors src.generation.prompt_cache.PROVIDER_MODES (not imported, so
# importing src.config stays cheap).
DEFAULT_PROMPT_CACHE_ENABLED = False
DEFAULT_PROMPT_CACHE_PROVIDER_MODE = "auto"
DEFAULT_PROMPT_CACHE_METRICS_ENABLED = True
DEFAULT_SEMANTIC_PROMPT_CACHE_ENABLED = False
_VALID_PROMPT_CACHE_PROVIDER_MODES = {"auto", "none", "automatic", "explicit_breakpoints"}
# Task 5.1w - adopted by the pre-registered DEV comparison (reports/rag_quality_retrieval_ablation_5_1w/).
DEFAULT_FILTERED_RANKING = "bm25_clean"
# "rerank_full" (opt-in, best measured): every passage of the filing ordered by bge-reranker-v2-m3; 10 passages reach the model.
# "bm25_rerank" (opt-in): the BM25 top 5 plus 5 picked by the local cross-encoder; 10 passages reach the model instead of 5.
_VALID_FILTERED_RANKINGS = {"dense", "bm25_clean", "bm25_rerank", "rerank_full"}

# Task 4.A - which dense retriever the live API serves. "production" = the
# frozen full-corpus Qwen3/LanceDB artifact (fail-closed: never falls back
# to dev); "dev" = the Phase 1 BGE dev index, explicit opt-in only.
DEFAULT_DENSE_RETRIEVER_MODE = "production"
_VALID_DENSE_RETRIEVER_MODES = {"production", "dev"}

# Repo root = parent of src/ (this file lives at src/config.py).
_REPO_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid configuration value."""


@dataclass(frozen=True)
class Settings:
    app_env: str
    repo_root: Path
    storage_root: Path

    embedding_model: str
    device: str

    generation_provider: str | None
    generation_model: str | None

    log_level: str

    sec_user_agent: str | None

    input_guard_max_length: int

    retrieval_cache_enabled: bool
    retrieval_cache_max_entries: int
    retrieval_cache_ttl_seconds: int
    retrieval_cache_schema_version: str

    # Defaulted so Settings(...) built by pre-Task-4.15 callers/tests still works.
    prompt_cache_enabled: bool = DEFAULT_PROMPT_CACHE_ENABLED
    prompt_cache_provider_mode: str = DEFAULT_PROMPT_CACHE_PROVIDER_MODE
    prompt_cache_metrics_enabled: bool = DEFAULT_PROMPT_CACHE_METRICS_ENABLED
    semantic_prompt_cache_enabled: bool = DEFAULT_SEMANTIC_PROMPT_CACHE_ENABLED
    dense_retriever_mode: str = DEFAULT_DENSE_RETRIEVER_MODE
    # Gate B: opt-in to the slow (~33 s) unscoped production scan. Default: refuse.
    allow_unscoped_dense_search: bool = False
    # B6: structured-XBRL concept matching (src.router.concepts, R2). False = frozen R0 rules only.
    concept_matching_r2: bool = True
    # 5.1w: ranking inside a CIK+fiscal-year filter ("bm25_clean" = src.retrieval.scoped_lexical; "dense" = rollback).
    filtered_ranking: str = DEFAULT_FILTERED_RANKING
    guards_disabled: frozenset[str] = frozenset()
    # P1-10: fixed-formula ratios over reported XBRL figures (src.sql.ratio_calculator). False = refuse calculations as before.
    ratio_calculator: bool = False
    # Device for the production question encoder; None = `device`. "cpu" frees about 2.3 GB of GPU memory for the local answer model.
    embedding_device: str | None = None
    resolver: str = "legacy"
    # Small sample dataset (scripts/sample_data.py): data and index come from sample/built/, and STORAGE_ROOT is ignored.
    sample_data: bool = False


def parse_guards_disabled(value: str) -> frozenset[str]:
    names = frozenset(name.strip() for name in value.split(",") if name.strip())
    if names - GUARD_LAYERS - {f"scope.{rule}" for rule in SCOPE_RULES} - {"all"}:
        raise ConfigError("GUARDS_DISABLED contains an unknown layer")
    return GUARD_LAYERS if "all" in names else names


def _require_choice(name: str, value: str, choices: set[str]) -> str:
    if value not in choices:
        raise ConfigError(
            f"{name}={value!r} is invalid. Expected one of: {sorted(choices)}"
        )
    return value


def _parse_bool(name: str, raw_value: str, *, default: bool) -> bool:
    value = raw_value.strip().lower()
    if not value:
        return default
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name}={raw_value!r} is invalid. Expected true or false.")


def _parse_positive_int(name: str, raw_value: str, *, default: int) -> int:
    value = raw_value.strip()
    if not value:
        return default
    try:
        parsed = int(value)
    except ValueError:
        raise ConfigError(f"{name}={raw_value!r} is invalid. Expected a positive integer.") from None
    if parsed <= 0:
        raise ConfigError(f"{name}={parsed} is invalid. Expected a positive integer.")
    return parsed


def load_settings() -> Settings:
    """Build Settings from the current environment (+ .env if present).

    Does not cache - see get_settings() for the cached entry point future
    code should actually use.
    """
    # override=False (the default): a value already in os.environ always
    # wins over .env, so process/shell env has the final say.
    load_dotenv(_REPO_ROOT / ".env", override=False)

    app_env = _require_choice("APP_ENV", os.getenv("APP_ENV", "development"), _VALID_APP_ENVS)
    log_level = _require_choice("LOG_LEVEL", os.getenv("LOG_LEVEL", "INFO").upper(), _VALID_LOG_LEVELS)
    device = _require_choice("DEVICE", os.getenv("DEVICE", "auto"), _VALID_DEVICES)

    storage_root_raw = os.getenv("STORAGE_ROOT", "").strip()
    storage_root = Path(storage_root_raw) if storage_root_raw else (_REPO_ROOT / "data")
    sample_data = _parse_bool("SAMPLE_DATA", os.getenv("SAMPLE_DATA", ""), default=False)
    if sample_data:
        storage_root = _REPO_ROOT / "sample" / "built"
    storage_root = storage_root.expanduser().resolve()

    embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    if not embedding_model:
        raise ConfigError("EMBEDDING_MODEL must not be empty")

    generation_provider = os.getenv("GENERATION_PROVIDER", "").strip() or None
    generation_model = os.getenv("GENERATION_MODEL", "").strip() or None

    sec_user_agent = os.getenv("SEC_USER_AGENT", "").strip() or None

    input_guard_max_length = _parse_positive_int(
        "INPUT_GUARD_MAX_LENGTH", os.getenv("INPUT_GUARD_MAX_LENGTH", ""),
        default=DEFAULT_INPUT_GUARD_MAX_LENGTH,
    )

    retrieval_cache_enabled = _parse_bool(
        "RETRIEVAL_CACHE_ENABLED", os.getenv("RETRIEVAL_CACHE_ENABLED", ""),
        default=DEFAULT_RETRIEVAL_CACHE_ENABLED,
    )
    retrieval_cache_max_entries = _parse_positive_int(
        "RETRIEVAL_CACHE_MAX_ENTRIES", os.getenv("RETRIEVAL_CACHE_MAX_ENTRIES", ""),
        default=DEFAULT_RETRIEVAL_CACHE_MAX_ENTRIES,
    )
    retrieval_cache_ttl_seconds = _parse_positive_int(
        "RETRIEVAL_CACHE_TTL_SECONDS", os.getenv("RETRIEVAL_CACHE_TTL_SECONDS", ""),
        default=DEFAULT_RETRIEVAL_CACHE_TTL_SECONDS,
    )
    retrieval_cache_schema_version = os.getenv(
        "RETRIEVAL_CACHE_SCHEMA_VERSION", DEFAULT_RETRIEVAL_CACHE_SCHEMA_VERSION,
    ).strip()
    if not retrieval_cache_schema_version:
        raise ConfigError("RETRIEVAL_CACHE_SCHEMA_VERSION must not be empty")

    prompt_cache_enabled = _parse_bool(
        "PROMPT_CACHE_ENABLED", os.getenv("PROMPT_CACHE_ENABLED", ""),
        default=DEFAULT_PROMPT_CACHE_ENABLED,
    )
    prompt_cache_provider_mode = _require_choice(
        "PROMPT_CACHE_PROVIDER_MODE",
        os.getenv("PROMPT_CACHE_PROVIDER_MODE", "").strip().lower() or DEFAULT_PROMPT_CACHE_PROVIDER_MODE,
        _VALID_PROMPT_CACHE_PROVIDER_MODES,
    )
    prompt_cache_metrics_enabled = _parse_bool(
        "PROMPT_CACHE_METRICS_ENABLED", os.getenv("PROMPT_CACHE_METRICS_ENABLED", ""),
        default=DEFAULT_PROMPT_CACHE_METRICS_ENABLED,
    )
    semantic_prompt_cache_enabled = _parse_bool(
        "SEMANTIC_PROMPT_CACHE_ENABLED", os.getenv("SEMANTIC_PROMPT_CACHE_ENABLED", ""),
        default=DEFAULT_SEMANTIC_PROMPT_CACHE_ENABLED,
    )

    dense_retriever_mode = _require_choice(
        "DENSE_RETRIEVER_MODE",
        os.getenv("DENSE_RETRIEVER_MODE", "").strip().lower() or DEFAULT_DENSE_RETRIEVER_MODE,
        _VALID_DENSE_RETRIEVER_MODES,
    )

    allow_unscoped_dense_search = _parse_bool(
        "ALLOW_UNSCOPED_DENSE_SEARCH", os.getenv("ALLOW_UNSCOPED_DENSE_SEARCH", ""), default=False,
    )

    concept_matching_r2 = _parse_bool(
        "CONCEPT_MATCHING_R2", os.getenv("CONCEPT_MATCHING_R2", ""), default=True,
    )

    filtered_ranking = _require_choice(
        "FILTERED_RANKING",
        os.getenv("FILTERED_RANKING", "").strip().lower() or DEFAULT_FILTERED_RANKING,
        _VALID_FILTERED_RANKINGS,
    )

    return Settings(
        app_env=app_env,
        repo_root=_REPO_ROOT,
        storage_root=storage_root,
        embedding_model=embedding_model,
        device=device,
        generation_provider=generation_provider,
        generation_model=generation_model,
        log_level=log_level,
        sec_user_agent=sec_user_agent,
        input_guard_max_length=input_guard_max_length,
        retrieval_cache_enabled=retrieval_cache_enabled,
        retrieval_cache_max_entries=retrieval_cache_max_entries,
        retrieval_cache_ttl_seconds=retrieval_cache_ttl_seconds,
        retrieval_cache_schema_version=retrieval_cache_schema_version,
        prompt_cache_enabled=prompt_cache_enabled,
        prompt_cache_provider_mode=prompt_cache_provider_mode,
        prompt_cache_metrics_enabled=prompt_cache_metrics_enabled,
        semantic_prompt_cache_enabled=semantic_prompt_cache_enabled,
        dense_retriever_mode=dense_retriever_mode,
        allow_unscoped_dense_search=allow_unscoped_dense_search,
        concept_matching_r2=concept_matching_r2,
        filtered_ranking=filtered_ranking,
        guards_disabled=parse_guards_disabled(os.getenv("GUARDS_DISABLED", "")),
        ratio_calculator=_parse_bool("RATIO_CALCULATOR", os.getenv("RATIO_CALCULATOR", ""), default=False),
        embedding_device=_require_choice("EMBEDDING_DEVICE", os.getenv("EMBEDDING_DEVICE", "").strip().lower() or device, _VALID_DEVICES),
        resolver=_require_choice("RESOLVER", os.getenv("RESOLVER", "legacy").strip().lower(), {"legacy", "v2"}),
        sample_data=sample_data,
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings singleton. Tests that need a fresh read after changing
    the environment should call get_settings.cache_clear() first."""
    return load_settings()


def resolve_device(requested: str) -> str:
    """Translate a requested device ("auto"/"cuda"/"cpu") into an actual
    torch device string. Imports torch lazily so importing src.config never
    pulls in torch/CUDA initialization.

    "cuda" is returned as-is even if CUDA turns out to be unavailable - the
    resulting torch call fails loudly and specifically at that point, rather
    than this function silently downgrading an explicit request to CPU.
    """
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        return "cuda"
    if requested == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    raise ConfigError(f"DEVICE={requested!r} is invalid. Expected one of: {sorted(_VALID_DEVICES)}")
