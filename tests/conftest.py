"""Shared fixtures for the Phase 0 foundation test suite.

Test isolation notes:
  - src.config.get_settings and src.storage.get_storage are both
    functools.lru_cache-cached singletons. Any test that changes an
    environment variable affecting them must call the relevant
    .cache_clear() itself after monkeypatching - the autouse fixture below
    only guarantees a clean cache *between* tests, not mid-test.
  - Python's logging module is process-global. The autouse logging fixture
    snapshots and restores the root logger's handler list and level around
    every test, so tests may freely call configure_logging() without
    leaking state into unrelated tests or files.
"""

from __future__ import annotations

import io
import logging
import shutil

import pytest

from src.config import get_settings
from src.logging_utils import _HANDLER_NAME, configure_logging
from src.storage import get_storage


@pytest.fixture(autouse=True)
def _reset_config_and_storage_caches():
    get_settings.cache_clear()
    get_storage.cache_clear()
    yield
    get_settings.cache_clear()
    get_storage.cache_clear()


@pytest.fixture(autouse=True)
def _reset_logging_state():
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    original_level = root.level
    yield
    root.handlers = original_handlers
    root.setLevel(original_level)


@pytest.fixture
def log_capture():
    """configure_logging(level) then redirect the project's console handler
    to an in-memory buffer, returned for the test to inspect. A fresh
    handler is created per test (see _reset_logging_state above), so this
    never bleeds output between tests."""

    def _capture(level: str = "INFO") -> io.StringIO:
        configure_logging(level)
        root = logging.getLogger()
        handler = next(h for h in root.handlers if getattr(h, "name", None) == _HANDLER_NAME)
        buf = io.StringIO()
        handler.stream = buf
        return buf

    return _capture


@pytest.fixture(scope="session", autouse=True)
def _cleanup_artifacts_dir_if_created_by_tests():
    """artifacts/ should not exist before this suite runs (Task 0.7:
    nothing creates it implicitly). If storage tests create it via explicit
    ensure_dir() calls, remove it again at the end of the session so the
    repository returns to its pre-test state - mirroring the manual
    cleanup discipline used during Task 0.7's own verification."""
    storage = get_storage()
    pre_existing = storage.artifacts_root.exists()
    yield
    if not pre_existing and storage.artifacts_root.exists():
        shutil.rmtree(storage.artifacts_root, ignore_errors=True)


# --- B7u3a: request-boundary default for tests ---------------------------------------------------------------------------------------------------------
# The application now enforces its local request boundary by default (src.api.app.DEFAULT_REQUEST_BOUNDARY == "enforce"), with or without injected
# dependencies. The modules below were written before that boundary existed. They test routing, scope, guard, output or UI-serving logic with injected
# fakes through a plain TestClient, i.e. BELOW the HTTP request boundary, and none of them asserts anything about it. Rather than edit each (one is the frozen
# B7t proposal-policy file), this table gives exactly these modules the explicit test-only default "off". Everything not listed - including every
# test_b7u3* / test_b7u3a* module and the cache integration test - runs with the real default. Add a module here only with a reason, never to hide a failure.
BELOW_BOUNDARY_MODULES = {
    "test_api_app": "app factory/endpoint wiring with fakes",
    "test_api_local_integration": "local-data integration with injected dependencies",
    "test_api_metadata_routing": "metadata routing through /query with fakes",
    "test_b6_routing_integration": "B6 routing integration with fakes",
    "test_b7a_empty_evidence": "empty-evidence abstention with fakes",
    "test_b7k_proposal_diagnostics": "B7k proposal diagnostics (prepare) with fakes",
    "test_b7k_strict_form_contract": "B7k strict form contract with fakes",
    "test_b7n_output_integrity": "B7n output integrity with fakes",
    "test_b7n_proposal_semantics": "B7n proposal semantics with fakes",
    "test_b7p_proposal_quality": "B7p proposal quality with fakes",
    "test_b7r_deterministic_proposal_and_guard": "B7r proposal/guard repair with fakes",
    "test_b7t_proposal_policy": "B7t proposal policy (38 known failures) - file deliberately left byte-identical",
    "test_confirmed_query_api": "confirmed_scope_v1 executor/contract behaviour with spies; boundary covered in test_b7u3*",
    "test_production_retriever": "production retriever wiring with fakes",
    "test_static_ui": "static asset serving",
}


@pytest.fixture(autouse=True, scope="module")
def _request_boundary_default_for_below_boundary_modules(request):
    # Module scope on purpose: several of these modules build their app inside a scope="module" fixture, which runs before any function-scoped fixture.
    if request.module.__name__.rsplit(".", 1)[-1] in BELOW_BOUNDARY_MODULES:
        import src.api.app as app_module

        mp = pytest.MonkeyPatch()
        mp.setattr(app_module, "DEFAULT_REQUEST_BOUNDARY", "off")
        yield
        mp.undo()
    else:
        yield
