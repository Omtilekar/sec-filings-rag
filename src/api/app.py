"""Task 4.10 - FastAPI application factory.

    def create_app(*, dependencies=None, settings=None, request_id_factory=None) -> FastAPI

Importing this module (or calling `create_app()`) never loads the BGE
model, never opens LanceDB, never connects to `xbrl.duckdb` - real
production dependencies are constructed lazily, once, inside the app's
`lifespan`, and only when the caller did not inject a fake
`dependencies` object. This is what lets portable tests construct the
app and exercise every endpoint with zero GPU/model/index/network
dependency.

Local run (real dependencies, loopback only, single process):

    python -m src.api.local_server --port 8000

That entrypoint refuses any non-loopback --host. Do NOT bind 0.0.0.0 or put a reverse proxy in front: the B7u3 request boundary supports
single-user loopback deployment only (see internal note GROUP3_B7U3_EXECUTION_BOUNDARY_DESIGN). If you run uvicorn yourself, use
--host 127.0.0.1 and no --workers; the boundary still rejects non-loopback clients, but it is not a public-deployment control.

Development-only, with auto-reload (never use --reload in production):

    python -m uvicorn src.api.app:create_app --factory --host 127.0.0.1 --reload
"""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.config import get_settings
from src.generation.provider import GenerationError
from src.logging_utils import get_logger, log_event

from src.guards.input import check_input

from .query_contract import CONTRACT_VERSION, NARRATIVE_YEARS, ContractEngine, body_has_source, public_code, scope_statement
from .request_boundary import PLAN_HEADER, SESSION_PATH, BoundaryConfig, RequestBoundary, RequestBoundaryMiddleware, short_ref, task_hash
from .schemas import ExecuteResponse, HealthResponse, PrepareResponse, QueryRequest, QueryResponse, StatusResponse, WorkbenchExecuteResponse
from .service import OUTPUT_POLICY_DEFAULT, OUTPUT_POLICY_WORKBENCH, execute_authorized, handle_query, split_question_parts, workbench_outcome_kind
from .workbench_catalogue import LazyWorkbenchCatalogue, WorkbenchCatalogue
from .insights import chart_xbrl, compare_xbrl, dashboard_overview, evidence_detail, evaluation_dashboard, coverage_dashboard, verify_claims

log = get_logger(__name__)

# Task 4.12 - local project showcase + query UI, served as static files.
# Resolved relative to this module's own file, never the process's working
# directory, so `uvicorn src.api.app:create_app` works from any launch
# directory. Reading this constant performs no filesystem I/O.
STATIC_DIR = Path(__file__).resolve().parent / "static"


QUERY_CONTRACTS = ("legacy", "confirmed_scope_v1", "workbench_v1")
WORKBENCH_CONTRACT = "workbench_v1"          # B7u4: confirmed_scope_v1 + output policy v2 + read-only catalogue/coverage routes. Opt-in; never the default.
CATALOGUE_PATH = Path(__file__).resolve().parents[2] / "configs" / "group3_entity_catalogue_v1.json"
INVENTORY_PATH = Path(__file__).resolve().parents[2] / "configs" / "group3_dense_coverage_inventory_v1.json"


DEFAULT_REQUEST_BOUNDARY = "enforce"        # read at call time; tests/conftest.py overrides it for an explicit, named list of below-the-boundary test modules only


def _resolve_boundary(request_boundary, dependencies) -> RequestBoundary | None:
    """B7u3a: the boundary is ON unless a caller says "off" in so many words. Injecting dependencies never changes that, and "off" is refused on the
    real-deployment build path (`dependencies is None`), so uvicorn --factory / local_server can never run without it."""
    if request_boundary is None:
        request_boundary = DEFAULT_REQUEST_BOUNDARY
    if isinstance(request_boundary, RequestBoundary):
        return request_boundary
    if isinstance(request_boundary, BoundaryConfig):
        return RequestBoundary(request_boundary)
    if request_boundary == "enforce":
        return RequestBoundary()
    if request_boundary == "off":
        if dependencies is None:
            raise ValueError("request_boundary='off' is test-only and is refused when real dependencies are built (dependencies=None)")
        log.warning("request boundary DISABLED (request_boundary='off'): test-only; execution routes accept unauthenticated requests")
        return None
    raise ValueError(f"request_boundary must be 'enforce', 'off' (test-only), a RequestBoundary or a BoundaryConfig, got {request_boundary!r}")


def _running_index_identity(deps) -> dict | None:
    """Identity, table version and LIVE row count of the index the app is ACTUALLY serving (for inventory freshness). All three are metadata reads on the opened table
    handle (no vector column, no scan). None when identity or version cannot be established; `row_count` is None when only the count is unreadable, which the
    inventory binding treats as a mismatch (fail closed)."""
    runtime = getattr(deps, "dense_runtime", None)
    table = getattr(deps, "_lancedb_table", None)
    identity = runtime["dense_index_identity_hash"] if isinstance(runtime, dict) and "dense_index_identity_hash" in runtime else None
    try:
        version = getattr(table, "version", None)
        if callable(version):
            version = version()
    except Exception:  # noqa: BLE001 - an unreachable handle is "cannot verify", never a crash and never a guess
        return None
    if not identity or version is None:
        return None
    try:
        row_count = int(table.count_rows())
    except Exception:  # noqa: BLE001
        row_count = None
    return {"index_identity_hash": identity, "table_version": version, "row_count": row_count}


def create_app(*, dependencies=None, settings=None, request_id_factory=None, query_contract: str = "legacy", request_boundary=None, workbench_catalogue=None) -> FastAPI:
    """`dependencies`: a `src.api.dependencies.ProductionDependencies`-shaped
    object (duck-typed: `.generator`, `.gazetteer`, `.registry`,
    `.xbrl_index`, and a `.status_snapshot()` method), or a test fake with
    the same shape. `None` (the real-deployment default) builds real
    dependencies inside the lifespan via
    `src.api.dependencies.build_production_dependencies()` - imported
    lazily, right here, so a portable test that always injects a fake
    never triggers that import chain (embeddings/LanceDB/duckdb) at all.

    `settings` defaults to `src.config.get_settings()` (cheap - no
    filesystem/network I/O). `request_id_factory` defaults to
    `uuid.uuid4`; injectable for deterministic tests.

    `request_boundary` (B7u3/B7u3a): `None` (default) means "enforce" - the local request boundary is ON for every app, whether or not
    dependencies are injected. "off" is the single explicit, TEST-ONLY opt-out: it logs a warning, and it is refused when `dependencies is None`
    (real deployment). An in-process caller that injects its own dependencies can still pass "off"; that cannot be prevented inside one
    interpreter, so it must be visible at the call site. A `RequestBoundary` or `BoundaryConfig` enforces with that state/tuning. The boundary
    applies identically to the legacy and confirmed modes.
    """
    if query_contract not in QUERY_CONTRACTS:
        raise ValueError(f"query_contract must be one of {QUERY_CONTRACTS}, got {query_contract!r}")
    boundary = _resolve_boundary(request_boundary, dependencies)
    settings = settings or get_settings()
    request_id_factory = request_id_factory or (lambda: str(uuid.uuid4()))
    state: dict = {"deps": dependencies, "engine": None}
    workbench = query_contract == WORKBENCH_CONTRACT
    confirmed = query_contract in ("confirmed_scope_v1", WORKBENCH_CONTRACT)
    if workbench_catalogue is None:
        def _load_catalogue() -> WorkbenchCatalogue:
            deps_ = state["deps"]
            known = {int(c) for _n, c in deps_.gazetteer.entries()} if deps_ is not None and hasattr(deps_.gazetteer, "entries") else None
            return WorkbenchCatalogue.load(CATALOGUE_PATH, INVENTORY_PATH, identity_probe=lambda: _running_index_identity(state["deps"]), known_ciks=known)
        workbench_catalogue = LazyWorkbenchCatalogue(_load_catalogue)
    elif isinstance(workbench_catalogue, WorkbenchCatalogue):
        _fixed = workbench_catalogue
        workbench_catalogue = type("_Fixed", (), {"resolve": staticmethod(lambda: _fixed)})()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["deps"] is None:
            from .dependencies import build_production_dependencies
            from .scope import load_coverage_pairs
            state["deps"] = build_production_dependencies(settings)
            policy = getattr(state["deps"], "scope_policy", None)
            if policy is not None and policy.filtering_supported and policy.coverage_pairs is None:  # the sample brings its own
                runtime = state["deps"].dense_runtime or {}
                identity = runtime["dense_index_identity_hash"] if "dense_index_identity_hash" in runtime else None
                policy.coverage_pairs = load_coverage_pairs(INVENTORY_PATH, index_identity_hash=identity)
        try:
            yield
        finally:
            deps = state["deps"]
            close = getattr(deps, "close", None)
            if close is not None:
                close()

    app = FastAPI(title="SEC RAG Query Service", lifespan=lifespan)
    app.state.request_boundary = boundary
    if boundary is not None:
        app.add_middleware(RequestBoundaryMiddleware, boundary=boundary)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        # Liveness only - the process is running. Never touches `state`,
        # never fails just because the lifespan hasn't finished yet.
        return HealthResponse()

    @app.get("/status", response_model=StatusResponse)
    async def status_endpoint() -> StatusResponse:
        deps = state.get("deps")
        if deps is None:
            return StatusResponse(ready=False, dependencies={}, config={})
        snapshot = deps.status_snapshot()
        if confirmed:
            snapshot = {**snapshot, "config": {**snapshot["config"], "query_contract": WORKBENCH_CONTRACT if workbench else CONTRACT_VERSION}}
        retrieval_cache = snapshot["retrieval_cache"] if "retrieval_cache" in snapshot else None
        retrieval_security = snapshot["retrieval_security"] if "retrieval_security" in snapshot else None
        prompt_cache = snapshot["prompt_cache"] if "prompt_cache" in snapshot else None
        semantic_prompt_cache = snapshot["semantic_prompt_cache"] if "semantic_prompt_cache" in snapshot else None
        return StatusResponse(
            ready=True,
            dependencies=snapshot["dependencies"],
            config=snapshot["config"],
            retrieval_cache=retrieval_cache,
            retrieval_security=retrieval_security,
            prompt_cache=prompt_cache,
            semantic_prompt_cache=semantic_prompt_cache,
        )

    # Read-only showcase/workbench APIs are intentionally excluded from the
    # public OpenAPI contract. They expose aggregate diagnostics and never
    # widen query scope or start a provider call.
    @app.get("/dashboard/overview", include_in_schema=False)
    async def dashboard_overview_endpoint() -> JSONResponse:
        return JSONResponse(content=dashboard_overview(state.get("deps")))

    @app.get("/dashboard/evaluation", include_in_schema=False)
    async def dashboard_evaluation_endpoint() -> JSONResponse:
        return JSONResponse(content=evaluation_dashboard())

    @app.get("/dashboard/coverage", include_in_schema=False)
    async def dashboard_coverage_endpoint() -> JSONResponse:
        return JSONResponse(content=coverage_dashboard(state.get("deps")))

    @app.get("/evidence", include_in_schema=False)
    async def evidence_endpoint(citation: str = "") -> JSONResponse:
        return JSONResponse(content=evidence_detail(citation))

    @app.post("/verify/claims", include_in_schema=False)
    async def verify_claims_endpoint(request: Request) -> JSONResponse:
        return JSONResponse(content=verify_claims(await read_json(request), state.get("deps")))

    @app.post("/dashboard/compare", include_in_schema=False)
    async def compare_xbrl_endpoint(request: Request) -> JSONResponse:
        return JSONResponse(content=compare_xbrl(await read_json(request), state.get("deps")))

    @app.post("/query", response_model=QueryResponse)
    async def query(request: QueryRequest) -> QueryResponse:
        request_id = request_id_factory()
        deps = state["deps"]
        start = time.perf_counter()
        if confirmed:
            # confirmed_scope_v1: unrestricted prose is never executable. Security checks still run first; the legacy router is not called.
            guard = check_input(request.question, max_length=settings.input_guard_max_length, require_domain_signal=False)
            code = guard.reason_code if not guard.allowed else public_code("confirmation_required")
            if guard.allowed and get_engine().source_advice(request.question):          # B7n: financial-recommendation framing is refused like other advice
                code = "advice_request_detected"
            log_event(log, logging.INFO, "request_completed", request_id=request_id, route=None, status="rejected", reason_code=code, scope="confirmation_required",
                      citation_count=0, elapsed_ms=round((time.perf_counter() - start) * 1000, 1))
            return QueryResponse(status="rejected", answer=None, citations=[], route=None, reason_code=code, request_id=request_id)
        chart = chart_xbrl(request.question, deps)
        if chart is not None:
            elapsed_ms = (time.perf_counter() - start) * 1000
            status = chart["status"]
            route = "structured_xbrl_chart" if status == "answered" else None
            log_event(log, logging.INFO, "request_completed", request_id=request_id, route=route,
                      status=status, reason_code=chart["reason_code"], scope="chart_intent",
                      citation_count=len(chart["citations"]), elapsed_ms=round(elapsed_ms, 1))
            return JSONResponse(content={
                "status": status, "answer": chart["answer"], "citations": chart["citations"],
                "route": route, "reason_code": chart["reason_code"], "request_id": request_id,
                "chart": chart["chart"],
            })
        parts = split_question_parts(request.question)
        if len(parts) > 1:
            part_results = []
            citations = []
            for part in parts:
                part_outcome = handle_query(
                    part, max_length=settings.input_guard_max_length,
                    generator=deps.generator, gazetteer=deps.gazetteer,
                    registry=deps.registry, xbrl_index=deps.xbrl_index,
                    scope_policy=getattr(deps, "scope_policy", None),
                    concept_resolver=getattr(deps, "concept_resolver", None),
                    ratio_calculator=getattr(deps, "ratio_calculator", None),
                    xbrl_con=getattr(deps, "_xbrl_con", getattr(deps, "xbrl_con", None)),
                )
                citations.extend(c for c in part_outcome.citations if c not in citations)
                part_results.append({"question": part, "status": part_outcome.status, "answer": part_outcome.answer,
                                     "citations": part_outcome.citations, "route": part_outcome.route,
                                     "reason_code": part_outcome.reason_code})
            status = "answered" if all(item["status"] == "answered" for item in part_results) else "rejected"
            answer = "\n\n".join(f"Part {index}: {item['answer']}" for index, item in enumerate(part_results, 1) if item["answer"])
            return JSONResponse(content={"status": status, "answer": answer or None, "citations": citations,
                                         "route": "multi_part", "reason_code": None if status == "answered" else "multi_part_partial",
                                         "request_id": request_id, "parts": part_results})
        outcome = handle_query(
            request.question, max_length=settings.input_guard_max_length,
            generator=deps.generator, gazetteer=deps.gazetteer,
            registry=deps.registry, xbrl_index=deps.xbrl_index,
            scope_policy=getattr(deps, "scope_policy", None),
            concept_resolver=getattr(deps, "concept_resolver", None),
            ratio_calculator=getattr(deps, "ratio_calculator", None),
            xbrl_con=getattr(deps, "_xbrl_con", getattr(deps, "xbrl_con", None)),
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        log_event(
            log, logging.INFO, "request_completed", request_id=request_id, route=outcome.route,
            status=outcome.status, reason_code=outcome.reason_code, scope=outcome.scope,
            citation_count=len(outcome.citations), elapsed_ms=round(elapsed_ms, 1),
        )
        return QueryResponse(
            status=outcome.status, answer=outcome.answer, citations=outcome.citations,
            route=outcome.route, reason_code=outcome.reason_code, request_id=request_id,
        )

    def get_engine() -> ContractEngine:
        if state["engine"] is None:
            deps = state["deps"]
            ext = getattr(getattr(deps, "scope_policy", None), "_extractor", None)
            state["engine"] = ContractEngine(gazetteer=deps.gazetteer, registry=deps.registry, concept_resolver=getattr(deps, "concept_resolver", None),
                                             extractor=ext, max_source_length=settings.input_guard_max_length)
        return state["engine"]

    async def read_json(request: Request):
        try:
            return await request.json()
        except Exception:
            return None

    if confirmed:
        @app.post("/query/prepare", response_model=PrepareResponse)
        async def query_prepare(request: Request, response: Response) -> PrepareResponse:
            """Suggest and validate a scoped task. Reads only the loaded registry; never XBRL facts, retrieval, the cache or generation."""
            request_id = request_id_factory()
            out = get_engine().prepare(await read_json(request))
            plan_ref = None
            if boundary is not None and out["status"] == "ready":
                # B7u3: a ready preview mints a server-side, session-bound, single-use plan. The client carries only its opaque id (header).
                plan_id = boundary.plans.create(request.state.b7u3_session, out["confirmation_digest"], task_hash(out["canonical_task"]))
                response.headers[PLAN_HEADER] = plan_id
                response.headers["Cache-Control"] = "no-store"
                plan_ref = short_ref(plan_id)
            log_event(log, logging.INFO, "scope_prepared", request_id=request_id, status=out["status"], reasons=",".join(out["reasons"])[:200], flags=len(out["flags"]), plan_ref=plan_ref)
            return PrepareResponse(request_id=request_id, **out)

        @app.post("/query/execute", response_model=WorkbenchExecuteResponse if workbench else ExecuteResponse)
        async def query_execute(request: Request, response: Response) -> ExecuteResponse:
            """Execute exactly the confirmed scoped task. Authorization precedes every cache, lookup, search and provider call."""
            request_id = request_id_factory()
            deps = state["deps"]
            body = await read_json(request)
            start = time.perf_counter()

            def respond(**fields):
                """The workbench's responses carry `outcome_kind`; confirmed_scope_v1 responses are exactly as before."""
                if workbench:
                    return WorkbenchExecuteResponse(**fields)
                fields.pop("outcome_kind", None)
                return ExecuteResponse(**fields)

            def refuse(code: str, scope: str) -> ExecuteResponse:
                log_event(log, logging.INFO, "request_completed", request_id=request_id, route=None, status="rejected", reason_code=code, scope=scope, citation_count=0,
                          elapsed_ms=round((time.perf_counter() - start) * 1000, 1))
                return respond(status="rejected", answer=None, citations=[], route=None, reason_code=code, request_id=request_id, outcome_kind="rejected")

            authorized, reasons = get_engine().authorize(body)
            if authorized is None:
                return refuse(public_code(reasons[0]), "authorization_refused")
            policy = getattr(deps, "scope_policy", None)
            if policy is None or not getattr(policy, "filtering_supported", False):
                return refuse(public_code("execution_unavailable"), "executor_unavailable")
            plan = None
            if boundary is not None:
                # B7u3: digest equality is only a stale-content check. Execution additionally needs a server-issued plan bound to this session
                # and this exact digest, consumed atomically here; nothing below this block runs for any other outcome.
                plan_header = request.headers[PLAN_HEADER] if PLAN_HEADER in request.headers else None
                code, plan = boundary.plans.begin(plan_header, request.state.b7u3_session, authorized.digest)
                if code == "replay":
                    response.headers["X-Execution-Id"], response.headers["X-Execution-Replay"] = plan.execution_id, "true"
                    log_event(log, logging.INFO, "execution_replayed", request_id=request_id, plan_ref=short_ref(plan.plan_id), execution_ref=short_ref(plan.execution_id), task_hash=plan.task_hash[:12])
                    return respond(**{**plan.result, "request_id": request_id})
                if code in ("execution_in_progress", "execution_outcome_unknown"):
                    return JSONResponse(status_code=409, content={"status": "error", "error": code}, headers={"Retry-After": "2", "Cache-Control": "no-store"})
                if code != "ok":
                    return refuse(code, "plan_refused")
            try:
                outcome = execute_authorized(authorized, generator=deps.generator, xbrl_index=deps.xbrl_index, corpus_years=NARRATIVE_YEARS,
                                             output_policy=OUTPUT_POLICY_WORKBENCH if workbench else OUTPUT_POLICY_DEFAULT)
            except BaseException:
                if plan is not None:
                    boundary.plans.fail(plan)
                raise
            has_source = body_has_source(body)
            log_event(log, logging.INFO, "request_completed", request_id=request_id, route=outcome.route, status=outcome.status, reason_code=outcome.reason_code, scope=outcome.scope,
                      citation_count=len(outcome.citations), elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
                      plan_ref=short_ref(plan.plan_id) if plan else None, execution_ref=short_ref(plan.execution_id) if plan else None, task_hash=plan.task_hash[:12] if plan else None)
            result = respond(status=outcome.status, answer=outcome.answer, citations=outcome.citations, route=outcome.route, reason_code=outcome.reason_code, request_id=request_id,
                             accepted_task=authorized.to_canonical(), scope_statement=scope_statement(authorized, has_source=has_source),
                             outcome_kind=workbench_outcome_kind(outcome))
            if plan is not None:
                boundary.plans.finish(plan, result.model_dump())
                response.headers["X-Execution-Id"], response.headers["X-Execution-Replay"] = plan.execution_id, "false"
            return result

    if workbench:
        @app.get("/workbench/catalogue/search", include_in_schema=False)
        async def workbench_search(q: str = "") -> JSONResponse:
            """Read-only candidate list from the offline catalogue. No retrieval, XBRL, cache, provider or index call; the catalogue is loaded once."""
            return JSONResponse(content=workbench_catalogue.resolve().search(q), headers={"Cache-Control": "no-store"})

        @app.get("/workbench/catalogue/coverage", include_in_schema=False)
        async def workbench_coverage(cik: int, fy: int | None = None) -> JSONResponse:
            """Three-state, per-source coverage for one CIK (and optionally one FY) from the offline inventory; unverified unless the inventory matches the running index."""
            return JSONResponse(content=workbench_catalogue.resolve().coverage(cik, fy), headers={"Cache-Control": "no-store"})

    if boundary is not None:
        @app.post(SESSION_PATH, include_in_schema=False)
        async def issue_session() -> JSONResponse:
            """Issue a per-process local session capability. Host/Origin/loopback checks already ran in the middleware; a hostile page can neither
            send this request (its Origin is rejected) nor read the reply (no CORS headers are ever sent)."""
            token, err = boundary.sessions.issue()
            if err:
                return JSONResponse(status_code=429, content={"status": "error", "error": err}, headers={"Retry-After": "60", "Cache-Control": "no-store"})
            return JSONResponse(content={"token": token, "expires_in": int(boundary.cfg.session_ttl_s)}, headers={"Cache-Control": "no-store"})

    @app.exception_handler(GenerationError)
    async def generation_error_handler(_request: Request, exc: GenerationError) -> JSONResponse:
        # Reuses Task 4.6's provider-neutral error type unchanged - never
        # special-cases OpenRouter/Ollama here. Never leaks the exception
        # message (it could, in principle, echo request details) - a
        # bounded, stable public message only.
        log_event(log, logging.ERROR, "provider_error", exception_type=type(exc).__name__)
        return JSONResponse(status_code=503, content={"status": "error", "detail": "generation provider unavailable"})

    @app.exception_handler(Exception)
    async def unexpected_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        # Never a raw traceback, never the exception message (could
        # contain a local path or internal detail) - only the type name,
        # safe to log.
        log_event(log, logging.ERROR, "unexpected_error", exception_type=type(exc).__name__)
        return JSONResponse(status_code=500, content={"status": "error", "detail": "internal server error"})

    # Task 4.12b - client-side-routed pages of the same single-page app.
    # Each of these paths must return the identical index.html shell (the
    # in-page router in app.js then shows the right view from
    # location.pathname) so a hard refresh or a shared link to e.g.
    # /architecture works exactly like navigating there from the sidebar.
    # include_in_schema=False keeps openapi.json's path set unchanged at
    # exactly {"/health", "/status", "/query"} - these are not API
    # endpoints, just alternate entry points into the same static shell.
    @app.get("/architecture", include_in_schema=False)
    @app.get("/experiments", include_in_schema=False)
    @app.get("/data", include_in_schema=False)
    @app.get("/evaluation", include_in_schema=False)
    @app.get("/roadmap", include_in_schema=False)
    async def spa_page() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    # Mounted LAST, after every API route above (including the SPA page
    # routes) and after FastAPI's own __init__-time /docs, /redoc,
    # /openapi.json routes. Starlette matches routes in registration order
    # and returns the first match, so this catch-all "/" mount can never
    # shadow an API path or the Swagger/OpenAPI routes - it only ever
    # serves a request that none of those already claimed. html=True
    # serves static/index.html for "/" and any other directory-shaped
    # request, and also serves the real static assets (styles.css, app.js,
    # project-data.js) by their real filenames.
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return app


__all__ = ["create_app"]
