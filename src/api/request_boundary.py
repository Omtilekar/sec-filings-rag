"""B7u3 - local-only execution request boundary shared by the legacy and confirmed query modes.

Design: project_plan/GROUP3_B7U3_EXECUTION_BOUNDARY_DESIGN.md. Standard library only; no new dependency.

What this is: a pure-ASGI middleware that runs BEFORE any route handler (so a rejected request can touch no retriever, XBRL index, cache or
provider), a per-process session store, a bounded server-side plan store (single-use, idempotent confirmation) and small rate/concurrency limits.

What this is NOT: authentication of a person, protection against another process or user on the same machine, a multi-worker design, or
a public-deployment control. The client address check (loopback only) and the Host check are the controls against network and DNS-rebinding
callers; the session capability and Origin check are the controls against hostile web pages. `Origin` and `Host` are forgeable by non-browser
clients and are never treated as authentication on their own. A SHA-256 confirmation digest is a stale-content checksum, not a credential.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import secrets
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

LOOPBACK_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "[::1]"})
EXECUTION_PATHS = frozenset({"/query", "/query/execute"})            # may reach dense / XBRL / provider
GUARDED_PATHS = frozenset({"/query", "/query/prepare", "/query/execute"})
SESSION_PATH = "/session"
SESSION_HEADER, PLAN_HEADER = "x-session-token", "x-plan-id"


@dataclass
class BoundaryConfig:
    max_body_bytes: int = 64 * 1024
    max_json_depth: int = 12
    session_ttl_s: float = 8 * 3600
    max_sessions: int = 16
    session_issue_per_min: int = 20
    plan_ttl_s: float = 600
    max_plans: int = 256
    max_pending_per_session: int = 16
    execution_timeout_s: float = 300
    exec_per_min: int = 30                   # legacy /query + /query/execute, per session
    prepare_per_min: int = 120
    max_inflight_exec: int = 4
    require_loopback_client: bool = True
    allowed_hostnames: frozenset = LOOPBACK_HOSTNAMES
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)


# ------------------------------------------------------------------ parsing helpers

class DuplicateKey(ValueError):
    pass


def _no_dups(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise DuplicateKey(k)
        out[k] = v
    return out


def _reject_constant(name):
    raise ValueError(name)


def depth_within(raw: bytes, limit: int) -> bool:
    """True when brackets nest no deeper than `limit` (string contents ignored). Runs before json.loads so deep input never recurses."""
    depth, in_str, esc = 0, False, False
    for b in raw:
        if in_str:
            if esc:
                esc = False
            elif b == 0x5C:
                esc = True
            elif b == 0x22:
                in_str = False
        elif b == 0x22:
            in_str = True
        elif b in (0x7B, 0x5B):
            depth += 1
            if depth > limit:
                return False
        elif b in (0x7D, 0x5D):
            depth -= 1
    return True


def parse_json_body(raw: bytes, max_depth: int):
    """-> (value, error_code). Strict UTF-8 (a BOM is invalid), bounded depth, duplicate keys at any depth rejected, NaN/Infinity rejected."""
    try:
        text = raw.decode("utf-8", "strict")
    except UnicodeDecodeError:
        return None, "invalid_encoding"
    if not depth_within(raw, max_depth):
        return None, "json_too_deep"
    try:
        value = json.loads(text, object_pairs_hook=_no_dups, parse_constant=_reject_constant)
    except DuplicateKey:
        return None, "duplicate_key"
    except (ValueError, RecursionError):
        return None, "invalid_json"
    if not isinstance(value, dict):
        return None, "json_not_object"
    return value, None


def parse_host(value: str | None) -> str | None:
    """Lower-cased hostname of a Host header (port stripped); None when malformed."""
    if not value or any(c in value for c in " /\\@?#"):
        return None
    v = value.strip().lower()
    if v.startswith("["):
        end = v.find("]")
        if end < 0:
            return None
        rest = v[end + 1:]
        if rest and not (rest[0] == ":" and rest[1:].isdigit()):
            return None
        return v[:end + 1]
    if v.count(":") > 1:
        return None
    name, _, port = v.partition(":")
    if _ and not port.isdigit():
        return None
    return name or None


def is_loopback_ip(addr) -> bool:
    if not isinstance(addr, str):
        return False
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return (getattr(ip, "ipv4_mapped", None) or ip).is_loopback


def validate_bind_host(host: str) -> str:
    """Fail closed: only a loopback address or 'localhost' may be bound by the local server entrypoint."""
    if host == "localhost" or is_loopback_ip(host):
        return host
    raise ValueError(f"refusing to bind {host!r}: the execution boundary supports loopback-only deployment (127.0.0.1 / ::1 / localhost)")


# ------------------------------------------------------------------ sessions, plans, limits

def _h(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SessionStore:
    """Per-process, in-memory capabilities. Only a SHA-256 of each token is kept. Lost on restart by design (fails closed)."""

    def __init__(self, cfg: BoundaryConfig):
        self.cfg, self._s, self._lock, self._issued = cfg, {}, threading.Lock(), deque()

    def issue(self) -> tuple[str | None, str | None]:
        now = self.cfg.clock()
        with self._lock:
            while self._issued and now - self._issued[0] > 60:
                self._issued.popleft()
            if len(self._issued) >= self.cfg.session_issue_per_min:
                return None, "rate_limited"
            self._issued.append(now)
            for k in [k for k, exp in self._s.items() if exp <= now]:
                del self._s[k]
            while len(self._s) >= self.cfg.max_sessions:
                del self._s[min(self._s, key=self._s.get)]            # evict the soonest-to-expire
            token = secrets.token_urlsafe(32)
            self._s[_h(token)] = now + self.cfg.session_ttl_s
            return token, None

    def validate(self, token: str | None) -> str | None:
        """-> opaque session id (hash) or None."""
        if not isinstance(token, str) or not 16 <= len(token) <= 128:
            return None
        sid, now = _h(token), self.cfg.clock()
        with self._lock:
            exp = self._s.get(sid)
            if exp is None:
                return None
            if exp <= now:
                del self._s[sid]
                return None
        return sid


@dataclass
class Plan:
    plan_id: str
    session: str
    digest: str
    task_hash: str
    created: float
    expires: float
    state: str = "prepared"                 # prepared -> executing -> done | failed
    execution_id: str | None = None
    started: float | None = None
    result: dict | None = None


class PlanStore:
    """Server-issued, session-bound, single-use confirmations. `begin` is the only transition into execution and is atomic under one lock."""

    def __init__(self, cfg: BoundaryConfig):
        self.cfg, self._p, self._lock = cfg, {}, threading.Lock()

    def _purge(self, now):
        for k in [k for k, p in self._p.items() if p.expires <= now and p.state != "executing"]:
            del self._p[k]

    def create(self, session: str, digest: str, task_hash: str) -> str:
        now = self.cfg.clock()
        with self._lock:
            self._purge(now)
            mine = sorted((p for p in self._p.values() if p.session == session and p.state == "prepared"), key=lambda p: p.created)
            for p in mine[: max(0, len(mine) - self.cfg.max_pending_per_session + 1)]:
                del self._p[p.plan_id]
            while len(self._p) >= self.cfg.max_plans:
                del self._p[min(self._p.values(), key=lambda p: p.created).plan_id]
            pid = secrets.token_urlsafe(24)
            self._p[pid] = Plan(pid, session, digest, task_hash, now, now + self.cfg.plan_ttl_s)
            return pid

    def begin(self, plan_id: str | None, session: str, digest: str) -> tuple[str, Plan | None]:
        """-> (code, plan). code: ok | replay | plan_required | plan_invalid | plan_expired | execution_in_progress | execution_outcome_unknown | execution_failed."""
        if not plan_id:
            return "plan_required", None
        now = self.cfg.clock()
        with self._lock:
            self._purge(now)
            p = self._p.get(plan_id) if isinstance(plan_id, str) else None
            if p is None:
                return "plan_invalid", None
            if p.session != session or p.digest != digest:
                return "plan_invalid", None
            if p.state == "done":
                return "replay", p
            if p.state == "failed":
                return "execution_failed", p
            if p.state == "executing":
                if now - (p.started or now) > self.cfg.execution_timeout_s:
                    return "execution_outcome_unknown", p
                return "execution_in_progress", p
            if p.expires <= now:
                return "plan_expired", None
            p.state, p.started, p.execution_id = "executing", now, uuid.uuid4().hex
            return "ok", p

    def finish(self, plan: Plan, result: dict) -> None:
        with self._lock:
            plan.result, plan.state = result, "done"

    def fail(self, plan: Plan) -> None:
        with self._lock:
            plan.state = "failed"           # consumed: the provider may or may not have been billed, so a retry needs a deliberate new preview

    def snapshot(self) -> dict:
        with self._lock:
            states = [p.state for p in self._p.values()]
        return {s: states.count(s) for s in ("prepared", "executing", "done", "failed")}


class Limits:
    def __init__(self, cfg: BoundaryConfig):
        self.cfg, self._w, self._inflight, self._lock = cfg, {}, 0, threading.Lock()

    def hit(self, session: str, bucket: str, per_min: int) -> int | None:
        """-> None if allowed, else seconds until the window frees."""
        now = self.cfg.clock()
        with self._lock:
            q = self._w.setdefault((session, bucket), deque())
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= per_min:
                return max(1, int(60 - (now - q[0])) + 1)
            q.append(now)
            return None

    def enter(self) -> bool:
        with self._lock:
            if self._inflight >= self.cfg.max_inflight_exec:
                return False
            self._inflight += 1
            return True

    def leave(self) -> None:
        with self._lock:
            self._inflight -= 1


class RequestBoundary:
    def __init__(self, cfg: BoundaryConfig | None = None):
        self.cfg = cfg or BoundaryConfig()
        self.sessions, self.plans, self.limits = SessionStore(self.cfg), PlanStore(self.cfg), Limits(self.cfg)


# ------------------------------------------------------------------ ASGI middleware

async def _reject(send, status: int, code: str, headers: list[tuple[bytes, bytes]] | None = None) -> None:
    body = json.dumps({"status": "error", "error": code}).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()), (b"cache-control", b"no-store"), *(headers or [])]})
    await send({"type": "http.response.body", "body": body})


def _headers(scope) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for k, v in scope.get("headers", []):
        out.setdefault(k.decode("latin-1").lower(), []).append(v.decode("latin-1"))
    return out


def _single(h, name):
    v = h.get(name)
    return v[0] if v and len(v) == 1 else None


class RequestBoundaryMiddleware:
    def __init__(self, app, boundary: RequestBoundary):
        self.app, self.boundary = app, boundary

    # each check is a separate method so tests can mutate one control at a time
    def check_peer(self, scope, h) -> str | None:
        cfg = self.boundary.cfg
        if cfg.require_loopback_client:
            client = scope.get("client")
            if not client or not is_loopback_ip(client[0]):
                return "client_not_loopback"
        host = parse_host(_single(h, "host"))
        if host is None or host not in cfg.allowed_hostnames:
            return "host_not_allowed"
        origin = h.get("origin")
        if origin is not None:
            if len(origin) != 1 or origin[0] != f"http://{_single(h, 'host')}":
                return "origin_not_allowed"                 # includes "null", other ports and other schemes
        # Sec-Fetch-Site guards STATE-CHANGING requests only. A cross-site top-level GET navigation (link, bookmark) to the static shell is legitimate and
        # harmless - a foreign page cannot read the response - and blocking it broke opening the UI (found by the B7u3a real-browser run).
        sfs = h.get("sec-fetch-site")
        if sfs is not None and scope.get("method") not in ("GET", "HEAD", "OPTIONS") and sfs[0].lower() not in ("same-origin", "none"):
            return "cross_site_request"
        return None

    def check_content_type(self, h) -> str | None:
        v = h.get("content-type")
        if not v or len(v) != 1:
            return "unsupported_media_type"
        parts = [p.strip() for p in v[0].split(";")]
        if parts[0].lower() != "application/json":
            return "unsupported_media_type"
        for p in parts[1:]:
            if p.lower().replace(" ", "") not in ("charset=utf-8", 'charset="utf-8"'):
                return "unsupported_media_type"
        return None

    def check_declared_length(self, h) -> str | None:
        cl = h.get("content-length")
        if cl is not None:
            if len(cl) != 1 or not cl[0].isdigit():
                return "invalid_content_length"
            if int(cl[0]) > self.boundary.cfg.max_body_bytes:
                return "body_too_large"
        return None

    def check_session(self, h) -> str | None:
        return self.boundary.sessions.validate(_single(h, SESSION_HEADER))

    async def read_body(self, receive) -> tuple[bytes | None, str | None]:
        limit, chunks, total = self.boundary.cfg.max_body_bytes, [], 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return None, "client_disconnected"
            total += len(msg.get("body", b""))
            if total > limit:
                return None, "body_too_large"
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body"):
                return b"".join(chunks), None

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        b, method, path = self.boundary, scope["method"], scope["path"]
        h = _headers(scope)
        err = self.check_peer(scope, h)
        if err:
            return await _reject(send, 403, err)
        guarded = method == "POST" and path in GUARDED_PATHS
        if not guarded:
            return await self.app(scope, receive, send)
        err = self.check_content_type(h)
        if err:
            return await _reject(send, 415, err)
        err = self.check_declared_length(h)
        if err:
            return await _reject(send, 413 if err == "body_too_large" else 400, err)
        sid = self.check_session(h)
        if not sid:
            return await _reject(send, 401, "session_invalid")
        is_exec = path in EXECUTION_PATHS
        wait = b.limits.hit(sid, "exec" if is_exec else "prepare", b.cfg.exec_per_min if is_exec else b.cfg.prepare_per_min)
        if wait is not None:
            return await _reject(send, 429, "rate_limited", [(b"retry-after", str(wait).encode())])
        if is_exec and not b.limits.enter():
            return await _reject(send, 429, "busy", [(b"retry-after", b"1")])
        try:
            raw, err = await self.read_body(receive)
            if err == "client_disconnected":
                return
            if err:
                return await _reject(send, 413, err)
            value, err = parse_json_body(raw, b.cfg.max_json_depth)
            if err:
                return await _reject(send, 400, err)
            scope.setdefault("state", {})["b7u3_session"] = sid
            sent = False

            async def replay():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return await receive()

            await self.app(scope, replay, send)
        finally:
            if is_exec:
                b.limits.leave()


def task_hash(canonical: dict) -> str:
    return hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def short_ref(value: str | None) -> str | None:
    """Log-safe reference to a capability (never the capability itself)."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8] if isinstance(value, str) and value else None
