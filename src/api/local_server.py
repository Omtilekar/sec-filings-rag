"""B7u3 - loopback-only local entrypoint.

    python -m src.api.local_server [--port 8000] [--query-contract legacy|confirmed_scope_v1|workbench_v1]

Refuses any non-loopback --host (fail closed), runs a single process (the session and plan stores are process-local, so multiple workers
are unsupported and would reject each other's tokens), disables proxy-header trust and the Server banner, and enforces the request boundary.
Not a public-deployment entrypoint.
"""

from __future__ import annotations

import argparse
import sys

from .request_boundary import validate_bind_host


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Loopback-only SEC RAG query service (single user, single process).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--query-contract", default="legacy", choices=("legacy", "confirmed_scope_v1", "workbench_v1"))
    args = ap.parse_args(argv)
    try:
        host = validate_bind_host(args.host)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    import uvicorn

    from .app import create_app

    app = create_app(query_contract=args.query_contract, request_boundary="enforce")
    if app.state.request_boundary is None:                       # defence in depth: never serve without the boundary
        print("error: request boundary is not active; refusing to start", file=sys.stderr)
        return 2
    uvicorn.run(app, host=host, port=args.port, workers=1, proxy_headers=False, server_header=False, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
