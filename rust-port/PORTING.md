# Rust port and comparison record

## Scope

This is an incremental Rust port of the deterministic input boundary and the
lightweight HTTP contract. It is intentionally separate from the Python service
so the existing app remains runnable and remains the behavioral reference.

The repository scan found 837 Python files, about 128,974 Python code lines,
61,960 test lines, and C++ model-engine code. The migration recommendation is
hot paths only, not a big-bang rewrite.

## Ported behavior

| Python source | Rust implementation | Parity status |
| --- | --- | --- |
| `src/guards/input.py::check_input` | `src/lib.rs::check_input` | deterministic guard corpus |
| `src/router/understanding.py::normalize_query` | `src/lib.rs::normalize_query` | covered by unit tests |
| `src/api/app.py::GET /health` | `src/main.rs` | compatible response |
| `src/api/app.py::GET /status` | `src/main.rs` | shape-compatible, intentionally smaller dependency snapshot |
| `src/api/app.py::POST /query` guard rejection | `src/main.rs` and `query_response` | compatible for guard rejections |

## Not ported yet

The Rust service does not claim to replace dense retrieval, LanceDB, DuckDB/XBRL
serving, embedding models, Ollama/OpenRouter generation, the static UI, or the
full FastAPI request-boundary/session machinery. Those require separate ports
with golden and differential tests against real corpus fixtures.

## Verification commands

From this directory:

```powershell
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test
python .\compare_guard.py .\target\debug\guard-probe.exe
cargo riir diff --runs 1 --ignore-crlf
```

The comparison must report zero guard mismatches. Request IDs are not compared
because the Python service creates a fresh UUID for each request.

## Comparison dimensions

The migration report records: behavior/parity, unit and integration tests,
startup latency, request throughput, peak working set, binary size, container
footprint, dependency count, deployment complexity, security surface, and
feature completeness. A Rust win on CPU/memory does not imply that the model or
vector-store workload has been ported.

## License

The root project is MIT licensed. This companion port is MIT licensed as well.
