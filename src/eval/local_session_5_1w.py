"""Task 5.1w - read-only local DEV session (production index + model) behind the audit-hook boundary.

Reuses the 5.1v mechanisms unchanged (`install_boundary`, `allow_existing_lancedb_noop`,
`open_chunk_table_read_only`, `open_live_production_retriever`). Python-level writes under
every protected root, any network operation and any open of the protected TEST file
raise. Not a sandbox for native code; the store inventory is compared before/after.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SLICE_LIMIT = 4096               # larger than any single-filing slice; a full slice is asserted below
OFFLINE_ENV = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK")
PRIOR_REPORT_DIRS = (
    "reports/rag_quality_freeze_5_1q", "reports/rag_quality_freeze_5_1q_final", "reports/rag_quality_local_dev_5_1s",
    "reports/rag_quality_windows_5_1t", "reports/rag_quality_windows_5_1t_recovery", "reports/rag_quality_lancedb_5_1u",
    "reports/rag_quality_baseline_5_1v", "reports/rag_quality_local_dev_receipts", "reports/rag_quality_benchmark_5_1r",
    "reports/rag_quality_authorization_5_1r",
)


class SessionError(RuntimeError):
    pass


def set_offline_env() -> None:
    for name in OFFLINE_ENV:
        os.environ[name] = "1"


def store_inventory(root: Path = ROOT) -> dict:
    """Size + mtime of every file in the production index directory and the XBRL DuckDB (metadata, not a byte hash)."""
    from src.retrieval.production import load_production_contract
    from src.storage import get_storage
    storage = get_storage()
    contract = load_production_contract(root)
    index = storage.index_dir_full(contract.phase_4_1_config_hash, contract.chunk_config_hash,
                                   contract.embedding_model, contract.embedding_model_revision)
    paths = [storage.xbrl_db, *index.rglob("*")]
    return {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths if p.is_file()}


def protected_roots(root: Path = ROOT, extra=()) -> list[Path]:
    from src.storage import get_storage
    storage = get_storage()
    return [storage.data_root, storage.artifacts_root, root / "eval_datasets", root / "configs", root / "results",
            *(root / p for p in PRIOR_REPORT_DIRS), *map(Path, extra)]


def protected_test_path() -> Path:
    from src.storage import get_storage
    return get_storage().artifacts_root / "eval/phase_2_4_test.json"


@dataclass
class ReadOnlySession:
    retriever: object
    table: object
    contract: object
    index_path: Path
    row_count: int
    inventory_before: dict

    @property
    def spec(self):
        return self.retriever._spec

    @property
    def model(self):
        return self.retriever._model

    def encode(self, text: str, *, prefix: str | None = None) -> np.ndarray:
        from src.embeddings.model_registry import VECTOR_DTYPE, encode_queries
        if prefix is None:
            return encode_queries(self.spec, self.model, [text], batch_size=1)[0]
        vec = self.model.encode([prefix + text], batch_size=1, normalize_embeddings=True, convert_to_numpy=True,
                                show_progress_bar=False)
        return vec.astype(VECTOR_DTYPE, copy=False)[0]

    def filtered_slice(self, vector, *, cik: int, fiscal_year: int) -> list:
        """Every chunk of the (cik, fiscal_year) slice, ranked by exact cosine to `vector` (read-only pre-filtered search)."""
        from src.index.lancedb_index import exact_cosine_search_filtered
        from src.index.lancedb_index_full import EMBEDDING_DIMENSION
        from src.retrieval.filtered import build_predicate
        from src.retrieval.production import to_production_results
        arrow = exact_cosine_search_filtered(self.table, vector, limit=SLICE_LIMIT, where=build_predicate(cik, fiscal_year),
                                             expected_dimension=EMBEDDING_DIMENSION)
        results = to_production_results(arrow)
        if len(results) >= SLICE_LIMIT:
            raise SessionError("filtered slice reached SLICE_LIMIT; it may be truncated")
        if any(r.cik != cik or r.fiscal_year != fiscal_year for r in results):
            raise SessionError("filtered search returned a row outside the requested scope")
        return results


def open_read_only_session(root: Path = ROOT, *, extra_protected=()) -> ReadOnlySession:  # pragma: no cover - needs GPU/index
    from src.eval.local_runtime_boundary import allow_existing_lancedb_noop, install_boundary
    from src.eval.retrieval_runner import open_live_production_retriever
    from src.index.lancedb_index_full import open_chunk_table_read_only, open_database
    from src.retrieval.production import load_production_contract, validate_production_table
    from src.storage import get_storage
    set_offline_env()
    before = store_inventory(root)
    install_boundary(protected_roots=protected_roots(root, extra_protected), protected_test=protected_test_path())
    contract = load_production_contract(root)
    path = get_storage().index_dir_full(contract.phase_4_1_config_hash, contract.chunk_config_hash,
                                        contract.embedding_model, contract.embedding_model_revision)
    with allow_existing_lancedb_noop(path, approved_root=path, approved_callers=(open_read_only_session.__code__,)):
        table = open_chunk_table_read_only(open_database(path))
        validate_production_table(table, contract)
        retriever = open_live_production_retriever(root, read_only=True)
    if store_inventory(root) != before:
        raise SessionError("store changed during read-only startup")
    return ReadOnlySession(retriever=retriever, table=retriever._table, contract=contract, index_path=path,
                           row_count=table.count_rows(), inventory_before=before)


__all__ = ["ReadOnlySession", "SessionError", "SLICE_LIMIT", "open_read_only_session", "store_inventory",
           "protected_roots", "protected_test_path", "set_offline_env"]
