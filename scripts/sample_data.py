"""The small sample dataset: real filings and figures for 22 companies, so the app runs without the 100 GB build.

    python scripts/sample_data.py build     # sample/*.parquet -> sample/built/ (index + figures, a few seconds)
    python scripts/sample_data.py export    # maintainers only: cut sample/*.parquet out of the full local data

The passages, embeddings and figures are copied from the full build, not generated again. The one change is that embeddings are
stored as float16 to halve the download. `SAMPLE_DATA=true` makes the app read sample/built/ (see src/config.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SAMPLE_DIR = ROOT / "sample"
MANIFEST = "manifest.json"
TABLES = ("chunks", "facts", "submissions")

# cik -> fiscal years whose filing text is included. Figures cover 2016-2020 for every company listed.
FILINGS: dict[int, tuple[int, ...]] = {
    320193: (),               # Apple: figures only, the source corpus has no Apple text after 2015
    789019: (),              # Microsoft: figures only in the sample
    1652044: (),             # Alphabet/Google: figures only in the sample
    1800: (2019,),            # Abbott
    1467373: (2019,),         # Accenture
    796343: (2017,),          # Adobe
    1016169: (2012,),         # Antares Pharma
    6951: (2019,),            # Applied Materials
    93410: (2020,),           # Chevron
    909832: (2019, 2020),     # Costco
    27904: (2018,),           # Delta Air Lines
    1065088: (2017,),         # eBay
    40533: (2019,),           # General Dynamics
    1467858: (2020,),         # General Motors
    55785: (2019,),           # Kimberly-Clark
    1335258: (2019,),         # Live Nation
    1065280: (2017, 2020),    # Netflix
    353569: (2019,),          # Quidel
    829224: (2017, 2020),     # Starbucks
    1318605: (2018,),         # Tesla
    97476: (2017, 2020),      # Texas Instruments
    97745: (2020,),           # Thermo Fisher
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _index_dir(artifacts_root: Path) -> Path:
    from src.retrieval.production import load_production_contract
    from src.storage import StoragePaths

    c = load_production_contract(ROOT)
    paths = StoragePaths(repo_root=ROOT, data_root=artifacts_root.parent, artifacts_root=artifacts_root, results_root=ROOT / "results")
    return paths.index_dir_full(c.phase_4_1_config_hash, c.chunk_config_hash, c.embedding_model, c.embedding_model_revision)


def export(out: Path = SAMPLE_DIR) -> dict:
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.eval.tag_registry import get_registry
    from src.index.lancedb_index_full import EMBEDDING_DIMENSION, open_chunk_table, open_database
    from src.sql.ratio_calculator import DURATION_TAGS, INSTANT_TAGS
    from src.storage import get_storage

    storage = get_storage()
    out.mkdir(exist_ok=True)
    where = " OR ".join(f"(cik = {cik} AND fiscal_year = {fy})" for cik, years in FILINGS.items() for fy in years)
    table = open_chunk_table(open_database(_index_dir(storage.artifacts_root)))
    chunks = table.search().where(where).limit(100_000).to_arrow().sort_by(
        [("cik", "ascending"), ("fiscal_year", "ascending"), ("document_id", "ascending"), ("ordinal", "ascending")]).combine_chunks()
    vectors = chunks.column("vector").combine_chunks()
    half = pa.FixedSizeListArray.from_arrays(vectors.flatten().cast(pa.float16()), EMBEDDING_DIMENSION)
    at = chunks.schema.get_field_index("vector")
    chunks = chunks.set_column(at, pa.field("vector", half.type, nullable=False), half)

    con = duckdb.connect(str(storage.xbrl_db), read_only=True)
    try:
        ciks = ",".join(map(str, FILINGS))
        tags = ",".join(f"'{t}'" for t in sorted({*get_registry().supported_tags(), *INSTANT_TAGS, *DURATION_TAGS}))
        facts = con.execute(f"""
            SELECT * FROM facts WHERE cik IN ({ciks}) AND tag IN ({tags}) AND form = '10-K' AND fiscal_year BETWEEN 2016 AND 2020
              AND coalesce(segments, '') = '' AND coalesce(coreg, '') = '' ORDER BY ALL""").to_arrow_table()
        submissions = con.execute(f"SELECT * FROM submissions WHERE cik IN ({ciks}) ORDER BY ALL").to_arrow_table()
    finally:
        con.close()

    for name, data in (("chunks", chunks), ("facts", facts), ("submissions", submissions)):
        pq.write_table(data, out / f"{name}.parquet", compression="zstd", compression_level=19)
    counts: dict[tuple[int, int], int] = {}
    for pair in zip(chunks["cik"].to_pylist(), chunks["fiscal_year"].to_pylist()):
        counts[pair] = counts.get(pair, 0) + 1
    expected = {(cik, fy) for cik, years in FILINGS.items() for fy in years}
    if set(counts) != expected:
        raise SystemExit(f"filings missing from the full index: {sorted(expected - set(counts))}")
    manifest = {
        "rows": {"chunks": chunks.num_rows, "facts": facts.num_rows, "submissions": submissions.num_rows},
        "sha256": {name: _sha256(out / f"{name}.parquet") for name in TABLES},
        "filings": [[cik, fy, n] for (cik, fy), n in sorted(counts.items())],
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    return manifest


def is_built(sample_dir: Path = SAMPLE_DIR, built: Path | None = None) -> bool:
    """The manifest is copied last, so an interrupted or outdated build never counts as finished."""
    done = (built or sample_dir / "built") / MANIFEST
    return done.is_file() and done.read_bytes() == (sample_dir / MANIFEST).read_bytes()


def build(sample_dir: Path = SAMPLE_DIR, built: Path | None = None) -> Path:
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.index.lancedb_index_full import EMBEDDING_DIMENSION, build_scalar_indexes, create_chunk_table, open_database

    built = built or sample_dir / "built"
    manifest = json.loads((sample_dir / MANIFEST).read_text(encoding="utf-8"))
    for name in TABLES:
        if _sha256(sample_dir / f"{name}.parquet") != manifest["sha256"][name]:
            raise SystemExit(f"{name}.parquet does not match sample/{MANIFEST}: check out the sample folder again")
    if built.exists():
        shutil.rmtree(built)  # generated by this script only
    built.mkdir(parents=True)

    chunks = pq.read_table(sample_dir / "chunks.parquet").combine_chunks()
    full = pa.FixedSizeListArray.from_arrays(
        chunks.column("vector").combine_chunks().flatten().cast(pa.float32()), EMBEDDING_DIMENSION)
    at = chunks.schema.get_field_index("vector")
    chunks = chunks.set_column(at, pa.field("vector", full.type, nullable=False), full)
    index = _index_dir(built / "artifacts")
    index.mkdir(parents=True)
    build_scalar_indexes(create_chunk_table(open_database(index), chunks))

    con = duckdb.connect(str(built / "xbrl.duckdb"))
    try:
        for name in ("facts", "submissions"):
            con.execute(f"CREATE TABLE {name} AS SELECT * FROM read_parquet(?)", [str(sample_dir / f"{name}.parquet")])
    finally:
        con.close()
    shutil.copyfile(sample_dir / MANIFEST, built / MANIFEST)
    return built


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("build", "export"))
    if parser.parse_args().command == "export":
        print(json.dumps(export()["rows"]))
    else:
        print(f"Sample ready in {build()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
