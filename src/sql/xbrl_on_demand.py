"""XBRL fact lookup that reads only the requested company and year, instead of holding every fact in memory."""

from __future__ import annotations

from functools import cached_property

from src.eval.tag_registry import get_registry
from src.eval.truth_contract import EligibleFact, eligible_facts
from src.sql.xbrl_lookup import XbrlFactIndex, XbrlLookupResult


class _ScopedCursor:
    """Runs the frozen eligibility query unchanged, keeping only one (cik, fiscal_year)."""

    def __init__(self, cursor, cik: int, fiscal_year: int):
        self._cursor, self._scope = cursor, [cik, fiscal_year]

    def execute(self, query: str):
        return self._cursor.execute(
            f"SELECT * FROM ({query}) WHERE cik = ? AND fiscal_year = ? ORDER BY adsh, tag, ddate, qtrs, uom", self._scope)


class OnDemandXbrlFactIndex(XbrlFactIndex):
    """Same results as XbrlFactIndex (about 4 GB and 20 s at startup on the full data), one small query per lookup."""

    def __init__(self, con, tags):
        self._con = con
        supported = set(get_registry().supported_tags())
        self._tags = [t for t in tags if t in supported]
        self._unsupported_tags = set(tags) - supported

    @cached_property
    def _by_key(self) -> dict[tuple[str, int, int], list[EligibleFact]]:
        """Every fact, for the audit scripts that list them all. `lookup` never uses this."""
        return XbrlFactIndex(self._con, self._tags)._by_key

    def lookup(self, *, cik: int, fiscal_year: int, tag: str) -> XbrlLookupResult:
        scoped = XbrlFactIndex.__new__(XbrlFactIndex)
        scoped._unsupported_tags, scoped._by_key = self._unsupported_tags, {}
        if tag in self._tags:
            cursor = self._con.cursor()  # requests run on several threads; a DuckDB connection must not be shared
            try:
                facts = eligible_facts(_ScopedCursor(cursor, cik, fiscal_year), [tag])
            finally:
                cursor.close()
            if facts:
                scoped._by_key[tag, cik, fiscal_year] = facts
        return scoped.lookup(cik=cik, fiscal_year=fiscal_year, tag=tag)


__all__ = ["OnDemandXbrlFactIndex"]
