"""Exact annual (and first-to-third-quarter) figures read from single SEC filings, for comparisons and calculations.

One figure = one row of one filing's own XBRL data: whole company (no segment or co-registrant), USD, us-gaap. Nothing is
estimated. The only derived figure is total liabilities for a filer that reports just its current and non-current parts; it is
their sum and is labelled as such.

This store is separate from the frozen evaluation tag registry (configs/eval_tags.yaml): it knows the older revenue tags that
filers used before 2018, which that registry leaves out.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from src.eval.truth_contract import SUPPORTED_FISCAL_YEAR_MAX, SUPPORTED_FISCAL_YEAR_MIN, SUPPORTED_FORM, TAXONOMY_PREFIX
from src.sql.ratio_calculator import REVENUE


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    pattern: str            # matched against normalized, lower-case text with company names removed
    tags: tuple[str, ...]   # the first one the filing reports for its own year is used
    instant: bool = False   # a balance on a date (qtrs = 0), not an amount over a period


METRICS: tuple[Metric, ...] = (
    Metric("revenue", "revenue", r"(?:total\s+)?(?:annual\s+)?(?:net\s+)?(?:revenues?|sales)", REVENUE),
    Metric("operating_income", "operating income", r"operating\s*(?:income|profit)(?:\s*loss)?|income\s+from\s+operations", ("OperatingIncomeLoss",)),
    Metric("net_income", "net income", r"net\s*(?:income|earnings|profits?)(?:\s*loss)?", ("NetIncomeLoss",)),
    Metric("gross_profit", "gross profit", r"gross\s*profits?", ("GrossProfit",)),
    Metric("rnd", "research and development expense",
           r"(?:r&d|research[\s-]+and[\s-]+development)(?:\s+(?:expenses?|spending|costs?))?|researchanddevelopmentexpense", ("ResearchAndDevelopmentExpense",)),
    Metric("assets", "total assets", r"(?:total\s+)?assets?", ("Assets",), True),
    Metric("liabilities", "total liabilities", r"(?:total\s+)?liabilities", ("Liabilities",), True),
    Metric("equity", "stockholders' equity", r"(?:total\s+)?(?:stock|share)holders?'?s?'?\s*equity", ("StockholdersEquity",), True),
    Metric("cash", "cash and cash equivalents", r"cash\s+and\s+cash\s+equivalents", ("CashAndCashEquivalentsAtCarryingValue",), True),
)
METRIC = {m.key: m for m in METRICS}
_PARTS = {"Liabilities": ("LiabilitiesCurrent", "LiabilitiesNoncurrent")}
_TAGS = tuple(sorted({t for m in METRICS for t in m.tags} | {t for parts in _PARTS.values() for t in parts}))
_CLEAN = f"""uom = 'USD' AND version LIKE '{TAXONOMY_PREFIX}%' AND coalesce(segments, '') = '' AND coalesce(coreg, '') = ''
             AND value IS NOT NULL AND NOT isnan(value) AND NOT isinf(value)"""


@dataclass(frozen=True)
class Fact:
    cik: int
    company: str
    fiscal_year: int
    metric: str
    tag: str
    value: float
    unit: str
    ddate: str
    qtrs: int
    version: str
    adsh: str
    form: str = SUPPORTED_FORM


@dataclass(frozen=True)
class Filing:
    adsh: str
    cik: int
    company: str
    form: str
    fiscal_year: int
    fp: str
    period: str
    filed: str
    # (tag, ddate, qtrs) -> (value, version); None = the filing gives conflicting values
    values: dict = field(default_factory=dict, compare=False, repr=False)

    def fact(self, metric: Metric, ddate: str | None = None, *, qtrs: int | None = None, like: str | None = None) -> Fact | None:
        """`like`: use this tag only, so that two periods of one filing stay comparable."""
        ddate, qtrs = ddate or self.period, (0 if metric.instant else 4) if qtrs is None else qtrs
        for tag in (like,) if like else metric.tags:
            found = self.values.get((tag, ddate, qtrs), False)
            if found is None:
                return None
            if found:
                return self._make(metric, tag, found[0], found[1], ddate, qtrs)
            parts = [self.values.get((part, ddate, qtrs)) for part in _PARTS.get(tag, ())]
            if parts and all(parts):
                return self._make(metric, " + ".join(_PARTS[tag]), sum(p[0] for p in parts), parts[0][1], ddate, qtrs)
        return None

    def _make(self, metric, tag, value, version, ddate, qtrs) -> Fact:
        return Fact(self.cik, self.company, self.fiscal_year, metric.key, tag, value, "USD", ddate, qtrs, version, self.adsh, self.form)


class AnnualFacts:
    """Read-only; `con` is the already-open XBRL connection (a cursor is taken per call, so threads never share one)."""

    def __init__(self, con):
        self._con = con
        self.filing = lru_cache(maxsize=1024)(self._filing)   # the database never changes while the app runs

    def _rows(self, sql: str, params):
        cursor = self._con.cursor()
        try:
            return cursor.execute(sql, params).fetchall()
        finally:
            cursor.close()

    def filings(self, cik: int, *, years=None, annual_only: bool = True) -> list[Filing]:
        sql = "SELECT adsh, cik, name, form, fiscal_year, fp, period, filed FROM submissions WHERE cik = ?"
        sql += f" AND form = '{SUPPORTED_FORM}'" if annual_only else f" AND form IN ('{SUPPORTED_FORM}', '10-Q')"
        params = [int(cik)]
        if years:
            sql += f" AND fiscal_year IN ({','.join('?' * len(years))})"
            params += [int(y) for y in years]
        return [Filing(*row) for row in self._rows(sql + " ORDER BY filed, adsh", params)]

    def _load(self, filing: Filing) -> Filing:
        values: dict = {}
        for tag, ddate, qtrs, value, version in self._rows(
                f"SELECT tag, ddate, qtrs, value, version FROM facts WHERE cik = ? AND adsh = ? AND qtrs IN (0, 1, 4) "
                f"AND tag IN ({','.join('?' * len(_TAGS))}) AND {_CLEAN}", [filing.cik, filing.adsh, *_TAGS]):
            key, new = (tag, ddate, qtrs), (value, version)
            values[key] = new if values.get(key, new) is not None and values.get(key, new)[0] == value else None
        return Filing(*(getattr(filing, f) for f in ("adsh", "cik", "company", "form", "fiscal_year", "fp", "period", "filed")), values)

    def _filing(self, cik: int, fiscal_year: int) -> Filing | None:
        """The filer's one 10-K for this fiscal year. None when there is none, several, or when the data's year label does not match
        the year the period ends in (January-March year ends): then "fiscal 2018" may mean either of two periods."""
        if not SUPPORTED_FISCAL_YEAR_MIN <= fiscal_year <= SUPPORTED_FISCAL_YEAR_MAX:
            return None
        found = self.filings(cik, years=(fiscal_year,))
        if len(found) != 1 or not re.fullmatch(r"\d{8}", str(found[0].period or "")) or int(found[0].period[:4]) != fiscal_year:
            return None
        return self._load(found[0])

    def annual(self, cik: int, fiscal_year: int, metric: Metric) -> Fact | None:
        filing = self.filing(cik, fiscal_year)
        return filing.fact(metric) if filing is not None else None

    def quarter(self, cik: int, fiscal_year: int, quarter: int, metric: Metric) -> Fact | None:
        """Quarters 1-3 come from that quarter's own 10-Q; a fourth quarter has none."""
        found = [f for f in self.filings(cik, years=(fiscal_year,), annual_only=False) if f.form == "10-Q" and f.fp == f"Q{quarter}"]
        return self._load(found[0]).fact(metric, qtrs=0 if metric.instant else 1) if len(found) == 1 else None

    def by_accession(self, adsh: str) -> list[Filing]:
        return [self._load(Filing(*row)) for row in self._rows(
            "SELECT adsh, cik, name, form, fiscal_year, fp, period, filed FROM submissions WHERE adsh = ? ORDER BY cik", [adsh])]

    def restated(self, fact: Fact, metric: Metric) -> Fact | None:
        """The latest later 10-K (inside the supported years) that prints another figure for the same period, beyond rounding."""
        out = None
        for year in range(fact.fiscal_year + 1, min(fact.fiscal_year + 2, SUPPORTED_FISCAL_YEAR_MAX) + 1):
            later = self.filing(fact.cik, year)
            current = later.fact(metric) if later is not None else None
            again = later.fact(metric, fact.ddate, like=current.tag) if current is not None and " + " not in current.tag else None
            if again is not None and abs(again.value - fact.value) > 0.001 * abs(fact.value):
                out = again
        return out

    def dimension_counts(self, cik: int, adsh: str, tag: str) -> tuple[int, int, int, int]:
        """Rows with a segment and with a co-registrant in this filing: for this tag, then for all tags."""
        return self._rows("SELECT count(*) FILTER (WHERE tag = ? AND coalesce(segments, '') <> ''), count(*) FILTER (WHERE tag = ? AND coalesce(coreg, '') <> ''), "
                          "count(*) FILTER (WHERE coalesce(segments, '') <> ''), count(*) FILTER (WHERE coalesce(coreg, '') <> '') "
                          "FROM facts WHERE cik = ? AND adsh = ?", [tag, tag, cik, adsh])[0]


__all__ = ["AnnualFacts", "Fact", "Filing", "METRIC", "METRICS", "Metric"]
