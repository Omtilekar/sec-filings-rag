"""Portable tests for src.sql.xbrl_on_demand (in-memory facts, no local data)."""
import pytest

from src.sql.xbrl_lookup import XbrlFactIndex
from src.sql.xbrl_on_demand import OnDemandXbrlFactIndex
from tests.test_xbrl_lookup import _con, _insert_fact, _insert_submission

TAGS = ["Assets", "NotARealTag"]


@pytest.fixture
def con():
    con = _con()
    for n, (cik, year, value) in enumerate([(1, 2018, 10.0), (1, 2019, 20.0), (2, 2018, 30.0), (3, 2018, 40.0), (3, 2018, 41.0), (4, 2018, 50.0), (4, 2018, 50.0)]):
        adsh = f"0000000000-20-{n:06d}"
        _insert_submission(con, adsh=adsh, cik=cik, fiscal_year=year, period=f"{year}1231")
        _insert_fact(con, adsh=adsh, cik=cik, fiscal_year=year, ddate=f"{year}1231", value=value)
    _insert_submission(con, adsh="q", cik=5)
    _insert_fact(con, adsh="q", cik=5, form="10-Q")
    return con


def test_same_result_as_the_full_index_for_every_outcome(con):
    full, lazy = XbrlFactIndex(con, TAGS), OnDemandXbrlFactIndex(con, TAGS)
    seen = set()
    for cik in range(1, 7):
        for year in (2017, 2018, 2019):
            for tag in (*TAGS, "Liabilities"):
                key = dict(cik=cik, fiscal_year=year, tag=tag)
                assert lazy.lookup(**key) == full.lookup(**key), key
                seen.add(full.lookup(**key).outcome)
    assert seen == {"found", "not_found", "ambiguous", "unsupported_tag"}
    assert lazy._by_key == full._by_key


def test_startup_runs_no_query():
    OnDemandXbrlFactIndex(object(), TAGS)


def test_conflicting_values_inside_one_filing_still_raise(con):
    _insert_fact(con, adsh="0000000000-20-000000", cik=1, fiscal_year=2018, value=11.0)
    with pytest.raises(RuntimeError, match="conflicting"):
        OnDemandXbrlFactIndex(con, TAGS).lookup(cik=1, fiscal_year=2018, tag="Assets")
