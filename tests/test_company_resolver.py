"""Opt-in resolution with in-memory filings; real metadata only in the marked probe."""
import json
import time
from pathlib import Path
from types import SimpleNamespace as NS

import duckdb
import pytest

from scripts.run_guard_ablation import run_questions, summarize
from src.api.dependencies import build_production_gazetteer
from src.api.scope import ScopePolicy, load_coverage_pairs
from src.api.service import _try_structured_xbrl_route
from src.config import ConfigError, load_settings
from src.router.company_resolver import CompanyResolver, normalize_name
from src.router.understanding import QueryUnderstandingExtractor, propose_retrieval_filter
from tests.test_guard_switch import query, stack

REGISTRY = NS(tags={})


@pytest.fixture
def con():
    db = duckdb.connect(":memory:")
    db.execute("CREATE TABLE submissions(cik BIGINT, name VARCHAR, form VARCHAR, fiscal_year INTEGER, period VARCHAR, filed VARCHAR)")
    db.execute("CREATE TABLE facts(cik BIGINT, tag VARCHAR, value DOUBLE)")
    names = [(1, "FORD MOTOR CO", 100), (2, "FORD MOTOR CREDIT CO LLC", 10),
             (3, "DELTA AIR LINES INC", 100), (4, "DELTA APPAREL INC", 10),
             (5, "APPLE INC", 100), (6, "APPLE HOSPITALITY REIT INC", 10),
             (7, "TWIN ONE INC", 10), (8, "TWIN TWO CORP", 10),
             (9, "STARBUCKS CORP", 50), (10, "AMERICAN EXPRESS CO", 100),
             (11, "FIRST SOLAR INC", 100), (12, "THE HOME DEPOT INC /DE/", 80)]
    for cik, name, value in names:
        db.execute("INSERT INTO submissions VALUES (?, ?, '10-K', 2019, '20191231', '20200215')", [cik, name])
        db.execute("INSERT INTO facts VALUES (?, 'Revenues', ?), (?, 'Assets', ?)", [cik, value, cik, value * 10])
    db.execute("INSERT INTO submissions VALUES (9, 'STARBUCKS COFFEE CO', '10-K', 2018, '20180930', '20181115')")
    db.execute("INSERT INTO submissions VALUES (9, 'STARBUCKS CORP', '10-K', 2019, '20190930', '20191115')")
    db.execute("DELETE FROM submissions WHERE cik = 9 AND period = '20191231'")
    yield db
    db.close()


def extractor(con, *, v2=True):
    return QueryUnderstandingExtractor(build_production_gazetteer(con), REGISTRY,
                                       company_resolver=CompanyResolver(con) if v2 else None)


@pytest.mark.parametrize("name,expected", [
    ("The Example & Sons, Inc. /DE/", "example and sons"),
    ("COSTCO WHOLESALE CORP NEW", "costco wholesale"),
    ("Example Company Limited PLC LLC L.P. /NEW/", "example"),
    ("ACME Incorporated Corporation Co Ltd LP", "acme"),
])
def test_normalize(name, expected):
    assert normalize_name(name) == expected


@pytest.mark.parametrize("mention,cik", [("Ford", 1), ("Delta", 3), ("Apple", 5),
    ("Home Depot", 12), ("Starbucks Coffee", 9), ("Starbuks", 9), ("American Express", 10),
    ("First Solar", 11), ("Ford Motor Credit Co LLC", 2), ("CIK 0000000001", 1)])
def test_company_aliases(con, mention, cik):
    u = extractor(con).extract(f"{mention} risk factors in 2019")
    assert u.resolved_ciks == (cik,)
    assert not u.ambiguities
    assert any(note.startswith("company:") for note in u.resolution_notes)


def test_prominence_and_exact_priority(con):
    resolver = CompanyResolver(con)
    assert resolver.prominence[1] == 100  # Revenues takes precedence over larger Assets.
    con.execute("DELETE FROM facts WHERE cik = 3 AND tag = 'Revenues'")
    assert CompanyResolver(con).prominence[3] == 1000
    con.execute("UPDATE facts SET value = 100000 WHERE cik = 6")
    assert extractor(con).extract("Apple FY2019").resolved_ciks == (5,)


def test_parent_wins_when_only_the_subsidiary_reports_assets(con):
    # Real data: Ford Credit has no Revenues fact, and its assets exceed Ford's revenues.
    con.execute("DELETE FROM facts WHERE cik = 2 AND tag = 'Revenues'")
    con.execute("UPDATE facts SET value = 165 WHERE cik = 2")
    con.execute("UPDATE facts SET value = 287 WHERE cik = 1 AND tag = 'Assets'")
    u = extractor(con).extract("How did Ford describe its 2018 annual report?")
    assert u.resolved_ciks == (1,) and "parent name" in u.resolution_notes[0]


@pytest.mark.parametrize("question", [
    "What were Apple's main total revenues in 2019?",      # possessive; "main"/"total"/"in" are ordinary words
    "what were apple's main total revenues in 2019?",
    "Did Apple see climate change delta in its 2019 10-K?",  # lower-case "delta" in a cased question is not a name
    "What was Apple's revenue in its Q2 2019 10-K?",
])
def test_ordinary_words_are_not_companies(con, question):
    for cik, name in enumerate(("IN MEDIA CORP", "S&W SEED CO", "MAIN STREET CAPITAL CORP", "TOTAL SYSTEM SERVICES INC",
                                "CLIMATE CHANGE CRISIS CORP", "Q2 HOLDINGS, INC."), start=50):
        con.execute("INSERT INTO submissions VALUES (?, ?, '10-K', 2019, '20191231', '20200215')", [cik, name])
    u = extractor(con).extract(question)
    assert u.resolved_ciks == (5,) and not u.ambiguities


@pytest.mark.parametrize("mention", ["Macy's", "Macy's's", "IBM", "AT&T", "at&t"])
def test_apostrophes_ampersands_and_nicknames(con, mention):
    for cik, name in ((60, "MACY'S, INC."), (61, "INTERNATIONAL BUSINESS MACHINES CORP"), (62, "IBM CREDIT LLC"), (63, "AT&T INC.")):
        con.execute("INSERT INTO submissions VALUES (?, ?, '10-K', 2019, '20191231', '20200215')", [cik, name])
    expected = {"m": 60, "i": 61, "a": 63}[mention[0].lower()]
    assert extractor(con).extract(f"{mention} risk factors in 2019").resolved_ciks == (expected,)


@pytest.mark.parametrize("v2", [False, True])
def test_scope_guard_accepts_full_legal_names(con, v2):
    # The trailing "Inc" must not be read as a second company by the comparison guard.
    policy = ScopePolicy(extractor(con, v2=v2), filtering_supported=True)
    decision = policy.decide("According to Delta Apparel Inc's annual report for fiscal 2019, what was total assets?")
    assert decision.filters == {"cik": 4, "fiscal_year": 2019}


def test_registrants_sharing_one_exact_name_stay_ambiguous(con):
    con.execute("INSERT INTO submissions VALUES (80, 'APPLE INC', '10-K', 2019, '20191231', '20200215')")
    u = extractor(con).extract("Apple Inc risk factors in fiscal 2019")
    assert not u.resolved_ciks and u.has_ambiguity("ambiguous_company_name")


def test_two_companies_are_both_kept(con):
    assert extractor(con).extract("Compare Apple and Starbucks in 2019").resolved_ciks == (5, 9)


def test_tie_and_top_five(con):
    for cik in range(20, 26):
        con.execute("INSERT INTO submissions VALUES (?, ?, '10-K', 2019, '20191231', '20200215')", [cik, f"TWIN EXTRA {cik} INC"])
    u = extractor(con).extract("Twin risk factors in 2019")
    assert not u.resolved_ciks
    assert u.has_ambiguity("ambiguous_company_name")
    assert len(u.company_mentions[0].ciks) == 5
    assert propose_retrieval_filter(u).status == "ambiguous"


@pytest.mark.parametrize("word", ["American", "First", "Americn", "Firstly"])
def test_generic_not_matched(con, word):
    assert extractor(con).extract(f"{word} risk factors in 2019").resolved_ciks == ()


@pytest.mark.parametrize("phrase,years", [
    ("fiscal 2019", (2019,)), ("FY2019", (2019,)), ("FY19", (2019,)),
    ("2020 annual report", (2020,)), ("2020 10-K", (2020,)), ("2020 form 10-k", (2020,)),
    ("filed in 2020", (2019,)), ("2020 filing", (2019,)),
    ("in 2019", (2019,)), ("end of 2018", (2018,)), ("for 2019", (2019,)),
    ("December 31, 2019", (2019,)), ("12/31/2019", (2019,)), ("2019-12-31", (2019,)),
    ("2018 and 2020", (2018, 2020)), ("FY2018-FY2020", (2018, 2019, 2020)),
])
def test_year_rules(con, phrase, years):
    u = extractor(con).extract(f"Apple risk factors {phrase}")
    assert u.fiscal_years == years
    assert not u.filing_years and not u.unqualified_years and not u.ambiguities
    assert any(n.startswith("year:") for n in u.resolution_notes)
    if len(years) > 1:
        assert propose_retrieval_filter(u).status == "multi_value"


def test_non_december_and_unmapped_dates(con):
    ex = extractor(con)
    assert ex.extract("Starbucks December 31, 2018").fiscal_years == (2019,)
    assert ex.extract("December 31, 2018 risk factors").fiscal_years == (2018,)
    u = ex.extract("Apple December 31, 2020")
    assert not u.fiscal_years and u.has_ambiguity("calendar_date_not_fiscal_year")
    for text in ("filed in 2020", "2020 filing", "Apple filed in 2017"):
        u = ex.extract(text)
        assert not u.fiscal_years and u.filing_years
        assert u.has_ambiguity("filing_year_not_mapped_to_fiscal_year")


def test_year_label_is_the_period_end_year_not_the_xbrl_year(con):
    con.execute("INSERT INTO submissions VALUES (70, 'MARCHEND CORP', '10-K', 2018, '20190331', '20190601')")
    ex = extractor(con)
    for text in ("Marchend filed in 2019", "Marchend March 31, 2019", "Marchend December 31, 2018"):
        assert ex.extract(text).fiscal_years == (2019,), text


def test_load_coverage_pairs(tmp_path):
    path = tmp_path / "pairs.json"
    path.write_text('{"index_identity_hash": "abc", "pairs": [[5, 2019, 71]]}')
    assert load_coverage_pairs(path, index_identity_hash="abc") == {(5, 2019)}
    # A list describing another index, or no list, must switch the check off, never refuse everything.
    assert load_coverage_pairs(path, index_identity_hash="other") is None
    assert load_coverage_pairs(path, index_identity_hash=None) is None
    assert load_coverage_pairs(tmp_path / "missing.json", index_identity_hash="abc") is None


@pytest.mark.parametrize("identity,loaded", [("real", True), ("another index", False), (None, False)])
def test_app_startup_wires_the_coverage_list(con, monkeypatch, identity, loaded):
    from fastapi.testclient import TestClient
    from src.api import app as app_module
    real = json.loads(app_module.INVENTORY_PATH.read_text(encoding="utf-8"))["index_identity_hash"]
    policy = ScopePolicy(extractor(con), filtering_supported=True)
    runtime = {} if identity is None else {"dense_index_identity_hash": real if identity == "real" else identity}
    deps = NS(scope_policy=policy, dense_runtime=runtime, close=lambda: None)
    monkeypatch.setattr("src.api.dependencies.build_production_dependencies", lambda settings: deps)
    with TestClient(app_module.create_app(settings=NS(max_question_length=2000))):
        assert (policy.coverage_pairs is not None) == loaded
        assert not loaded or (1065280, 2020) in policy.coverage_pairs


@pytest.mark.parametrize("question,years", [
    ("What does Apple's filing say about 2019 risks?", (2019,)),       # topic year, not the filing date
    ("Does Apple have more than 2000 employees?", ()),
    ("Did Apple open its 2010 stores?", ()),
    ("Does Apple have more than 2000 employees in 2019?", (2019,)),
    ("What did Apple say in the 10-K filed in early 2020?", (2019,)),
])
def test_topic_years_and_counts(con, question, years):
    u = extractor(con).extract(question)
    assert u.fiscal_years == years and not u.filing_years


@pytest.mark.parametrize("question,years", [
    ("According to Apple's fiscal 2018 Form 10-K, how many employees did it report for January 31, 2019?", (2018,)),
    ("Which deal does Apple cite in its 2020 MD&A for the nine months ended September 30, 2019?", (2020,)),
    ("In Apple's 10-K for fiscal year 2018, how many employees were there on March 1, 2019?", (2018,)),
    ("Compare Apple's fiscal 2018 10-K and fiscal 2019 10-K", (2018, 2019)),
    ("How did Apple's headcount change from December 31, 2019 to fiscal 2020?", (2019, 2020)),   # no report named: two periods
])
def test_a_named_report_outranks_other_dates(con, question, years):
    assert extractor(con).extract(question).fiscal_years == years


@pytest.mark.parametrize("question,supported", [
    ("Which deal does Apple cite in its fiscal 2020 MD&A for the first nine months ended September 30, 2019?", True),
    ("At what quarterly rate does Apple's fiscal 2018 10-K say dividends accrue?", True),
    ("What was Apple's third quarter revenue in its fiscal 2018 10-K?", False),
    ("What was Apple's Q2 revenue in its fiscal 2018 10-K?", False),
    ("What was Apple's revenue for the nine months of fiscal 2018?", False),          # no report named
    ("What did Apple's fiscal 2018 10-K say about the last nine months?", True),
])
def test_part_year_detail_inside_a_named_report(con, question, supported):
    from src.api.scope import ScopePolicy
    # the rules off here trip on "MD&A" / "say about" wording in this tiny name list, which is not what is tested
    refused = ScopePolicy(extractor(con), filtering_supported=True, guards_disabled=frozenset({"scope.multi_value", "scope.company_ambiguous"})).precheck(question)
    assert (refused.reason_code if refused else None) == (None if supported else "scope_fiscal_year_unsupported")


def test_a_prior_year_date_never_gets_the_report_years_fact(con):
    deps = stack({"scope"})
    deps.gazetteer = build_production_gazetteer(con)
    deps.scope_policy = ScopePolicy(extractor(con), filtering_supported=True, guards_disabled=frozenset({"scope"}))
    deps.xbrl_index.lookup = lambda **kw: pytest.fail("2018 date: the 2019 fact is the wrong year")
    question = "What were total assets of Apple Inc. as of September {} in its fiscal 2019 10-K?"
    assert query(deps, question.format("29, 2018")).route != "structured_xbrl"
    with pytest.raises(pytest.fail.Exception):      # control: the report's own year does reach the lookup
        query(deps, question.format("28, 2019"))


def test_lowercase_single_word_needs_a_major_filer(con):
    con.execute("INSERT INTO submissions VALUES (90, 'BLUE WIDGET CORP', '10-K', 2019, '20191231', '20200215')")
    assert extractor(con).extract("why is the sky blue in 2019").resolved_ciks == ()
    con.execute("INSERT INTO facts VALUES (90, 'Revenues', 5e9)")
    assert extractor(con).extract("what did blue report in 2019").resolved_ciks == (90,)


def test_odd_and_long_input(con):
    ex = extractor(con)
    for text in ("?!...", "\u4f60\u597d 2019", "'s 's", "\U0001f600"):
        assert ex.extract(text).resolved_ciks == ()
    start = time.perf_counter()
    assert ex.extract("starbucks zzqx " * 400).resolved_ciks == (9,)
    assert time.perf_counter() - start < 5


def test_structured_route_year_mismatch_and_revenue_fallback(con):
    con.execute("INSERT INTO submissions VALUES (70, 'MARCHEND CORP', '10-K', 2018, '20190331', '20190601'), "
                "(70, 'MARCHEND CORP', '10-K', 2019, '20200331', '20200601')")
    policy = ScopePolicy(extractor(con), filtering_supported=True)
    asked = []

    def lookup(**kw):
        asked.append((kw["cik"], kw["fiscal_year"], kw["tag"]))
        return NS(outcome="not_found")
    registry = NS(tags={"Revenues": NS(label="Total revenues", enabled=True)})
    for name, resolver in (("Marchend", policy.company_resolver), ("Apple", policy.company_resolver), ("Apple", None)):
        question = f"What were {name}'s total revenues in fiscal 2019?"
        assert _try_structured_xbrl_route(question, gazetteer=build_production_gazetteer(con), registry=registry, xbrl_index=NS(lookup=lookup),
                                          understanding=policy.understanding(question), company_resolver=resolver) is None
    # Marchend: no lookup (XBRL 2019 is the year ended March 2020); Apple: ASC 606 fallback under v2 only.
    assert asked == [(5, 2019, "Revenues"), (5, 2019, "RevenueFromContractWithCustomerExcludingAssessedTax"), (5, 2019, "Revenues")]


def test_legacy_unchanged(con):
    ex = extractor(con, v2=False)
    u = ex.extract("Apple 2020 annual report")
    assert u.resolved_ciks == () and u.fiscal_years == () and u.filing_years == (2020,)
    assert not u.resolution_notes
    u = ex.extract("Apple Inc in 2019")
    assert u.resolved_ciks == (5,) and u.unqualified_years == (2019,)


@pytest.mark.parametrize("value", [None, "legacy", "v2", "invalid"])
def test_resolver_setting(monkeypatch, value):
    monkeypatch.setattr("src.config.load_dotenv", lambda *a, **kw: None)
    monkeypatch.delenv("RESOLVER", raising=False)
    if value is not None:
        monkeypatch.setenv("RESOLVER", value)
    if value == "invalid":
        with pytest.raises(ConfigError, match="RESOLVER"):
            load_settings()
    else:
        assert load_settings().resolver == (value or "legacy")


@pytest.mark.parametrize("phrase", ["in 2019", "2019 annual report", "filed in 2020", "December 31, 2019"])
def test_scope_accepts_resolved_years(con, phrase):
    policy = ScopePolicy(extractor(con), filtering_supported=True)
    decision = policy.decide(f"Apple risk factors {phrase}")
    assert decision.filters == {"cik": 5, "fiscal_year": 2019}


@pytest.mark.parametrize("disabled,pairs,refused,shadow", [
    (set(), frozenset(), True, {}),
    ({"coverage"}, frozenset(), False, {"coverage": "rejected:scope_not_in_corpus"}),
    (set(), frozenset({(320193, 2020)}), False, {}),
    ({"coverage"}, frozenset({(320193, 2020)}), False, {}),
])
def test_coverage(disabled, pairs, refused, shadow):
    deps = stack(disabled)
    deps.scope_policy.coverage_pairs = pairs
    outcome = query(deps)
    assert (outcome.status == "rejected") == refused
    assert outcome.guard_shadow == shadow
    assert bool(deps.generator._retriever.calls) != refused
    if refused:
        assert outcome.reason_code == "scope_not_in_corpus"


def test_runner_resolution_and_notes(con, tmp_path):
    deps = stack({"scope", "identity", "coverage"})
    deps.scope_policy = ScopePolicy(extractor(con), filtering_supported=True,
                                   guards_disabled=deps.generator.guards_disabled, coverage_pairs=frozenset())
    questions = [{"question_id": "one", "question_text": "Apple risk factors in 2019", "cik": 5, "fiscal_year": 2019},
                 {"question_id": "two", "question_text": "Apple risk factors 2018 and 2019", "cik": 5, "fiscal_year": None}]
    rows = run_questions(questions, deps, tmp_path / "rows.jsonl")
    assert rows[0]["resolved_cik"] == 5 and rows[0]["resolved_fiscal_year"] == 2019
    assert rows[0]["company_correct"] and rows[0]["fiscal_year_correct"]
    assert rows[0]["resolution_notes"]
    assert rows[1]["resolved_fiscal_year"] is None and "fiscal_year_correct" not in rows[1]
    counts = summarize(rows)
    assert counts["company_correct"] == 2 and counts["fiscal_year_correct"] == 1


@pytest.mark.local_data
def test_handwritten_real_metadata():
    root = Path(__file__).resolve().parents[1]
    with duckdb.connect(str(root / "data/xbrl.duckdb"), read_only=True) as db:
        ex = extractor(db)
    questions = [json.loads(line) for line in (root / "eval_datasets/guard_ablation_handwritten_v1.jsonl").read_text().splitlines()]
    companies, years, misses = 0, 0, []
    for q in questions:
        u = ex.extract(q["question_text"])
        company_ok = u.resolved_ciks == (q["cik"],)
        year_ok = q["fiscal_year"] is None or u.fiscal_years == (q["fiscal_year"],)
        companies += company_ok
        years += q["fiscal_year"] is not None and year_ok
        if not company_ok or not year_ok:
            misses.append((q["question_id"], u.resolved_ciks, u.fiscal_years))
    print(f"CIKs {companies}/16; FYs {years}/15; misses {misses}")
    assert companies == 16 and years == 15, misses
