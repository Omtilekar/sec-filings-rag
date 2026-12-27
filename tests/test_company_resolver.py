"""Opt-in resolution with in-memory filings; real metadata only in the marked probe."""
import json
import time
from pathlib import Path
from types import SimpleNamespace as NS

import duckdb
import pytest

from scripts.run_guard_ablation import run_questions, summarize
from src.api.dependencies import build_production_gazetteer
from src.api.scope import Coverage, ScopePolicy, load_coverage_pairs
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


# --- names, dates and years that a blind test showed being misread ---

def _add(con, *rows):
    for cik, name, year in rows:
        con.execute("INSERT INTO submissions VALUES (?, ?, '10-K', ?, ?, ?)", [cik, name, year, f"{year}1231", f"{year + 1}0215"])


@pytest.fixture
def busy(con):
    """Registrants whose first word is an ordinary word."""
    _add(con, (30, "EUROPEAN WAX CENTER, INC.", 2019), (31, "SENIOR HOUSING TRUST", 2019), (32, "ACT II GLOBAL ACQUISITION CORP.", 2019),
         (33, "AUGUSTA GOLD CORP.", 2019), (34, "LEARNING TREE INTERNATIONAL, INC.", 2019), (35, "VIEW, INC.", 2019), (36, "TECH DATA CORP", 2019))
    return con


@pytest.mark.parametrize("question,cik", [
    ("What European Union rule did Starbucks expect in its 2019 10-K?", 9),
    ("When do Apple's Senior Notes mature, according to its 2019 10-K?", 5),
    ("When do Delta's Senior Notes mature, according to its 2019 10-K?", 3),
    ("How much did Starbucks get from the CARES Act Relief Fund in 2019?", 9),
    ("Which exchange did Delta Apparel move to in August 2019?", 4),
])
def test_capitalised_words_beside_a_named_company_are_not_companies(busy, question, cik):
    u = extractor(busy).extract(question)
    assert u.resolved_ciks == (cik,) and not u.ambiguities


@pytest.mark.parametrize("question", [
    "How much cash did Sylvan Learning Systems generate in 2019?",
    "How many shares did View Tech issue in 2019?",
    "When do Unheardof's Senior Notes mature in its 2019 10-K?",
])
def test_part_of_an_unknown_name_is_not_a_company(busy, question):
    assert extractor(busy).extract(question).resolved_ciks == ()


def test_a_second_company_is_still_a_second_company(busy):
    ex = extractor(busy)
    assert ex.extract("Did Starbucks or Delta make more money in 2019?").resolved_ciks == (9, 3)
    assert ex.extract("Did Delta make more than Starbucks in 2019?").resolved_ciks == (3, 9)
    assert ex.extract("Did Delta buy coffee from Starbucks in 2019?").resolved_ciks == (3, 9)


def test_the_owner_of_a_name_who_filed_for_that_year_wins(con):
    _add(con, (40, "CRANE CO", 2019), (41, "CRANE CO", 2023), (42, "AMC ENTERTAINMENT INC", 2012), (43, "AMC ENTERTAINMENT HOLDINGS, INC.", 2019),
         (44, "REALMARK INVESTORS PARTNERSHIP II", 2019), (45, "REALMARK INVESTORS PARTNERSHIP V", 2019))
    ex = extractor(con)
    policy = ScopePolicy(ex, filtering_supported=True)
    assert ex.extract("What did Crane sell in 2019?").has_ambiguity("ambiguous_company_name")
    policy.coverage_pairs = frozenset({(40, 2019), (42, 2012), (43, 2019), (2, 2019), (4, 2019)})
    assert ex.extract("What did Crane sell in 2019?").resolved_ciks == (40,)
    assert ex.extract("What did AMC Entertainment sell in 2019?").resolved_ciks == (43,)
    assert ex.extract("What did AMC Entertainment sell in 2012?").resolved_ciks == (42,)
    # Never a merely similar name: Ford Credit and Delta Apparel filed, Ford and Delta Air Lines did not.
    assert ex.extract("What did Ford Motor sell in 2019?").resolved_ciks == (1,)
    assert ex.extract("What did Delta sell in 2019?").resolved_ciks == (3,)
    assert ex.extract("What fee did Realmark Investors V pay in 2019?").resolved_ciks == (45,)


def test_us_is_united_states(con):
    _add(con, (46, "UNITED STATES STEEL CORP", 2019))
    for name in ("U.S. Steel", "US Steel", "United States Steel"):
        assert extractor(con).extract(f"What was {name}'s revenue in 2019?").resolved_ciks == (46,), name


def test_month_and_year(con):
    ex = extractor(con)
    assert ex.extract("Which company did Starbucks buy in February 2019?").fiscal_years == (2019,)
    assert ex.extract("Which company did Starbucks buy in November 2018?").fiscal_years == (2019,)      # its year ends in September
    assert ex.extract("Which company did Apple buy in February 2001?").fiscal_years == (2001,)          # before any known filing date
    # One month's figure is not the year's, and a date after the last filing has no filing.
    decision = ScopePolicy(ex, filtering_supported=True).decide("What was Apple's revenue in February 2019?")
    assert decision.reason_code == "scope_fiscal_year_unsupported"
    assert not ex.extract("Which company did Apple buy in March 2021?").fiscal_years


def test_other_years_in_a_question_about_a_named_report(con):
    ex = extractor(con)
    u = ex.extract("What rate do Apple's 2025 Notes pay, according to its 2019 10-K?")
    assert u.fiscal_years == (2019,) and u.unqualified_years == (2025,)
    assert ex.extract("In 2019, what did Apple sell?").fiscal_years == (2019,)
    policy = ScopePolicy(ex, filtering_supported=True, guards_disabled=frozenset({"scope.multi_value", "scope.company_ambiguous"}))  # as in the demo
    assert policy.decide("What rate do Apple's 2025 Notes pay, according to its 2019 10-K?").filters == {"cik": 5, "fiscal_year": 2019}
    assert policy.decide("In which quarter are Apple's sales lowest, according to its 2019 10-K?").filters == {"cik": 5, "fiscal_year": 2019}
    asked = policy.decide("What was Apple's revenue in the third quarter, according to its 2019 10-K?")
    assert asked.reason_code == "scope_fiscal_year_unsupported"


def test_a_company_name_inside_a_word_is_no_disagreement(con):
    _add(con, (47, "ONE", 2019), (48, "TWO", 2019))
    policy = ScopePolicy(extractor(con), filtering_supported=True)
    for question, refused in (("How much money did Apple raise from its two banks in 2019?", False), ("How much did ONE pay Apple in 2019?", True)):
        out = _try_structured_xbrl_route(question, gazetteer=build_production_gazetteer(con), registry=REGISTRY, xbrl_index=None,
                                         understanding=NS(**{**vars(policy.understanding(question)), "resolved_ciks": (5,)}), company_resolver=policy.company_resolver)
        assert (out is not None) == refused, question


# --- names taken from the filings themselves (src/router/filer_names.tsv) ---

def _named(con, *filer_names, coverage=()):
    ex = QueryUnderstandingExtractor(build_production_gazetteer(con), REGISTRY, company_resolver=CompanyResolver(con, filer_names))
    ScopePolicy(ex, filtering_supported=True).coverage_pairs = frozenset(coverage)
    return ex


def test_names_from_filing_text_are_recognised(con):
    ex = _named(con, (90, "Mapleton Learning Systems, Inc."), (91, "Ostrander Holdings Inc."), (92, "USA Lantern Interactive Corp."))
    assert ex.extract("How much cash did Mapleton Learning Systems hold in 2000?").resolved_ciks == (90,)
    assert ex.extract("How many shares did Ostrander issue in 2000?").resolved_ciks == (91,)
    assert ex.extract("Who bought USA Lantern's hardware in 2000?").resolved_ciks == (92,)
    assert ex.extract("How much cash did Mapleton hold in 2000?").resolved_ciks == ()  # one word of a longer name is not enough


def test_names_from_filing_text_never_take_over_a_known_filer(con):
    names = ((93, "Delta Corp."), (94, "Apple Inc."), (95, "Apple Hospitality Partners, L.P."))
    ex = _named(con, *names, coverage={(3, 2019), (5, 2019), (93, 1998), (94, 1998), (94, 2019)})
    assert ex.extract("What did Delta sell in 2019?").resolved_ciks == (3,)
    assert ex.extract("What did Delta sell in 1998?").resolved_ciks == (3,)
    assert ex.extract("What did Apple sell in 2019?").resolved_ciks == (5,)
    assert ex.extract("What did Apple sell in 1998?").resolved_ciks == (94,)  # same full name, and only this one filed that year
    assert ex.extract("What did Apple sell?").resolved_ciks == (5,)


def test_shortened_names_from_filing_text_stay_weak(con):
    ex = _named(con, (96, "Real Estate Income Partners III, L.P."), (97, "Real Estate Growth Fund"))
    assert ex.extract("What Real Estate did Starbucks lease in 2019?").resolved_ciks == (9,)
    assert ex.extract("what real estate did starbucks lease in 2019?").resolved_ciks == (9,)


def test_the_name_file_is_clean():
    from src.router.company_resolver import load_filer_names
    names = load_filer_names()
    assert len(names) > 9000 and len(set(names)) == len(names)
    assert all(name.strip() == name and 3 <= len(name) <= 90 for _, name in names)


def test_a_count_held_in_the_month_of_filing_is_in_that_filing(con):
    ex = extractor(con)  # Starbucks: year ended 2018-09-30, filed 2018-11-15
    assert ex.extract("How many stores did Starbucks still own in November 2018?").fiscal_years == (2018,)
    assert ex.extract("Which company did Starbucks buy in November 2018?").fiscal_years == (2019,)


GENERIC = tuple((1000 + i, f"Filler{i}x {word}") for i in range(20) for word in ("International", "Bancorp", "Systems", "Software"))


def test_one_distinctive_word_is_enough_when_no_other_filer_uses_it(con):
    ex = _named(con, *GENERIC, (90, "Mapletonics International, Inc."), (91, "Ostrander International, Inc."), (92, "Ostrander Mills Corp."))
    assert ex.extract("How does Mapletonics count its lamps, according to its 1999 10-K?").resolved_ciks == (90,)
    assert ex.extract("What does Ostrander International sell?").resolved_ciks == (91,)
    assert ex.extract("What does Ostrander sell?").resolved_ciks == ()  # two filers use the word
    assert ex.extract("What does Bancorp sell?").resolved_ciks == ()


@pytest.mark.parametrize("question", [
    "Who runs Cardio Lantern Device Corp., according to its 2009 10-K?",   # not Lantern Device Technologies
    "What did Data Systems & Lanternware grant in 1998?",
    "What were Lanternware*Act's Notes in 1999?",
])
def test_pieces_of_a_longer_unknown_name(con, question):
    ex = _named(con, *GENERIC, (90, "Lantern Device Technologies, Inc."), (91, "Lanternware Systems, Inc."))
    assert ex.extract(question).resolved_ciks == ()


def test_a_possessive_is_no_typo(con):
    assert _named(con, (90, "Tarcos Corp."), (91, "Atarco Incorporated")).extract("What did Atarco's plants cost in 1996?").resolved_ciks == (91,)


@pytest.mark.parametrize("question,ciks", [
    ("How much did Apple pay for Starbucks, according to its 2019 10-K?", (5,)),
    ("How much did Apple pay for Starbucks, according to Starbucks' 2019 10-K?", (9,)),
    ("Did Apple or Starbucks sell more, according to its 2019 10-K?", (5, 9)),
    ("How much did Apple pay for Starbucks in 2019?", (5, 9)),
    ("What European Union rule did Starbucks expect in its 2019 10-K?", (9,)),
])
def test_the_company_whose_report_is_named(con, question, ciks):
    assert _named(con, (90, "European Lantern Company")).extract(question).resolved_ciks == ciks


def test_an_exchange_is_not_a_second_company(con):
    ex = _named(con, (90, "Nasdaq, Inc."))
    assert ex.extract("What price must Apple's stock keep to stay on the Nasdaq National Market in 2019?").resolved_ciks == (5,)
    assert ex.extract("What did Nasdaq earn in 2019?").resolved_ciks == (90,)


def test_a_joint_report_is_read_from_any_copy(con):
    ex = _named(con, (90, "Tarn Mills Inc."), (91, "Tarn Mills Inc."))
    coverage = Coverage({(90, 1996), (91, 1996), (90, 1997), (91, 1997), (91, 1998)})
    coverage.passages = {(90, 1996): 88, (91, 1996): 88, (90, 1997): 50, (91, 1997): 70, (91, 1998): 60}
    ex.company_resolver.coverage = coverage
    assert ex.extract("What did Tarn Mills sell in 1996?").resolved_ciks == (91,)
    assert ex.extract("What did Tarn Mills sell in 1997?").resolved_ciks == ()  # two different reports: ask


def test_a_city_is_not_a_company(con):
    con.execute("INSERT INTO facts VALUES (90, 'Revenues', 99999)")
    ex = _named(con, (90, "Lantern City Gas Company"), (91, "Lantern City Water Company"))
    assert ex.extract("How much space does the company lease in Lantern City?").resolved_ciks == ()


def test_rule_numbers_and_dates_before_the_corpus_are_no_report_year(con):
    ex = extractor(con)
    assert ex.extract("When did Starbucks adopt ASU 2018-15?").fiscal_years == ()
    assert ex.extract("With whom did Starbucks sign the contract dated January 8, 1988?").fiscal_years == ()
    assert ex.extract("What did Starbucks buy in fiscal 1988?").fiscal_years == (1988,)


@pytest.mark.parametrize("question,years,expected", [
    ("What did Starbucks pay in fiscal 2010?", {2011, 2012}, 2011),
    ("Which plant did Starbucks close in January 2010?", {2009, 2011}, 2009),   # told in the report filed that spring
    ("What did Starbucks pay in fiscal 2010?", {2009, 2013}, None),
    ("What did Starbucks pay, according to its fiscal 2010 10-K?", {2011}, None),  # that report itself is missing
])
def test_the_nearest_report(con, question, years, expected):
    policy = ScopePolicy(extractor(con), filtering_supported=True, coverage_pairs=frozenset((9, y) for y in years))
    assert policy.nearest_report(question, 9, 2010) == expected


@pytest.mark.parametrize("question", [
    "When do Apple's 10-1/4% Notes mature, according to its 2019 10-K?",
    "How much favorable prior year development did Apple record in 2019?",
    "What did Apple sell before March 18, 2019?",
])
def test_not_a_period(con, question):
    policy = ScopePolicy(extractor(con), filtering_supported=True)
    assert policy.precheck(question) is None and policy.decide(question).filters == {"cik": 5, "fiscal_year": 2019}


def test_the_successor_filed_that_year(con):
    ex = _named(con, (90, "Mapletech, Inc."), (91, "Mapletech Holdings, Inc."), (92, "Mapletech Lamps Corp."), coverage={(90, 1996), (91, 1999), (92, 1999)})
    assert ex.extract("What did Mapletech buy in 1999?").resolved_ciks == (91,)
    assert ex.extract("What did Mapletech buy in 1996?").resolved_ciks == (90,)
