"""P1-10 - portable tests for src.sql.ratio_calculator and its route in src.api.service (in-memory facts, no local data)."""
from types import SimpleNamespace

import duckdb
import pytest

from src.api import service
from src.sql.ratio_calculator import RATIOS, RatioCalculator, requested_figure, requested_ratio

BY_NAME = {r.name: r for r in RATIOS}
FACTS = {  # tag: (quarters, 2018 value, 2017 value)
    "Revenues": (4, 1000.0, 800.0), "CostOfRevenue": (4, 600.0, 500.0), "GrossProfit": (4, 400.0, 300.0),
    "OperatingIncomeLoss": (4, 150.0, 100.0), "NetIncomeLoss": (4, 90.0, 60.0), "IncomeTaxExpenseBenefit": (4, 30.0, 20.0),
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": (4, 120.0, 80.0),
    "Assets": (0, 1100.0, 900.0), "AssetsCurrent": (0, 500.0, 400.0), "LiabilitiesCurrent": (0, 250.0, 200.0),
    "StockholdersEquity": (0, 500.0, 400.0), "InventoryNet": (0, 130.0, 110.0), "AccountsPayableCurrent": (0, 70.0, 50.0),
    "AccountsReceivableNetCurrent": (0, 110.0, 90.0), "ResearchAndDevelopmentExpense": (4, 50.0, 40.0),
    "NetCashProvidedByUsedInOperatingActivities": (4, 200.0, 150.0), "PaymentsToAcquirePropertyPlantAndEquipment": (4, 80.0, 70.0),
}


def _con(facts=None, *, extra=(), filings=(("a1", "20181231", 2018),)):
    con = duckdb.connect()
    con.execute("CREATE TABLE submissions (adsh VARCHAR, cik INT, name VARCHAR, form VARCHAR, fiscal_year INT, period VARCHAR)")
    con.execute("CREATE TABLE facts (adsh VARCHAR, cik INT, tag VARCHAR, version VARCHAR, ddate VARCHAR, qtrs INT, uom VARCHAR, coreg VARCHAR, segments VARCHAR, value DOUBLE)")
    for adsh, period, year in filings:
        con.execute("INSERT INTO submissions VALUES (?, 7, 'ACME CO', '10-K', ?, ?)", [adsh, year, period])
    for tag, (quarters, now, before) in (FACTS if facts is None else facts).items():
        for date, value in (("20181231", now), ("20171231", before)):
            con.execute("INSERT INTO facts VALUES ('a1', 7, ?, 'us-gaap/2018', ?, ?, 'USD', NULL, NULL, ?)", [tag, date, quarters, value])
    for row in extra:
        con.execute("INSERT INTO facts VALUES (?, 7, ?, ?, ?, ?, ?, ?, ?, ?)", list(row))
    return con


def _value(name, con=None):
    result = RatioCalculator(con or _con()).compute(BY_NAME[name], cik=7, fiscal_year=2018)
    return result and result.value


@pytest.mark.parametrize("name,expected", [
    ("gross margin", 40.0), ("operating margin", 15.0), ("net profit margin", 9.0), ("effective tax rate", 25.0), ("current ratio", 2.0),
    ("working capital", 250.0), ("return on assets", 9.0), ("return on equity", 20.0), ("asset turnover", 1.0), ("inventory turnover", 5.0),
    ("days inventory outstanding", 73.0), ("days sales outstanding", 36.5), ("days payable outstanding", 36.5),
    ("R&D as a share of revenue", 5.0), ("capital expenditure as a share of revenue", 8.0), ("free cash flow", 120.0),
    ("revenue growth", 25.0), ("net income growth", 50.0),
])
def test_every_formula(name, expected):
    assert _value(name) == pytest.approx(expected)


def test_every_ratio_has_a_formula_test():
    assert len(RATIOS) == 18 and len(BY_NAME) == 18


def test_answer_names_the_formula_inputs_and_filing():
    result = RatioCalculator(_con()).compute(BY_NAME["return on equity"], cik=7, fiscal_year=2018)
    assert result.adsh == "a1" and result.inputs == {"net income": 90.0, "stockholders' equity": 500.0, "stockholders' equity (prior year)": 400.0}
    assert "20.0%" in result.text() and "average of this and last year's" in result.text() and "2018-12" in result.text()


def test_gross_margin_is_never_derived_from_a_cost_tag():
    assert _value("gross margin", _con({k: v for k, v in FACTS.items() if k != "GrossProfit"})) is None


def test_gross_margin_needs_consistent_figures():
    assert _value("gross margin", _con({**FACTS, "CostOfRevenue": (4, 300.0, 250.0)})) is None


def test_missing_negative_or_conflicting_figures_give_no_answer():
    assert _value("inventory turnover", _con({k: v for k, v in FACTS.items() if k != "InventoryNet"})) is None
    assert _value("return on equity", _con({**FACTS, "StockholdersEquity": (0, 500.0, -10.0)})) is None
    assert _value("effective tax rate", _con({**FACTS, "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": (4, -5.0, 1.0)})) is None
    clash = ("a1", "Assets", "us-gaap/2018", "20181231", 0, "USD", None, None, 1.0)
    assert _value("return on assets", _con(extra=[clash])) is None


def test_segment_subsidiary_quarter_custom_and_foreign_currency_rows_are_ignored():
    noise = [("a1", "Revenues", "us-gaap/2018", "20181231", 4, "USD", None, "Segment=A;", 5.0), ("a1", "Revenues", "us-gaap/2018", "20181231", 4, "USD", "Sub", None, 6.0),
             ("a1", "Revenues", "us-gaap/2018", "20181231", 1, "USD", None, None, 7.0), ("a1", "Revenues", "a1", "20181231", 4, "USD", None, None, 8.0),
             ("a1", "Revenues", "us-gaap/2018", "20181231", 4, "EUR", None, None, 9.0), ("a0", "Revenues", "us-gaap/2018", "20181231", 4, "USD", None, None, 10.0)]
    assert _value("operating margin", _con(extra=noise)) == pytest.approx(15.0)


def test_goods_and_services_costs_reported_apart_are_not_a_total():
    facts = {k: v for k, v in FACTS.items() if k != "CostOfRevenue"} | {"CostOfGoodsSold": (4, 300.0, 1.0), "CostOfServices": (4, 300.0, 1.0)}
    assert _value("inventory turnover", _con(facts)) is None


def test_unclear_filing_or_year_gives_no_answer():
    ratio = BY_NAME["current ratio"]
    assert RatioCalculator(_con(filings=(("a1", "20181231", 2018), ("a2", "20181231", 2018)))).compute(ratio, cik=7, fiscal_year=2018) is None
    assert RatioCalculator(_con(filings=(("a1", "20190131", 2018),))).compute(ratio, cik=7, fiscal_year=2018) is None   # January year end
    assert RatioCalculator(_con()).compute(ratio, cik=7, fiscal_year=2021) is None
    assert RatioCalculator(_con()).compute(ratio, cik=8, fiscal_year=2018) is None


@pytest.mark.parametrize("question,name", [
    ("What was Acme's gross margin in fiscal 2018?", "gross margin"), ("Calculate Acme's working capital ratio for FY2018.", "current ratio"),
    ("How much working capital did Acme have at the end of fiscal 2018?", "working capital"),
    ("What was Acme's R&D spending as a % of revenue in fiscal 2018?", "R&D as a share of revenue"),
    ("How much did Acme's revenue grow in fiscal 2018?", "revenue growth"), ("What was Acme's return on shareholders' equity in FY18?", "return on equity"),
    ("What was Acme's days payable outstanding in fiscal 2018? Round to two decimal places.", "days payable outstanding"),
])
def test_recognised_questions(question, name):
    assert requested_ratio(question, company_names=["acme"], fiscal_year=2018).name == name


@pytest.mark.parametrize("question", [
    "What was Acme's adjusted operating margin in fiscal 2018?", "What was the gross margin of Acme's cloud segment in fiscal 2018?",
    "What was Acme's gross margin in the third quarter of fiscal 2018?", "Why did Acme's gross margin fall in fiscal 2018?",
    "What was Acme's gross margin and operating margin in fiscal 2018?", "What was Acme's average gross margin in fiscal 2018?",
    "What was Acme's gross margin in fiscal 2018 and 2017?", "What gross margin does Acme target for fiscal 2018?",
    "What was Acme's days payable outstanding in fiscal 2018, defined as 365 times payables divided by sales?",
    "What was Acme's free cash flow excluding acquisitions in fiscal 2018?", "What was Acme's revenue in fiscal 2018?",
    "What was Acme's current ratio covenant in fiscal 2018?", "What was Acme's revenue growth in Europe in fiscal 2018?",
])
def test_anything_the_formula_would_ignore_is_not_answered(question):
    assert requested_ratio(question, company_names=["acme"], fiscal_year=2018) is None


class _Scope:
    def __init__(self, refusal=None, **fields):
        self.refusal, self.ignored = refusal, None
        self.u = SimpleNamespace(**{"resolved_ciks": (7,), "fiscal_years": (2018,), "filing_years": (), "unqualified_years": (),
                                    "company_mentions": (SimpleNamespace(name="acme"),), **fields})

    def understanding(self, question):
        return self.u

    def precheck(self, question, *, ignore=frozenset()):
        self.ignored = ignore
        return self.refusal


def _route(monkeypatch, scope, kind="fiscal_year"):
    monkeypatch.setattr(service, "classify_period", lambda q, u: SimpleNamespace(kind=kind))
    return service._try_ratio_route("What was Acme's current ratio in fiscal 2018?", scope, RatioCalculator(_con()))


def test_route_answers_with_the_filing_as_source(monkeypatch):
    scope = _Scope()
    out = _route(monkeypatch, scope)
    assert (out.status, out.citations, out.route, out.scope) == ("answered", ["a1"], "structured_xbrl", "structured_xbrl_ratio")
    assert scope.ignored == {"calculation"}  # every other refusal still applies


@pytest.mark.parametrize("scope,kind", [
    (_Scope(refusal=object()), "fiscal_year"), (_Scope(resolved_ciks=(7, 8)), "fiscal_year"), (_Scope(fiscal_years=(2017, 2018)), "fiscal_year"),
    (_Scope(filing_years=(2019,)), "fiscal_year"), (_Scope(), "subannual"),
])
def test_route_steps_aside(monkeypatch, scope, kind):
    assert _route(monkeypatch, scope, kind) is None


@pytest.mark.parametrize("question,name", [
    ("What was Acme's net income in fiscal 2018?", "net income"), ("How big was Acme's net loss in 2018?", "net income"),
    ("What were Acme's total sales in fiscal 2018?", "revenue"), ("How much did Acme spend on research and development in 2018?", "research and development expense"),
    ("How much cash did Acme have at the end of 2018?", "cash and cash equivalents"), ("What was Acme's stockholders' equity at the end of 2018?", "stockholders' equity"),
    ("What was Acme's cost of goods sold in fiscal 2018?", "cost of sales"),
    # Anything the whole-company, full-year figure would not answer:
    ("How much cash did Acme make in 2018?", None), ("What was Acme's net income per share in 2018?", None), ("What was Acme's cash flow in 2018?", None),
    ("What was Acme's revenue from Europe in 2018?", None), ("What was Acme's adjusted net income in 2018?", None),
    ("Why did Acme's revenue fall in 2018?", None), ("What were Acme's revenue and net income in 2018?", None), ("How much inventory did Acme write off in 2018?", None),
])
def test_requested_figure(question, name):
    figure = requested_figure(question, company_names=["acme"], fiscal_year=2018)
    assert (figure and figure.name) == name


def test_figure_text_has_the_full_amount_and_marks_a_loss():
    figure = requested_figure("What was Acme's net income in 2018?", company_names=["acme"], fiscal_year=2018)
    profit = RatioCalculator(_con({"NetIncomeLoss": (4, 802265000.0, 1.0)})).compute(figure, cik=7, fiscal_year=2018)
    loss = RatioCalculator(_con({"NetIncomeLoss": (4, -103270000.0, 1.0)})).compute(figure, cik=7, fiscal_year=2018)
    assert "$802,265,000," in profit.text() and profit.adsh == "a1"
    assert "-$103,270,000 (a loss)" in loss.text()


@pytest.mark.parametrize("question,name", [
    ("How large a dividend did Acme pay in fiscal 2018?", "total dividends paid"), ("How much did Acme pay in dividends in 2018?", "total dividends paid"),
    ("What was Acme's dividend in 2018?", None), ("What dividends per share did Acme pay in 2018?", None), ("What quarterly dividend did Acme pay in 2018?", None),
])
def test_total_dividends_only_when_the_total_is_meant(question, name):
    figure = requested_figure(question, company_names=["acme"], fiscal_year=2018)
    assert (figure and figure.name) == name
