"""P1-10 - fixed-formula ratios, and single figures as reported, from XBRL (opt-in: RATIO_CALCULATOR=true).

Every input comes from ONE 10-K: that filing's own current-year figures and, where a formula needs them, the prior-year
columns printed in the same filing. Nothing is estimated. `compute` returns None (the caller keeps its normal behavior) when
a figure is missing, reported with conflicting values, or makes the ratio meaningless (for example negative equity).

`requested_ratio` is deliberately strict: after the company name, the year and the ratio's own name are removed, every
remaining word must be on a short list of neutral words. "Adjusted", "segment", "quarter", "why" or a definition given in
the question therefore never reach a formula that would ignore them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from src.eval.truth_contract import SUPPORTED_FISCAL_YEAR_MAX, SUPPORTED_FORM, TAXONOMY_PREFIX
from src.router.understanding import mask_company_names

# The evaluation set starts in 2016; the data itself starts a year earlier, and a figure read from one filing needs no more than that filing.
FIRST_FISCAL_YEAR = 2015
# First reported tag wins. Order: the broadest total first.
REVENUE = ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
           "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet")
COST = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")
RECEIVABLES = ("AccountsReceivableNetCurrent", "ReceivablesNetCurrent")
PAYABLES = ("AccountsPayableCurrent", "AccountsPayableTradeCurrent")
PRETAX = ("IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
          "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments")
DIVIDENDS = ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock")
INSTANT_TAGS = frozenset({"Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "CashAndCashEquivalentsAtCarryingValue", "StockholdersEquity", "InventoryNet", *RECEIVABLES, *PAYABLES})
DURATION_TAGS = frozenset({"GrossProfit", "OperatingIncomeLoss", "NetIncomeLoss", "IncomeTaxExpenseBenefit", "CostOfServices",
                           "ResearchAndDevelopmentExpense", "NetCashProvidedByUsedInOperatingActivities",
                           "PaymentsToAcquirePropertyPlantAndEquipment", *DIVIDENDS, *REVENUE, *COST, *PRETAX})


class _Unavailable(Exception):
    pass


class _Filing:
    """Figures of one filing; records each one used, for the answer."""

    def __init__(self, values: dict[tuple[str, int], float | None]):
        self._values = values  # (tag, 0 = this year / 1 = prior year) -> value; None = conflicting values in the filing
        self.used: dict[str, float] = {}

    def has(self, tag: str, back: int = 0) -> bool:
        return (tag, back) in self._values

    def get(self, label: str, tags, back: int = 0) -> float:
        tags = (tags,) if isinstance(tags, str) else tags
        # One tag for both years: choosing by the current year keeps the pair comparable.
        tag = next((t for t in tags if self.has(t)), None)
        value = self._values.get((tag, back)) if tag else None
        if value is None:
            raise _Unavailable(label)
        self.used[label + (" (prior year)" if back else "")] = value
        return value

    def positive(self, label: str, tags, back: int = 0) -> float:
        value = self.get(label, tags, back)
        if value <= 0:
            raise _Unavailable(label)
        return value

    def average(self, label: str, tags) -> float:
        return (self.positive(label, tags) + self.positive(label, tags, 1)) / 2

    def revenue(self, back: int = 0) -> float:
        return self.positive("revenue", REVENUE, back)

    def cost(self) -> float:
        if not self.has("CostOfRevenue") and self.has("CostOfGoodsSold") and self.has("CostOfServices"):
            raise _Unavailable("cost of sales")  # goods and services are reported apart: neither is the total
        return self.positive("cost of sales", COST)

    def gross_profit(self) -> float:
        # Only when the company reports it: a cost-of-goods tag may cover part of the costs, and the margin would come out too high.
        revenue = self.revenue()
        gross = self.get("gross profit", "GrossProfit")
        if any(self.has(t) for t in COST):
            cost = next(v for t in COST if (v := self._values.get((t, 0))) is not None or self.has(t))
            if cost is None or abs(revenue - cost - gross) > 0.01 * revenue:
                raise _Unavailable("gross profit")  # the three reported figures do not describe the same total
        return gross


def _growth(f: _Filing, label: str, tags) -> float:
    return (f.get(label, tags) / f.positive(label, tags, 1) - 1) * 100


def _tax_rate(f: _Filing) -> float:
    return f.get("income tax expense", "IncomeTaxExpenseBenefit") / f.positive("income before tax", PRETAX) * 100


@dataclass(frozen=True)
class Ratio:
    name: str
    pattern: str
    formula: str
    unit: str  # percent | times | days | USD | reported
    compute: Callable[[_Filing], float]


_SALES = r"(?:total\s+|net\s+)?(?:revenues?|sales)"
_SHARE = rf"\s+as\s+a\s+(?:percent|percentage|share|proportion)\s+of\s+{_SALES}"
_GROWTH = (r"(?:(?:year[- ]over[- ]year|yoy|annual)\s+)?(?:(?:percent|percentage)\s+)?"
           r"(?:{x}\s+(?:growth(?:\s+rate)?|grow|change|increase|decrease|decline)|(?:growth|change|increase|decrease)\s+in\s+{x})")

RATIOS: tuple[Ratio, ...] = (
    Ratio("gross margin", r"gross\s+(?:profit\s+)?margin", "gross profit / revenue", "percent", lambda f: f.gross_profit() / f.revenue() * 100),
    Ratio("operating margin", r"operating\s+(?:profit\s+|income\s+)?margin", "operating income / revenue", "percent",
          lambda f: f.get("operating income", "OperatingIncomeLoss") / f.revenue() * 100),
    Ratio("net profit margin", r"net\s+(?:profit\s+|income\s+)?margin", "net income / revenue", "percent",
          lambda f: f.get("net income", "NetIncomeLoss") / f.revenue() * 100),
    Ratio("effective tax rate", r"effective\s+(?:income\s+)?tax\s+rate", "income tax expense / income before tax", "percent", _tax_rate),
    Ratio("current ratio", r"current\s+ratio|working\s+capital\s+ratio", "current assets / current liabilities", "times",
          lambda f: f.get("current assets", "AssetsCurrent") / f.positive("current liabilities", "LiabilitiesCurrent")),
    Ratio("working capital", r"(?:net\s+)?working\s+capital", "current assets - current liabilities", "USD",
          lambda f: f.get("current assets", "AssetsCurrent") - f.get("current liabilities", "LiabilitiesCurrent")),
    Ratio("return on assets", r"return\s+on\s+(?:average\s+)?(?:total\s+)?assets|roa", "net income / average of this and last year's total assets", "percent",
          lambda f: f.get("net income", "NetIncomeLoss") / f.average("total assets", "Assets") * 100),
    Ratio("return on equity", r"return\s+on\s+(?:average\s+)?(?:stockholders\s+|shareholders\s+)?equity|roe",
          "net income / average of this and last year's stockholders' equity", "percent",
          lambda f: f.get("net income", "NetIncomeLoss") / f.average("stockholders' equity", "StockholdersEquity") * 100),
    Ratio("asset turnover", r"(?:total\s+)?asset\s+turnover(?:\s+ratio)?", "revenue / average of this and last year's total assets", "times",
          lambda f: f.revenue() / f.average("total assets", "Assets")),
    Ratio("inventory turnover", r"inventory\s+turnover(?:\s+ratio)?", "cost of sales / average of this and last year's inventory", "times",
          lambda f: f.cost() / f.average("inventory", "InventoryNet")),
    Ratio("days inventory outstanding", r"days\s+inventory\s+outstanding|dio", "365 x average inventory / cost of sales", "days",
          lambda f: 365 * f.average("inventory", "InventoryNet") / f.cost()),
    Ratio("days sales outstanding", r"days\s+sales\s+outstanding|dso", "365 x average accounts receivable / revenue", "days",
          lambda f: 365 * f.average("accounts receivable", RECEIVABLES) / f.revenue()),
    Ratio("days payable outstanding", r"days\s+payables?\s+outstanding|dpo", "365 x average accounts payable / cost of sales", "days",
          lambda f: 365 * f.average("accounts payable", PAYABLES) / f.cost()),
    Ratio("R&D as a share of revenue", rf"(?:r&d|research\s+and\s+development)(?:\s+(?:expenses?|spending|costs?))?{_SHARE}", "research and development / revenue", "percent",
          lambda f: f.get("research and development", "ResearchAndDevelopmentExpense") / f.revenue() * 100),
    Ratio("capital expenditure as a share of revenue", rf"(?:capex|capital\s+(?:expenditures?|spending)){_SHARE}",
          "purchases of property and equipment / revenue", "percent",
          lambda f: f.get("purchases of property and equipment", "PaymentsToAcquirePropertyPlantAndEquipment") / f.revenue() * 100),
    Ratio("free cash flow", r"free\s+cash\s+flow|fcf", "cash from operations - purchases of property and equipment", "USD",
          lambda f: f.get("cash from operations", "NetCashProvidedByUsedInOperatingActivities")
          - f.get("purchases of property and equipment", "PaymentsToAcquirePropertyPlantAndEquipment")),
    Ratio("revenue growth", _GROWTH.format(x=_SALES), "revenue / prior-year revenue - 1", "percent", lambda f: _growth(f, "revenue", REVENUE)),
    Ratio("net income growth", _GROWTH.format(x=r"net\s+(?:income|earnings|profit)"), "net income / prior-year net income - 1", "percent",
          lambda f: _growth(f, "net income", "NetIncomeLoss")),
)

def _figure(name: str, pattern: str, tags) -> Ratio:
    return Ratio(name, pattern, "as reported", "reported", lambda f: f.get(name, tags))


# Balances and full-year amounts take different verbs: "cash did X make" is not the cash balance.
BALANCES: tuple[Ratio, ...] = (
    _figure("total assets", r"total\s+assets", "Assets"),
    _figure("total liabilities", r"total\s+liabilities", "Liabilities"),
    _figure("current assets", r"(?:total\s+)?current\s+assets", "AssetsCurrent"),
    _figure("current liabilities", r"(?:total\s+)?current\s+liabilities", "LiabilitiesCurrent"),
    _figure("stockholders' equity", r"(?:total\s+)?(?:stock|share)holders?\s+equity", "StockholdersEquity"),
    _figure("inventory", r"(?:total\s+)?inventor(?:y|ies)", "InventoryNet"),
    _figure("cash and cash equivalents", r"cash(?:\s+and\s+(?:cash\s+)?equivalents)?", "CashAndCashEquivalentsAtCarryingValue"),
)
FLOWS: tuple[Ratio, ...] = (
    Ratio("revenue", _SALES, "as reported", "reported", lambda f: f.revenue()),
    Ratio("cost of sales", r"cost\s+of\s+(?:goods\s+sold|products\s+sold|sales|revenues?)", "as reported", "reported", lambda f: f.cost()),
    _figure("gross profit", r"gross\s+profit", "GrossProfit"),
    _figure("operating income", r"operating\s+(?:income|profit|loss)|income\s+from\s+operations", "OperatingIncomeLoss"),
    _figure("net income", r"net\s+(?:income|earnings|profit|loss)", "NetIncomeLoss"),
    _figure("research and development expense", r"(?:r&d|research\s+and\s+development)(?:\s+(?:expenses?|spending|costs?))?", "ResearchAndDevelopmentExpense"),
    _figure("income tax expense", r"income\s+tax(?:es)?\s+expense", "IncomeTaxExpenseBenefit"),
    # "How large a dividend" means the total; a bare "dividend" may mean the amount per share.
    _figure("total dividends paid", r"(?:total\s+|cash\s+)*dividends|(?<=how large a )dividend|(?<=how big a )dividend", DIVIDENDS),
)
_BALANCE_VERBS = frozenset("hold held report reported".split())
_FLOW_VERBS = frozenset("make made earn earned generate generated report reported spend spent pay paid large".split())

_NEUTRAL = frozenset(("what was is were are the a an of for in at on s its it did does do have had how much many high low big by to from "
                      "fiscal year years fy ended ending end full annual report 10 k form filing according per based company inc corp "
                      "calculate compute work out give me tell show find please can could you value ratio rate level percent percentage "
                      "and round rounded one two 1 2 decimal place places as using").split())


def requested_ratio(question: str, *, company_names, fiscal_year: int) -> Ratio | None:
    """The one ratio a question asks for, or None if it asks for anything this module would not honor."""
    return _requested(question, RATIOS, frozenset(), company_names=company_names, fiscal_year=fiscal_year)


def requested_figure(question: str, *, company_names, fiscal_year: int) -> Ratio | None:
    """The one whole-company figure a question asks for, under the same strict rule as `requested_ratio`."""
    figure = _requested(question, BALANCES + FLOWS, _BALANCE_VERBS | _FLOW_VERBS, company_names=company_names, fiscal_year=fiscal_year)
    if figure is None:
        return None
    verbs = _BALANCE_VERBS if figure in BALANCES else _FLOW_VERBS
    return _requested(question, (figure,), verbs, company_names=company_names, fiscal_year=fiscal_year)


def _requested(question: str, choices: tuple[Ratio, ...], extra_words: frozenset[str], *, company_names, fiscal_year: int) -> Ratio | None:
    text = mask_company_names(question.casefold().replace("’", "'").replace("s' ", "s ").replace("%", " percent "), company_names)
    found = []
    for ratio in choices:
        match = re.search(rf"(?<![\w&])(?:{ratio.pattern})s?(?![\w&])", text)
        if match:
            found.append((match.end() - match.start(), ratio, match))
    if not found:
        return None
    _, ratio, match = max(found, key=lambda item: item[0])  # "working capital ratio" also contains "working capital"
    rest = text[:match.start()] + " " + text[match.end():]
    if any(re.search(rf"(?<![\w&])(?:{r.pattern})(?![\w&])", rest) for r in choices):
        return None  # two of them
    years = {str(fiscal_year), f"fy{fiscal_year}", f"fy{fiscal_year % 100:02d}"}
    if not all(word in _NEUTRAL or word in extra_words or word in years for word in re.findall(r"[^\W_]+", rest)):
        return None
    return ratio


@dataclass(frozen=True)
class RatioResult:
    ratio: Ratio
    value: float
    company: str
    fiscal_year: int
    period: str
    adsh: str
    inputs: dict[str, float]

    def text(self) -> str:
        if self.ratio.unit == "reported":
            value = f"-${-self.value:,.0f} (a loss)" if self.value < 0 and self.ratio.name in ("net income", "operating income") else \
                f"{'-' if self.value < 0 else ''}${abs(self.value):,.0f}"
            return f"{self.company}'s {self.ratio.name} for fiscal year {self.fiscal_year} (ended {self.period[:4]}-{self.period[4:6]}) was {value}, as reported in its 10-K."

        def money(v: float) -> str:
            return f"{'-' if v < 0 else ''}${abs(v) / 1e6:,.1f} million" if abs(v) >= 1e6 else f"{'-' if v < 0 else ''}${abs(v):,.0f}"
        shown = {"percent": f"{self.value:.1f}%", "times": f"{self.value:.2f}", "days": f"{self.value:.1f} days", "USD": money(self.value)}[self.ratio.unit]
        inputs = "; ".join(f"{label} {money(v)}" for label, v in self.inputs.items())
        return (f"{self.company}'s {self.ratio.name} for fiscal year {self.fiscal_year} (ended {self.period[:4]}-{self.period[4:6]}) was {shown}. "
                f"Calculated as {self.ratio.formula}. Reported figures used: {inputs}.")


class RatioCalculator:
    """Read-only; `con` is the already-open XBRL connection (a cursor is taken per call)."""

    def __init__(self, con):
        self._con = con

    def compute(self, ratio: Ratio, *, cik: int, fiscal_year: int) -> RatioResult | None:
        if not FIRST_FISCAL_YEAR <= fiscal_year <= SUPPORTED_FISCAL_YEAR_MAX:
            return None
        cur = self._con.cursor()
        try:
            filings = cur.execute("SELECT adsh, name, period FROM submissions WHERE cik = ? AND form = ? AND fiscal_year = ?",
                                  [cik, SUPPORTED_FORM, fiscal_year]).fetchall()
            if len(filings) != 1 or not re.fullmatch(r"\d{8}", str(filings[0][2] or "")):
                return None
            adsh, company, period = filings[0]
            if int(period[:4]) != fiscal_year:
                return None  # January-March year ends: "fiscal 2018" may mean either of two periods
            tags = sorted(INSTANT_TAGS | DURATION_TAGS)
            rows = cur.execute(f"""
                SELECT tag, ddate, qtrs, value FROM facts
                WHERE cik = ? AND adsh = ? AND tag IN ({','.join('?' * len(tags))}) AND ddate IN (?, ?) AND uom = 'USD'
                  AND coalesce(segments, '') = '' AND coalesce(coreg, '') = '' AND version LIKE '{TAXONOMY_PREFIX}%'
                  AND value IS NOT NULL AND NOT isnan(value) AND NOT isinf(value)
            """, [cik, adsh, *tags, period, f"{fiscal_year - 1}{period[4:]}"]).fetchall()
        finally:
            cur.close()
        values: dict[tuple[str, int], float | None] = {}
        for tag, ddate, qtrs, value in rows:
            if qtrs != (0 if tag in INSTANT_TAGS else 4):
                continue
            key = (tag, 0 if ddate == period else 1)
            values[key] = value if values.get(key, value) == value else None
        filing = _Filing(values)
        try:
            result = ratio.compute(filing)
        except _Unavailable:
            return None
        return RatioResult(ratio, result, company, fiscal_year, period, adsh, filing.used)


__all__ = ["BALANCES", "FLOWS", "RATIOS", "Ratio", "RatioCalculator", "RatioResult", "requested_figure", "requested_ratio"]
