"""Comparisons, calculations and record look-ups over exact XBRL figures (opt-in with RATIO_CALCULATOR, like the ratio calculator).

`FigureAnalytics.answer` returns None unless it understands the WHOLE question: once company names, years, figures and operations
are taken out, every remaining word must be on a short list of neutral words. "iPhone revenue", "why did revenue fall" or
"adjusted margin" therefore stay with the routes that read filing text; they never reach a formula that would ignore the
word that matters. Runs after the input guard. Reads only; never calls a model.

Rules a reader can rely on:
- a figure is what the filer's own 10-K for that year reported; if a later 10-K restated it, the answer says so;
- growth into year Y compares the two columns of Y's own 10-K, so a changed accounting standard cannot distort it;
- a missing figure is reported as unavailable, never as zero, and nothing is estimated.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.eval.truth_contract import SUPPORTED_FISCAL_YEAR_MAX, SUPPORTED_FISCAL_YEAR_MIN
from src.router.understanding import mask_company_names, normalize_query
from src.sql.annual_facts import METRIC, METRICS, AnnualFacts, Fact, Metric

REASON_COMPANY_REQUIRED = "scope_company_required"
REASON_PERIOD_REQUIRED = "scope_period_required"
REASON_YEAR_UNSUPPORTED = "scope_fiscal_year_unsupported"
REASON_NOT_IN_CORPUS = "scope_not_in_corpus"
REASON_NO_EVIDENCE = "scope_no_evidence"
WINDOW = f"{SUPPORTED_FISCAL_YEAR_MIN}-{SUPPORTED_FISCAL_YEAR_MAX}"
MAX_COMPANIES = 10

_Y = r"(?:19|20)\d{2}"
_FY = r"(?:fiscal\s+(?:years?\s+)?|fy\s*|financial\s+years?\s+)?"
_YEAR_RANGE = re.compile(rf"\b{_FY}({_Y})\s*(?:-|to|through|thru|until)\s*{_FY}({_Y})\b|\bbetween\s+{_FY}({_Y})\s+and\s+{_FY}({_Y})\b")
_YEAR = re.compile(rf"\b{_FY}({_Y})\b")
_ACCESSION = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")
_CIK = re.compile(r"\bcik\s*(?:no\.?|number|#|:)?\s*0*(\d{1,10})\b")
_QUARTER = re.compile(r"\bq([1-4])\b|\b(first|second|third|fourth)\s+(?:fiscal\s+)?quarter\b")
_QUARTER_WORD = {"first": 1, "second": 2, "third": 3, "fourth": 4}
_FULL_YEAR = re.compile(r"\b(?:full|entire|whole)[\s-]+(?:fiscal\s+)?year\b")
_FICTIONAL = re.compile(r"\b(?:fictional|fictitious|hypothetical|imaginary|made[\s-]up|invented)\s+(?:company|corporation|firm|business)\b")
_SECTOR = re.compile(r"\b(?:sector|industry)\b")
# How to treat gaps is what this module does anyway; the condition itself asks for nothing.
_INSTRUCTION = re.compile(r"\bdo\s+not\s+(?:replace|estimate|assume|guess|interpolate|fill)\b[^.?!]*"
                          r"|\bif\s+[^.?!]*\b(?:outside|not\s+(?:in|part\s+of|indexed|available|found)|missing|unavailable)\b[^.?!]*"
                          r"|\b(?:highlight|identify|flag|mark|note|show)\s+(?:any\s+|all\s+)?missing\s+(?:years?|points?|values?|data)\b")


@dataclass(frozen=True)
class Ratio:
    key: str
    label: str
    pattern: str
    top: str
    bottom: str
    formula: str


_OF_REVENUE = r"\s+as\s+a\s+(?:percent|percentage|share|proportion)\s+of\s+(?:total\s+|net\s+)?(?:revenues?|sales)"
RATIOS: tuple[Ratio, ...] = (
    Ratio("operating_margin", "operating margin", r"operating\s+(?:profit\s+|income\s+)?margins?|operating\s+income" + _OF_REVENUE,
          "operating_income", "revenue", "operating income / revenue"),
    Ratio("gross_margin", "gross margin", r"gross\s+(?:profit\s+)?margins?", "gross_profit", "revenue", "gross profit / revenue"),
    Ratio("net_margin", "net profit margin", r"(?:net\s+)?(?:profit\s+|income\s+)?margins?(?:\s*\(\s*net\s+income\s+divided\s+by\s+(?:total\s+)?revenue\s*\))?|net\s+income" + _OF_REVENUE,
          "net_income", "revenue", "net income / revenue"),
    Ratio("liabilities_to_assets", "liabilities-to-assets ratio",
          r"(?:total\s+)?(?:liabilit(?:y|ies)|debt)[\s-]+to[\s-]+(?:total[\s-]+)?assets?(?:\s+ratio)?"
          r"|(?:total\s+)?liabilities\s+as\s+a\s+(?:percent|percentage|share|proportion)\s+of\s+(?:total\s+)?assets",
          "liabilities", "assets", "total liabilities / total assets"),
    Ratio("rnd_share", "R&D as a share of revenue", rf"(?:{METRIC['rnd'].pattern}){_OF_REVENUE}", "rnd", "revenue", "research and development expense / revenue"),
)

_CAGR = re.compile(r"\b(?:cagr|compound\s+annual\s+growth(?:\s+rate)?)\b")
_GROWTH = re.compile(r"\b(?:year[\s-]+over[\s-]+year|yoy)\b(?:\s+(?:growth|change|percentage|percent|difference|increase|decrease))*(?:\s+rates?)?"
                     r"|\b(?:annual\s+)?(?:growth|percent(?:age)?\s+(?:change|difference|increase|decrease))(?:\s+rates?)?\b|\b(?:grew|grow|growing)\b(?:\s+(?:faster|fastest|more|most))?")
_DIFFERENCE = re.compile(r"\b(?:(?:dollar|absolute)\s+)?differences?\b")
_RANK = re.compile(r"\brank(?:ed|ing)?\b|\b(?:from\s+)?(?:highest|largest|lowest|smallest)(?:\s+to\s+(?:lowest|smallest|highest|largest))?\b|\b(?:higher|larger|greater|bigger|lower|smaller)\b")
_ASCENDING = re.compile(r"\b(?:lowest|smallest)\s+to\b")
_RECORD = re.compile(r"\b(?:filing\s+dates?|filed|reporting\s+periods?|accession(?:\s+numbers?)?|adsh)\b|\(\s*period\s*\)")
_LATEST = re.compile(r"\b(?:most\s+recent|latest)\b")
_SAME_COMPANY = re.compile(r"\b(?:former|previous|old|prior)\s+names?\b")
_CROSS_CHECK = re.compile(r"\bcross[\s-]+check\b.*\btext\b|\btext\s+(?:chunks?|passages?)\b.*\bmatch(?:es)?\b")
_COMPLETE = re.compile(r"\bcomplete(?:ness)?\b")
_DIMENSIONS = re.compile(r"\b(?:co-?\s*registrants?|coreg|segments?)\b(?:\s*\(\s*(?:coreg|segments?)\s*\))?")
_PERIOD_TYPES = re.compile(r"\b(?:annual|duration)\s+(?:facts?|figures?|values?)\b.*\b(?:point[\s-]+in[\s-]+time|instant|balance\s+sheet)\b"
                           r"|\b(?:point[\s-]+in[\s-]+time|instant)\b.*\b(?:annual|duration)\s+(?:facts?|figures?|values?)\b")
_QTRS = re.compile(r"\(?\s*\bqtrs?\b(?:\s*(?:=|equals?|is|value|of|values?))*\s*[0-4]?\s*\)?")

# Words that ask for nothing beyond what every answer here shows (value, tag, unit, period, accession).
_NEUTRAL = frozenset("""
a an the and or of for in on at to by from with between versus vs than its their his it this that these those which what who was were is are be did does do
has have had how much many between during over across each every all any both per as using use based via under against
show give tell find list create generate prepare draw make produce display showing them look up provide report reported reports reporting state display present retrieve get check verify confirm include including included
includes whether contain contains test select please can could you me also then now compare comparing comparison calculate compute determine
company companies firm firms corporation corp inc co ltd plc sec edgar filing filings submissions submission database dataset data sample index indexed
annual annually yearly year years fiscal fy full 10-k 10-ks 10k form
fact facts financial figure figures value values amount amounts exact exactly formula formulas source sources structured supporting supports support
xbrl tag tags taxonomy version unit units uom usd dollar dollars currency ddate date dates number numbers numeric
table row rows column columns record records name names same resolve resolves resolved cik adsh accession item
bar simple chart graph plot result results total s it's respectively end ended ending latest most recent alongside its own one two three
debt equals equal match matches matched matching concept cross
""".split())


@dataclass
class Plan:
    ciks: tuple[int, ...] = ()
    years: tuple[int, ...] = ()
    metrics: tuple[Metric, ...] = ()
    ratios: tuple[Ratio, ...] = ()
    ops: frozenset[str] = frozenset()
    quarters: tuple[int, ...] = ()
    unknown: tuple[str, ...] = ()
    text: str = ""

    @property
    def understood(self) -> bool:
        return not self.unknown


@dataclass
class Result:
    status: str
    answer: str
    citations: list[str] = field(default_factory=list)
    reason_code: str | None = None
    scope: str = "structured_analytics"


def _reject(code: str, message: str) -> Result:
    return Result("rejected", message, [], code, f"analytics_{code}")


def years_in(text: str) -> tuple[int, ...]:
    """Every year asked for, ranges filled in. Expects normalized, lower-case text without accession numbers."""
    out = set()
    for m in _YEAR_RANGE.finditer(text):
        first, last = sorted(int(y) for y in m.groups() if y)
        out.update(range(first, last + 1))
    out.update(int(y) for y in _YEAR.findall(text))
    return tuple(sorted(out))


def parse(question: str, understanding) -> Plan:
    text = normalize_query(question).casefold().replace('"', " ").replace("s' ", "s ")
    text = mask_company_names(text, sorted((m.name for m in getattr(understanding, "company_mentions", ()) or ()), key=len, reverse=True))
    text = re.sub(r"'s\b", " ", text)
    ops, whole = set(), text
    ciks = list(getattr(understanding, "resolved_ciks", ()) or ())
    text = _INSTRUCTION.sub(" ", text)
    if _ACCESSION.search(text):
        ops.add("accession")
    text = _ACCESSION.sub(" ", text)
    text = _CIK.sub(" ", text)
    asks_dimensions = bool(re.search(r"\bco-?\s*registrants?\b|\bcoreg\b|\(\s*segments?\s*\)", text))   # "segment revenue" asks for a segment's figure instead
    if _PERIOD_TYPES.search(text):
        ops.add("period_types")
        text = re.sub(r"\bdifference\s+between\b|\bpoint[\s-]+in[\s-]+time\b|\bbalance\s+sheet\b|\bduration\b|\binstant\b", " ", text)
    if "qtrs" in text:
        ops.add("qtrs")
    text = _QTRS.sub(" ", text)
    years = years_in(text)
    text = _YEAR.sub(" ", _YEAR_RANGE.sub(" ", text))
    quarters = tuple(sorted({int(a) if a else _QUARTER_WORD[b] for a, b in _QUARTER.findall(text)}))
    text = _QUARTER.sub(" ", text)
    if quarters and _FULL_YEAR.search(text):
        ops.add("full_year")
    if re.search(r"\b(?:each|every)\s+(?:fiscal\s+)?year\b|\bannual\b", text):
        ops.add("each_year")
    for name, rx in (("latest", _LATEST), ("cross_check", _CROSS_CHECK), ("complete", _COMPLETE), ("dimensions", _DIMENSIONS), ("same_company", _SAME_COMPANY)):
        if rx.search(text) and (name != "dimensions" or asks_dimensions):
            ops.add(name)
    text = re.sub(r"\bcross[\s-]+check\b|\b(?:discussed|text|chunks?|passages?)\b", " ", text) if "cross_check" in ops else text
    text = _SAME_COMPANY.sub(" ", _COMPLETE.sub(" ", text))
    if "dimensions" in ops:
        text = re.sub(r"\bdimensions?\b", " ", _DIMENSIONS.sub(" ", text))
    ratios = []
    for ratio in RATIOS:
        rx = re.compile(rf"(?<![\w&])(?:{ratio.pattern})(?![\w&])")
        if rx.search(text):
            ratios.append(ratio)
            text = rx.sub(" ", text)
    for name, rx in (("cagr", _CAGR), ("growth", _GROWTH), ("difference", _DIFFERENCE), ("rank", _RANK), ("record", _RECORD)):
        if rx.search(text):
            ops.add(name)
            text = rx.sub(" ", text)
    if _ASCENDING.search(whole):
        ops.add("ascending")
    found = []
    for metric in METRICS:
        rx = re.compile(rf"(?<![\w&])(?:{metric.pattern})(?![\w&])")
        if m := rx.search(text):
            found.append((m.start(), metric))
            text = rx.sub(lambda hit: " " * len(hit.group()), text)
    metrics = tuple(m for _, m in sorted(found, key=lambda f: f[0]))
    words = re.findall(r"10-ks?\b|[^\W_]+(?:'[^\W_]+)?|[&%$]", text)
    unknown = tuple(w for w in words if w not in _NEUTRAL)
    return Plan(tuple(dict.fromkeys(ciks)), years, metrics, tuple(ratios), frozenset(ops), quarters, unknown, whole)


def money(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.0f}"


def _table(header, rows) -> str:
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in (header, ["---"] * len(header), *rows))


class FigureAnalytics:
    def __init__(self, store: AnnualFacts, *, coverage=None):
        self.store = store
        self._coverage = coverage or (lambda: None)   # -> the (cik, year) pairs that have filing text, when known

    # ---- question -> answer
    def answer(self, question: str, understanding) -> Result | None:
        plan = parse(question, understanding)
        blocked = any(a.code in ("ambiguous_company_name", "overlapping_company_mentions", "unknown_cik")
                      for a in getattr(understanding, "ambiguities", ()) or ())
        asks_figure = bool(plan.metrics or plan.ratios)
        if asks_figure and _FICTIONAL.search(plan.text):
            return _reject(REASON_NOT_IN_CORPUS, "One of the companies is described as fictional. A company that files nothing with the SEC has no figures "
                                                 "here, so no comparison or ranking was made. Ask about the real company alone to get its figure.")
        if asks_figure and not plan.ciks and _SECTOR.search(plan.text):
            return _reject(REASON_COMPANY_REQUIRED, "The data has no sector or industry field, so a group of companies cannot be selected that way. "
                                                    "Name the companies to compare.")
        if not plan.understood or blocked:
            return None
        if "accession" in plan.ops:
            return self._accession(plan)
        if "record" in plan.ops and not asks_figure:
            return self._records(plan) if plan.ciks else None
        if not asks_figure:
            return None
        if not plan.ciks:
            return _reject(REASON_COMPANY_REQUIRED, "Which company? The question names a figure but no company, and totals across all filers are not calculated. "
                                                    "Add a company name or CIK.")
        if len(plan.ciks) > MAX_COMPANIES:
            return None
        if not plan.years:
            return _reject(REASON_PERIOD_REQUIRED, f"Which fiscal year? No year is assumed. Exact figures are available for fiscal years {WINDOW}.")
        outside = [y for y in plan.years if not SUPPORTED_FISCAL_YEAR_MIN <= y <= SUPPORTED_FISCAL_YEAR_MAX]
        if outside and len(plan.ciks) == len(plan.years) == 1:
            return None   # one figure from another year: the text route may have that filing, and refuses it otherwise
        if outside:
            return _reject(REASON_YEAR_UNSUPPORTED, f"Exact figures are supported for fiscal years {WINDOW} only; the question also needs "
                                                    f"{', '.join(map(str, outside))}. No partial result was calculated.")
        absent = [c for c in plan.ciks if not any(self.store.filing(c, y) for y in plan.years)]
        simple = len(plan.ciks) == len(plan.years) == 1 and not plan.ops
        if absent and simple and (self.store.filings(plan.ciks[0], years=plan.years) or (plan.ciks[0], plan.years[0]) in (self._coverage() or ())):
            return None   # a filing exists but has no clean 10-K figure here: the other routes may still find it
        if absent:
            return self._absent(plan, absent)
        if plan.quarters:
            return self._quarters(plan)
        if "cross_check" in plan.ops and any((c, y) in (self._coverage() or ()) for c in plan.ciks for y in plan.years):
            return None   # the filing's text is indexed: the text route can read it
        return self._figures(plan)

    def split(self, question: str, understand) -> tuple[Result, str] | None:
        """A figure question followed by a separate one ("... revenue? Also explain what risks ..."): (answer to the first, the rest)."""
        text = normalize_query(question).strip()
        for m in re.finditer(r"(?<=[.?!])\s+(?=[A-Z])|,?\s+and\s+(?=(?:what|why|how|explain|describe|summarize)\b)", text):
            first, rest = text[:m.start()].strip(), text[m.end():].strip()
            if len(rest.split()) < 3:
                continue
            result = self.answer(first, understand(first))
            if result is None:
                continue
            u, before = understand(rest), understand(first)
            if not u.resolved_ciks and len(before.resolved_ciks) == 1:
                name = before.company_mentions[0].name.title() if before.company_mentions else f"CIK {before.resolved_ciks[0]}"
                rest = f"{rest.rstrip('?. ')} for {name}?"
            if not u.fiscal_years and len(before.fiscal_years) == 1:
                rest = f"{rest.rstrip('?. ')} in fiscal year {before.fiscal_years[0]}?"
            return result, rest
        return None

    # ---- parts
    def _name(self, cik: int) -> str:
        filings = self.store.filings(cik, annual_only=False)
        return filings[-1].company if filings else f"CIK {cik}"

    def _absent(self, plan: Plan, absent) -> Result:
        notes = []
        for cik in absent:
            have = [f.fiscal_year for f in self.store.filings(cik)]
            name = self._name(cik)
            notes.append((name if name.startswith("CIK ") else f"{name} (CIK {cik})") + f" has no usable 10-K for {self._span(plan.years)} in this database"
                         + (f"; its 10-Ks here start with fiscal year {min(have)}" if have and min(have) > max(plan.years) else "") + ".")
        others = [self._name(c) for c in plan.ciks if c not in absent]
        if others:
            notes.append(f"The comparison was therefore not made. {', '.join(others)} can be asked about separately.")
        return _reject(REASON_NOT_IN_CORPUS, " ".join(notes))

    @staticmethod
    def _span(years) -> str:
        return f"fiscal year {years[0]}" if len(years) == 1 else f"fiscal years {years[0]}-{years[-1]}"

    def _records(self, plan: Plan) -> Result | None:
        annual = bool(re.search(r"\b10-?ks?\b|\bannual\s+report", plan.text)) or "latest" in plan.ops
        rows, citations = [], []
        for cik in plan.ciks:
            found = self.store.filings(cik, years=plan.years or None, annual_only=annual)
            for f in found[-1:] if "latest" in plan.ops else found:
                rows.append((f.company, f.cik, f.form, f"{f.fiscal_year} {f.fp or ''}".strip(), f.period, f.filed, f.adsh))
                citations.append(f.adsh)
        if not rows:
            return _reject(REASON_NO_EVIDENCE, "No filing record was found for that company and period.")
        if not plan.years and "latest" not in plan.ops:
            return None
        head = f"{rows[0][0]} is CIK {rows[0][1]}. Its most recent 10-K in this database:" if "latest" in plan.ops and len(rows) == 1 else \
            f"{len(rows)} filing record(s) ({'10-K only' if annual else '10-K and 10-Q'}), dates as YYYYMMDD:"
        return Result("answered", head + "\n\n" + _table(("Company", "CIK", "Form", "Fiscal year", "period", "filed", "adsh"), rows), list(dict.fromkeys(citations)))

    def _accession(self, plan: Plan) -> Result | None:
        adsh = _ACCESSION.search(plan.text).group()
        filings = self.store.by_accession(adsh)
        if not filings:
            return _reject(REASON_NO_EVIDENCE, f"Accession number {adsh} is not in this database.")
        if len(filings) > 1 or filings[0].form != "10-K" or not (plan.metrics or plan.ratios or "record" in plan.ops):
            return None
        filing = filings[0]
        metrics = plan.metrics or (METRIC["revenue"], METRIC["net_income"], METRIC["assets"])
        facts = [(m, filing.fact(m)) for m in metrics]
        if not any(f for _, f in facts):
            return _reject(REASON_NO_EVIDENCE, f"None of the requested figures was found in {adsh}.")
        lines = [f"{filing.company} (CIK {filing.cik}), {filing.form} for fiscal year {filing.fiscal_year}, period {filing.period}, filed {filing.filed}, accession {adsh}:",
                 "", self._facts_table([f for _, f in facts if f])]
        lines += [f"{m.label}: not reported as a whole-company figure in this filing." for m, f in facts if f is None]
        lines += self._tag_notes(plan, [f for _, f in facts if f])
        return Result("answered", "\n".join(lines), [adsh])

    def _facts_table(self, facts: list[Fact]) -> str:
        return _table(("Company", "Fiscal year", "Figure", "Value", "XBRL tag", "uom", "ddate", "qtrs", "Taxonomy", "Accession (adsh)"),
                      [(f.company, f.fiscal_year, METRIC[f.metric].label, money(f.value), f.tag, f.unit, f.ddate, f.qtrs, f.version, f.adsh) for f in facts])

    @staticmethod
    def _tag_notes(plan: Plan, facts: list[Fact]) -> list[str]:
        if re.search(r"\brevenues\s+(?:fact|tag)|\bexact\s+revenues\b", plan.text) and (other := {f.tag for f in facts if f.metric == "revenue"} - {"Revenues"}):
            return [f"Note: the filing does not use the tag Revenues; it reports total revenue under {', '.join(sorted(other))}."]
        return []

    def _quarters(self, plan: Plan) -> Result | None:
        if plan.ratios or plan.ops & {"cagr", "growth", "rank", "difference"}:
            return None
        facts, missing = [], []
        for cik in plan.ciks:
            for year in plan.years:
                for metric in plan.metrics:
                    for q in plan.quarters:
                        fact = self.store.quarter(cik, year, q, metric)
                        facts += [(f"Q{q}", fact)] if fact else []
                        missing += [] if fact else [f"{self._name(cik)} Q{q} {year} {metric.label}"]
                    if "full_year" in plan.ops:
                        fact = self.store.annual(cik, year, metric)
                        facts += [("full year", fact)] if fact else []
                        missing += [] if fact else [f"{self._name(cik)} full-year {year} {metric.label}"]
        if not facts:
            return _reject(REASON_NO_EVIDENCE, "No exact quarterly figure was found: " + "; ".join(missing) + ".")
        lines = [f"{f.company} {METRIC[f.metric].label}, fiscal {label} {f.fiscal_year}: {money(f.value)}" for label, f in facts]
        lines += ["", self._facts_table([f for _, f in facts]), "",
                  "Quarters are the company's own fiscal quarters. A quarterly figure (qtrs = 1) comes from that quarter's 10-Q, a full-year figure (qtrs = 4) from the 10-K."]
        if missing:
            lines.append("Unavailable (not estimated): " + "; ".join(missing) + ".")
        return Result("answered", "\n".join(lines), list(dict.fromkeys(f.adsh for _, f in facts)))

    def _figures(self, plan: Plan) -> Result | None:
        metrics = list(plan.metrics)
        for ratio in plan.ratios:
            metrics += [METRIC[k] for k in (ratio.top, ratio.bottom) if METRIC[k] not in metrics]
        if "period_types" in plan.ops:
            metrics = metrics if any(not m.instant for m in metrics) else [METRIC["revenue"], *metrics]
        facts: dict[tuple[int, int, str], Fact] = {}
        missing = []
        for cik in plan.ciks:
            for metric in metrics:
                for year in plan.years:
                    fact = self.store.annual(cik, year, metric)
                    if fact is not None:
                        facts[cik, year, metric.key] = fact
                    else:
                        missing.append(f"{self._name(cik)} {metric.label} {year}")
        if not facts and len(plan.ciks) == len(plan.years) == 1:
            return None   # the filing may state it under another tag or in its text
        if not facts:
            return _reject(REASON_NO_EVIDENCE, "No exact figure was found: " + "; ".join(missing) + ".")
        extra: list[Fact] = []   # figures used in a calculation but not asked for by year
        lines = self._lead(plan, facts, missing)
        if len(facts) == 1 and not plan.ratios and not plan.ops & {"cagr", "growth"}:
            only = next(iter(facts.values()))
            lines.append(f"{only.company} {METRIC[only.metric].label}, fiscal year {only.fiscal_year}: {money(only.value)}")
        lines += self._ratio_lines(plan, facts) + self._change_lines(plan, facts, extra) + self._order_lines(plan, facts)
        shown = list(facts.values())
        lines += [""] if lines else []
        lines.append(self._facts_table(shown))
        notes = self._notes(plan, facts, metrics)
        if missing:
            notes.insert(0, "Unavailable (not estimated, not counted as zero): " + "; ".join(missing) + ".")
        if notes:
            lines += ["", *notes]
        return Result("answered", "\n".join(lines), list(dict.fromkeys(f.adsh for f in (*shown, *extra))))

    def _lead(self, plan: Plan, facts, missing) -> list[str]:
        lines, values = [], list(facts.values())
        if "same_company" in plan.ops and len(plan.ciks) == 1:
            names = sorted({f.company for f in self.store.filings(plan.ciks[0], annual_only=False)})
            lines.append(f"Yes: both names resolve to CIK {plan.ciks[0]}. Names on its filings: {', '.join(names)}.")
        if "period_types" in plan.ops:
            lines.append("An annual fact covers a period: qtrs = 4 means the four quarters ending on ddate (revenue, income). A balance-sheet fact such as Assets is the "
                         "balance on one date: qtrs = 0, and ddate is that date. Both of the figures below come from the same filing.")
        elif "qtrs" in plan.ops and not plan.quarters:
            lines.append("qtrs = " + ", ".join(f"{q} for {', '.join(sorted({METRIC[f.metric].label for f in values if f.qtrs == q}))}"
                                               for q in sorted({f.qtrs for f in values})) + ". An annual amount has qtrs = 4; a balance on a date has qtrs = 0.")
        if "complete" in plan.ops:
            lines.append(f"{'Incomplete' if missing else 'Complete'}: {len(facts)} of {len(facts) + len(missing)} requested annual facts are present for {self._span(plan.years)}.")
        if re.search(r"\b(?:usd|uom)\b", plan.text):
            lines.append("The figures below are reported in USD (uom = USD).")
        if "cross_check" in plan.ops:
            lines.append("The text half of this check is not possible: this filing's text is not in the passage index, so only the XBRL figure can be given.")
        if "dimensions" in plan.ops:
            lines.append("The figures below are whole-company totals: coreg and segments are both empty.")
            for f in values:
                segments, coreg, all_segments, all_coreg = self.store.dimension_counts(f.cik, f.adsh, f.tag)
                lines.append(f"- {f.fiscal_year}: for {f.tag} the filing has {segments} row(s) with segments and {coreg} with coreg; across all tags it has {all_segments} and {all_coreg}. None of them is used here.")
        return lines

    def _ratio_lines(self, plan: Plan, facts) -> list[str]:
        lines = []
        for ratio in plan.ratios:
            values = []
            for year in plan.years:
                for cik in plan.ciks:
                    top, bottom = facts.get((cik, year, ratio.top)), facts.get((cik, year, ratio.bottom))
                    if top is None or bottom is None or bottom.value <= 0:
                        lines.append(f"{self._name(cik)} {ratio.label} {year}: unavailable, a figure it needs is missing.")
                        continue
                    value = top.value / bottom.value * 100
                    values.append((year, value, top.company))
                    lines.append(f"{top.company} {ratio.label} {year} = {money(top.value)} / {money(bottom.value)} = {value:.2f}%")
            if values:
                lines.append(f"Formula: {ratio.label} = {ratio.formula}." + (" Total liabilities are used as debt." if ratio.key == "liabilities_to_assets" and "debt" in plan.text else ""))
                lines += self._ranking(plan, ratio.label, values, "{:.2f}%")
        return lines

    def _ranking(self, plan: Plan, label: str, values, fmt: str) -> list[str]:
        if len(plan.ciks) < 2:
            return []
        lines = []
        for year in plan.years:
            row = sorted(((v, name) for y, v, name in values if y == year), key=lambda r: r[0], reverse="ascending" not in plan.ops)
            if len(row) > 1:
                order = "lowest to highest" if "ascending" in plan.ops else "highest to lowest"
                lines.append(f"{label[0].upper() + label[1:]} {year}, {order}: " + "; ".join(f"{i}. {name} ({fmt.format(v) if '%' in fmt else money(v)})" for i, (v, name) in enumerate(row, 1)) + ".")
        return lines

    def _order_lines(self, plan: Plan, facts) -> list[str]:
        """Rankings and differences of the figures themselves."""
        lines = []
        if plan.ratios:
            return lines
        for metric in plan.metrics:
            values = [(year, f.value, f.company) for (_, year, key), f in facts.items() if key == metric.key]
            if "rank" in plan.ops or (len(plan.years) == 1 and not plan.ops & {"cagr", "growth"}):
                lines += self._ranking(plan, metric.label, values, "money")
            if "rank" in plan.ops and len(plan.ciks) == 1 and len(values) > 1:
                order = sorted(values, key=lambda v: v[1], reverse="ascending" not in plan.ops)
                lines.append(f"{values[0][2]} {metric.label} by fiscal year, {'lowest to highest' if 'ascending' in plan.ops else 'highest to lowest'}: "
                             + "; ".join(f"{year} ({money(value)})" for year, value, _ in order) + ".")
            if "difference" in plan.ops and len(plan.ciks) == 2:
                year = plan.years[-1]
                a, b = (facts.get((c, year, metric.key)) for c in plan.ciks)
                lines.append(f"Difference in {metric.label} {year}: {a.company} {money(a.value)} - {b.company} {money(b.value)} = {money(a.value - b.value)}" if a and b else
                             f"Difference in {metric.label} {year}: unavailable, one of the figures is missing.")
        return lines

    def _change_lines(self, plan: Plan, facts, extra: list[Fact]) -> list[str]:
        lines = []
        if not plan.ops & {"cagr", "growth"} or plan.ratios:
            return lines
        first, last = plan.years[0], plan.years[-1]
        for metric in plan.metrics:
            rates = []
            overall = "cagr" in plan.ops or (len(plan.years) > 2 and len(plan.ciks) > 1)
            if "cagr" in plan.ops and first == last:
                return [f"A CAGR needs a first and a last year; only {first} was given."]
            if "growth" in plan.ops:
                # "2019 to 2020" is one step; "each year from 2017 to 2020" also needs the step into 2017.
                steps = () if "cagr" in plan.ops else plan.years if len(plan.years) == 1 or ("each_year" in plan.ops and len(plan.ciks) == 1) else plan.years[1:]
                for cik in plan.ciks:
                    for year in steps:
                        filing, now = self.store.filing(cik, year), facts.get((cik, year, metric.key))
                        before = filing.fact(metric, f"{int(now.ddate[:4]) - 1}{now.ddate[4:]}", like=now.tag) if now and " + " not in now.tag else None
                        if before is None or before.value <= 0:
                            lines.append(f"{self._name(cik)} {metric.label} growth {year}: unavailable" + (", the prior-year figure is not positive." if before else ", a figure it needs is missing."))
                            continue
                        lines.append(f"{now.company} {metric.label} growth {year} = {money(now.value)} / {money(before.value)} - 1 = {(now.value / before.value - 1) * 100:+.2f}%")
                        rates.append(((now.value / before.value - 1) * 100, now.company)) if len(steps) == 1 else None
                if steps:
                    lines.append("Each growth rate uses the two yearly columns of the later year's own 10-K.")
            if overall:
                for cik in plan.ciks:
                    a, b = facts.get((cik, first, metric.key)), facts.get((cik, last, metric.key))
                    if not a or not b or a.value <= 0 or b.value <= 0:
                        lines.append(f"{self._name(cik)} {metric.label} CAGR {first}-{last}: unavailable, an endpoint is missing or not positive.")
                        continue
                    rate = ((b.value / a.value) ** (1 / (last - first)) - 1) * 100
                    rates.append((rate, b.company))
                    lines.append(f"{b.company} {metric.label} CAGR {first}-{last} = ({money(b.value)} / {money(a.value)})^(1/{last - first}) - 1 = {rate:.2f}%")
                    if (again := self.store.restated(a, metric)) is not None:
                        extra.append(again)
                        lines.append(f"  With the {first} figure as restated in the {again.fiscal_year} 10-K ({money(again.value)}, {again.adsh}): {((b.value / again.value) ** (1 / (last - first)) - 1) * 100:.2f}%")
                lines.append("Formula: CAGR = (last value / first value)^(1 / number of years) - 1.")
            if len(rates) > 1 and len(rates) == len(plan.ciks):
                rates.sort(reverse=True)
                lines.append(f"Faster growth in {metric.label}: {rates[0][1]} ({rates[0][0]:.2f}%), ahead of " + ", ".join(f"{n} ({r:.2f}%)" for r, n in rates[1:]) + ".")
        return lines

    def _notes(self, plan: Plan, facts, metrics) -> list[str]:
        notes, values = self._tag_notes(plan, list(facts.values())), list(facts.values())
        if plan.ratios and re.search(r"\b(?:chart|graph|plot)\b", plan.text):
            notes.append("No chart was drawn: charts show reported figures only, not calculated ratios.")
        if len(plan.ciks) > 1 and len(ends := {f.ddate[4:6] for f in values}) > 1:
            months = {f.company: f.ddate[4:6] for f in values}
            notes.append("Fiscal years end in different months (" + ", ".join(f"{name}: {month}" for name, month in months.items()) + "), so the same fiscal year covers different calendar periods.")
        for metric in metrics:
            for cik in plan.ciks:
                tags = {f.tag for (c, _, key), f in facts.items() if c == cik and key == metric.key}
                if len(tags) > 1:
                    notes.append(f"{self._name(cik)} changed the XBRL tag it uses for {metric.label} during these years; see the table.")
        if len(plan.years) > 1:
            for f in values:
                if (again := self.store.restated(f, METRIC[f.metric])) is not None:
                    notes.append(f"{f.company} {METRIC[f.metric].label} {f.fiscal_year} was later restated to {money(again.value)} ({again.adsh}); the table shows the original figure.")
        for f in values:
            if " + " in f.tag:
                notes.append(f"{f.company} {f.fiscal_year} does not report total liabilities as one figure; the value is the sum of its reported current and non-current liabilities.")
        return list(dict.fromkeys(notes))


__all__ = ["FigureAnalytics", "Plan", "RATIOS", "Result", "parse", "years_in"]
