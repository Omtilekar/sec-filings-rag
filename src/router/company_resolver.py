"""Opt-in company aliases and annual-period resolution from local XBRL metadata."""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
import re

from rapidfuzz import fuzz, process

from src.api.identity_boundary import DENY, SAFE

GENERIC = frozenset("first american national united states general international global bank capital the of and".split())
# Ordinary question words (the identity guard's closed vocabulary): never a company on their own.
_COMMON = GENERIC | SAFE | DENY | frozenset(
    "compare versus vs during year form part note q1 q2 q3 q4 office finance professional design".split())
# Everyday names that share no leading words with the registrant name: nickname -> normalized official name.
_NICKNAMES = {
    "ibm": "international business machines", "ups": "united parcel service", "jp morgan": "jpmorgan chase",
    "google": "alphabet", "gm": "general motors", "ge": "general electric", "jnj": "johnson and johnson",
    "amex": "american express", "bofa": "bank of america", "citi": "citigroup", "p and g": "procter and gamble",
}
# "filed in 2020" / "2020 filing" only: in "Apple's filing say about 2019 risks" the year is the topic, not the filing date.
_FILED_IN = re.compile(r"\b(?:filed|submitted)\s+(?:with\s+the\s+sec\s+)?(?:(?:in|during)\s+)?(?:(?:early|late|mid)[\s-]+)?((?:19|20)\d{2})\b")
_FILING_OF = re.compile(r"\b((?:19|20)\d{2})\s+filings?\b")
# The year a named report belongs to: "fiscal 2016 Form 10-K", "2020 MD&A", "10-K for fiscal year 2016".
_REPORT = r"(?:form\s+10-?k|10-?k|annual\s+report|md\s*&\s*a)"
_REPORT_YEAR = re.compile(rf"\b(?:fy\s*)?((?:19|20)\d{{2}})\s+{_REPORT}\b|\b{_REPORT}\s+for\s+(?:its\s+|the\s+)?(?:fiscal\s+(?:year\s+)?|fy\s*)((?:19|20)\d{{2}})\b")


def named_report_years(text: str) -> frozenset[int]:
    """Years of the reports a case-folded question names outright."""
    return frozenset(int(a or b) for a, b in _REPORT_YEAR.findall(text))


# "more than 2000 employees", "its 2010 stores": a count, not a year.
_COUNT_BEFORE = re.compile(r"\b(?:(?:more|fewer|less|greater)\s+than|approximately|nearly|almost|roughly|at\s+least|at\s+most|exceed(?:s|ed)?)\s+$")
_COUNT_AFTER = re.compile(r"\s+(?:full-time\s+|part-time\s+|new\s+|retail\s+)*(?:employees|people|persons|workers|stores|warehouses|locations|"
                          r"restaurants|branches|facilities|countries|customers|units|aircraft|vehicles|patents|hotels|properties)\b")
_MAX_NAME_TOKENS, _MAX_FUZZY_TOKENS = 12, 60
_PROMINENT = 1e9
_LEGAL = "inc|incorporated|corp|corporation|co|company|ltd|limited|plc|llc|lp|new|and"
_SUFFIX = re.compile(rf"\s+(?:{_LEGAL})$")
_TOKEN = re.compile(r"[^\W_]+(?:'[^\W_]+)*")


def normalize_name(name: str) -> str:
    name = re.sub(r"/\s*[a-z]+\s*(?:/|$)", " ", name.casefold()).replace("&", " and ").replace("'", "")
    name = " ".join(re.findall(r"[^\W_]+", name))
    name = re.sub(r"\b[a-z](?: [a-z]\b)+", lambda m: m.group().replace(" ", ""), name)  # "j p morgan" -> "jp morgan"
    name = re.sub(r"^the\s+", "", name)
    while (shorter := _SUFFIX.sub("", name)) != name:
        name = shorter
    return name


def _common(key: str) -> bool:
    return all(word in _COMMON or len(word) == 1 or word.isdigit() for word in key.split())


def _date(value: object) -> date | None:
    if value is None:
        return None
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%B %d %Y", "%b %d %Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(str(value), fmt).date()
        except ValueError:
            pass
    return None


class CompanyResolver:
    def __init__(self, con):
        self.names: dict[int, set[str]] = defaultdict(set)
        self.exact: dict[str, set[int]] = defaultdict(set)
        self.aliases: dict[str, set[int]] = defaultdict(set)
        self.filings: dict[int, list[tuple[int, date, date | None]]] = defaultdict(list)
        for cik, name in con.execute("SELECT DISTINCT cik, name FROM submissions WHERE name IS NOT NULL").fetchall():
            key = normalize_name(name)
            if not key:
                continue
            self.names[cik].add(name)
            self.exact[key].add(cik)
            self.aliases[key].add(cik)
            words = key.split()
            for size in range(1, len(words)):
                prefix = " ".join(words[:size])
                if not _common(prefix) and words[size - 1] != "and":
                    self.aliases[prefix].add(cik)
        for nickname, official in _NICKNAMES.items():
            if official in self.exact:
                self.exact[nickname] = self.aliases[nickname] = set(self.exact[official])
        sizes = con.execute("""
            SELECT cik, max(value) FILTER (WHERE tag = 'Revenues'), max(value) FILTER (WHERE tag = 'Assets')
            FROM facts WHERE tag IN ('Revenues', 'Assets') GROUP BY cik
        """).fetchall()
        self.revenues = {cik: revenue for cik, revenue, _ in sizes if revenue is not None}
        self.assets = {cik: assets for cik, _, assets in sizes if assets is not None}
        self.prominence = self.assets | self.revenues
        # The index labels a filing by the year its period ENDS (42/42 checked); XBRL's fiscal_year is one lower
        # for January-March year ends, so it must not be used to pick an indexed filing.
        self._xbrl_period_year: dict[tuple[int, int], int] = {}
        for cik, period, filed, fy in con.execute("""
            SELECT DISTINCT cik, period, filed, fiscal_year FROM submissions WHERE form = '10-K'
        """).fetchall():
            if (end := _date(period)) is not None:
                self.filings[cik].append((end.year, end, _date(filed)))
                self._xbrl_period_year[cik, fy] = end.year
        self._fuzzy = tuple(sorted(k for k in self.aliases if len(k) >= 5 and not _common(k)))
        # What the comparison guard may treat as a company name; everyday words stay ordinary words.
        self.name_index = {k: tuple(sorted(c)) for k, c in self.aliases.items() if not _common(k)}
        self._max_tokens = max((len(k.split()) for k in self.aliases), default=1)

    def xbrl_year_agrees(self, cik: int, year: int) -> bool:
        """False when XBRL's `year` facts for this filer belong to a period ending in another year (January-March year ends)."""
        return self._xbrl_period_year.get((cik, year), year) == year

    def _pick(self, key: str, aliases) -> tuple[int | None, list[int], str]:
        """-> (winner or None, ranked candidates, why)."""
        pool = set().union(*(self.aliases[k] for k in aliases))
        candidates = (self.exact.get(key, set()) & pool) or pool
        method = "exact normalized name" if candidates is not pool else "alias or typo match"
        # Compare like with like: one filer's revenues against another's assets is meaningless.
        size = next((d for d in (self.revenues, self.assets) if candidates <= d.keys()), self.prominence)
        ranked = sorted(candidates, key=lambda c: (-size.get(c, 0), c))
        if len(ranked) == 1:
            return ranked[0], ranked, method
        if candidates is not pool:
            return None, ranked, ""  # several registrants own this exact name: ask, never guess by size
        if size.get(ranked[0], 0) > 0 and size[ranked[0]] >= 5 * size.get(ranked[1], 0):
            return ranked[0], ranked, f"prominence over {len(ranked) - 1} other"
        # "Ford Motor" is the root of "Ford Motor Credit": the parent is what a bare "Ford" means.
        keys = {c: {normalize_name(n) for n in self.names[c]} for c in ranked}
        for cik in ranked:
            if any(all(any(o.startswith(root + " ") for o in keys[other]) for other in ranked if other != cik)
                   for root in keys[cik]):
                return cik, ranked, f"parent name over {len(ranked) - 1} other"
        return None, ranked, ""

    def companies(self, text: str, reasons: list, ambiguities: list, notes: list):
        """`text` must keep its original casing: in a cased question a lower-case word is not a name."""
        from src.router.understanding import Ambiguity, CompanyMention, _CIK_NUM_RE, _greedy_spans, _squash

        tokens = list(_TOKEN.finditer(text))
        cased = any(ch.isupper() for ch in text[1:])
        matches, occupied = [], set()
        # Typo matching scans every alias per span, so it is for question-sized text only.
        for fuzzy in (False, True) if len(tokens) <= _MAX_FUZZY_TOKENS else (False,):
            candidates = []
            for start in range(len(tokens)):
                if cased and not any(ch.isupper() or ch.isdigit() for ch in tokens[start].group()):
                    continue
                if tokens[start].group().casefold() == "the":
                    continue
                for end in range(start + 1, min(len(tokens), start + min(self._max_tokens + 3, _MAX_NAME_TOKENS)) + 1):
                    if occupied.intersection(range(start, end)):
                        break
                    raw = text[tokens[start].start():tokens[end - 1].end()]
                    if re.search(r"[,;:?!]\s", re.sub(r",\s+(?=(?:inc|l\.?l\.?c|l\.?p|ltd|co|corp)\b)", " ", raw.casefold())):
                        break  # a name never runs across clause punctuation
                    if raw.casefold().endswith(("and", " new")) and normalize_name(raw) in self.aliases:
                        continue  # "Merck and ..." / "Apple new ...": the shorter span already matches
                    for mention in dict.fromkeys((raw, re.sub(r"'s?$", "", raw, flags=re.I))):
                        key = normalize_name(mention)
                        # "Research Solutions Inc" is a name; "research solutions" is ordinary wording.
                        if not key or (_common(key) and key == " ".join(_TOKEN.findall(mention.casefold()))):
                            continue
                        hits = (key,) if key in self.aliases else ()
                        if fuzzy and not hits and len(key) >= 5 and not _common(key):
                            scored = process.extract(key, self._fuzzy, scorer=fuzz.ratio, score_cutoff=92, limit=None)
                            hits = tuple(k for k, score, _ in scored if score == scored[0][1])
                        if hits:
                            candidates.append((start, end, (_squash(mention.casefold()), key, hits)))
                            break
            chosen, _ = _greedy_spans(candidates)
            matches.extend(chosen)
            occupied.update(i for start, end, _ in chosen for i in range(start, end))
        if not cased:
            # No capitals to go by: one ordinary word may start some small registrant's name, so a one-word partial match must be a major filer.
            # A capitalized first word ("Ford risk factors") is still the writer's own signal.
            matches = [m for m in matches if (m[0] == 0 and text[:1].isupper()) or " " in m[2][1] or m[2][1] in self.exact
                       or max(self.prominence.get(c, 0) for h in m[2][2] for c in self.aliases[h]) >= _PROMINENT]
        picked = [(mention, key, *self._pick(key, hits)) for _, _, (mention, key, hits) in sorted(matches)]
        mentions, resolved = [], []
        for mention, key, top, ranked, method in picked:
            if top is not None:
                mentions.append(CompanyMention(mention, (top,)))
                resolved.append(top)
                notes.append(f'company: "{mention}" -> {sorted(self.names[top])[0]} (CIK {top}), by {method}')
                reasons.append("company_name_match")
            elif " " not in key and key not in self.exact and any(p[2] is not None for p in picked):
                notes.append(f'company: "{mention}" ignored, first word of {len(ranked)} unrelated names')
            else:
                mentions.append(CompanyMention(mention, tuple(ranked[:5])))
                ambiguities.append(Ambiguity("ambiguous_company_name", f"{mention!r} -> CIKs {ranked[:5]}"))
        text = text.casefold()
        for match in _CIK_NUM_RE.finditer(text):
            cik = int(match.group(1))
            if cik in self.names:
                resolved.append(cik)
                reasons.append("cik_number_match")
                notes.append(f"company: explicit CIK {cik}")
            else:
                ambiguities.append(Ambiguity("unknown_cik", f"CIK {cik} is not in the company registry"))
        return tuple(mentions), tuple(dict.fromkeys(resolved))

    def year_text(self, text: str, ciks: tuple[int, ...]) -> tuple[str, tuple[str, ...]]:
        from src.router.understanding import (
            _BARE_YEAR_RE, _CIK_NUM_RE, _DATE_RES, _FISCAL_RE, _FY2_RE, _FY4_RE, _RANGE_RE,
        )

        changes, occupied, notes = [], set(), []

        def reserve(match, replacement=None):
            occupied.update(range(match.start(), match.end()))
            if replacement is not None:
                changes.append((match.start(), match.end(), replacement))

        def available(match):
            return not occupied.intersection(range(match.start(), match.end()))

        for rx in (_CIK_NUM_RE, _RANGE_RE, _FISCAL_RE, _FY4_RE, _FY2_RE):
            for match in rx.finditer(text):
                if available(match):
                    reserve(match)
                    if rx is not _CIK_NUM_RE:
                        notes.append(f"year: {match.group()} read as explicit fiscal year")
        filings = self.filings.get(ciks[0], ()) if len(ciks) == 1 else ()
        report_years = named_report_years(text)
        for rx in _DATE_RES:
            for match in rx.finditer(text):
                if not available(match):
                    continue
                if len(report_years) == 1:
                    # The question already names the filing; a date in it is a detail to find there, not a second period.
                    reserve(match, " ")
                    notes.append(f"year: {match.group()} read as a detail inside the {min(report_years)} report")
                    continue
                clean = re.sub(r"(?<=\d)(st|nd|rd|th)\b", "", match.group()).replace(",", "").replace(".", "")
                clean = re.sub(r"\bsept\b", "sep", clean)
                day = _date(clean)
                years = {int(match.group(1))} if not ciks else set()
                if day and len(ciks) == 1:
                    ends = sorted({end for _, end, _ in filings})
                    for fy, end, _ in filings:
                        previous = max((p for p in ends if p < end), default=end - timedelta(days=366))
                        if max(previous, end - timedelta(days=366)) < day <= end:
                            years.add(fy)
                reserve(match, " ".join(f"fy{y}" for y in sorted(years)) if years else None)
                if years:
                    notes.append(f"year: {match.group()} mapped to fiscal year {sorted(years)}")
        for rx in (_FILED_IN, _FILING_OF):
            for match in rx.finditer(text):
                if not available(match):
                    continue
                year = int(match.group(1))
                years = {fy for fy, _, filed in filings if filed and filed.year == year}
                reserve(match, " ".join(f"fy{y}" for y in sorted(years)) if years else None)
                if years:
                    notes.append(f"year: filing year {year} mapped to fiscal year {sorted(years)}")
        for match in _BARE_YEAR_RE.finditer(text):
            if available(match):
                if _COUNT_BEFORE.search(text[:match.start()]) or _COUNT_AFTER.match(text, match.end()):
                    reserve(match, " ")
                    continue
                year = int(match.group(1))
                reserve(match, f"fy{year}")
                notes.append(f"year: {year} read as fiscal year {year}")
        for start, end, replacement in sorted(changes, reverse=True):
            text = text[:start] + replacement + text[end:]
        return text, tuple(notes)
