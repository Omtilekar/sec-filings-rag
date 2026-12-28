"""Opt-in company aliases and annual-period resolution from local XBRL metadata."""
from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
import re

from rapidfuzz import fuzz, process

from src.api.identity_boundary import DENY, SAFE

GENERIC = frozenset("first american national united states general international global bank capital the of and".split())
# Capitalised in any sentence, so a capital says nothing about them.
_CAPITALISED = frozenset("january february march april may june july august september october november december mr mrs ms dr act".split())
# Ordinary question words (the identity guard's closed vocabulary): never a company on their own.
_COMMON = GENERIC | SAFE | DENY | _CAPITALISED | frozenset(
    "compare versus vs during year form part note q1 q2 q3 q4 office finance professional design".split())
# Instructions that open a request are not a company on their own ("Prepare" is not Repare, "SELECT" is not Select Medical);
# "Select Energy Services" still is.
_INSTRUCTIONS = frozenset("prepare create draw generate retrieve extract cite rank summarize select calculate compute display".split())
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


# A figure for one month, or on a date inside the year, is not the figure for the year.
_FIGURE_WORDS = re.compile(r"\b(?:revenues?|sales|income|earnings|eps|ebitda|profits?|loss(?:es)?|margins?|assets?|liabilit\w+|equity|cash|debt|"
                           r"inventor\w+|expens\w+|costs?|spen[dt])\b")
_HOLDS = re.compile(r"\b(?:still|own|hold|have|employ|outstanding)\b")  # a state on a date, unlike "acquired in June"
_COORDINATED = r"(?:and|or|&|vs\.?|versus|than|with|,)"
_SUCCESSOR_WORDS = frozenset({"holding", "holdings", "group"})
_GENERIC_USES = 20  # a word in the names of this many filers ("bancorp", "international") says nothing about which one is meant
_EXCHANGES = frozenset({"nasdaq", "nyse", "new york stock exchange", "american stock exchange"})
_EXCHANGE_AFTER = re.compile(r"\s+(?:national|global|capital|stock|smallcap|over|otc|composite|listing|listed|market)", re.I)
_EXCHANGE_BEFORE = re.compile(r"\b(?:the|on|listed|traded|quoted)\s+(?:the\s+)?$", re.I)
# "according to its 2010 10-K" / "in Ford's annual report": whose report answers the question.
_REPORT_OWNER = re.compile(rf"\b(?:according\s+to|in|per|from|by)\s+(?:(its)|(.{{2,80}}?)(?:'s|'))\s+(?:(?:fiscal\s+(?:year\s+)?|fy\s*)?(?:19|20)\d{{2}}\s+)?{_REPORT}\b", re.I)
# "ASU 2018-15", "Issue No. 00-1": the number of a rule, not a year.
_RULE_NUMBER = re.compile(r"\b(?:asus?|asc|sfas|fas|fasb|eitf|fsp|sab|sop|fin|update|standard|statement|issue|topic|bulletin|interpretation)\s+(?:no\.?\s*)?(?:19|20)\d{2}-\d{1,2}\b")
_POINT_IN_TIME = re.compile(r"\b(?:before|after|until|prior\s+to)\s+$")
# "more than 2000 employees", "its 2010 stores": a count, not a year.
_COUNT_BEFORE = re.compile(r"\b(?:(?:more|fewer|less|greater)\s+than|approximately|nearly|almost|roughly|at\s+least|at\s+most|exceed(?:s|ed)?)\s+$")
_COUNT_AFTER = re.compile(r"\s+(?:full-time\s+|part-time\s+|new\s+|retail\s+)*(?:employees|people|persons|workers|stores|warehouses|locations|"
                          r"restaurants|branches|facilities|countries|customers|units|aircraft|vehicles|patents|hotels|properties)\b")
_FIRST_YEAR = 1993  # of the filings with text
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


def load_filer_names() -> tuple[tuple[int, str], ...]:
    """(cik, name) as the filings themselves give it, for filers and former names the XBRL data does not know (scripts/build_filer_names.py)."""
    lines = Path(__file__).with_name("filer_names.tsv").read_text(encoding="utf-8").splitlines()
    return tuple((int(cik), name) for cik, name in (line.split("\t") for line in lines))


def _common(key: str) -> bool:
    return key in _INSTRUCTIONS or all(word in _COMMON or len(word) == 1 or word.isdigit() for word in key.split())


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
    def __init__(self, con, filer_names=()):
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
            if key.startswith("united states ") and key.count(" ") > 1:  # "U.S. Steel"
                short = "us" + key.removeprefix("united states")
                self.exact[short].add(cik)
                self.aliases[short].add(cik)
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
        self._text: dict[str, set[int]] = defaultdict(set)  # name or shortened name -> filers, from filing text only
        self._text_exact: dict[str, set[int]] = defaultdict(set)
        self._add_filer_names(filer_names)
        self.coverage: frozenset[tuple[int, int]] | None = None  # (cik, year) pairs with filing text, when known
        # What the comparison guard may treat as a company name; everyday words stay ordinary words.
        self._keys = self.aliases.keys() | self._text.keys()
        self.name_index = {k: tuple(sorted(self.aliases.get(k, set()) | self._text.get(k, set()))) for k in self._keys if not _common(k)}
        self._max_tokens = max((len(k.split()) for k in self._keys), default=1)

    def _add_filer_names(self, filer_names) -> None:
        """Names found in the filings' own text, kept apart so they fill gaps and never take a name over (see `_pool`)."""
        filer_names = tuple(filer_names)
        owners: dict[str, set[int]] = defaultdict(set)  # word -> filers with it in their name
        for cik, name in (*filer_names, *((c, n) for c, names in self.names.items() for n in names)):
            for word in normalize_name(name).split():
                owners[word].add(cik)
        self._generic = frozenset(word for word, ciks in owners.items() if len(ciks) >= _GENERIC_USES)
        for cik, name in filer_names:
            key = normalize_name(name)
            words = key.split()
            if not key or _common(key) or (len(words) == 1 and (key in self.aliases and key not in self.exact or len(key) < 3)):
                continue  # "Delta" already means a known filer; "Fluor" may be the same name before a reorganisation
            self.names[cik].add(name)
            self._text_exact[key].add(cik)
            self._text[key].add(cik)
            for size in range(1, len(words)):
                prefix = " ".join(words[:size])
                # "Avatar" for Avatar Holdings; "SteriGenics" for SteriGenics International, when nobody else uses the word
                short = size > 1 or (len(prefix) > 3 and set(words[1:]) <= _SUCCESSOR_WORDS) or (
                    len(prefix) > 4 and len(owners[prefix]) == 1 and set(words[1:]) <= self._generic | _SUCCESSOR_WORDS)
                if short and prefix not in self.aliases and not _common(prefix) and words[size - 1] not in ("and", "of", "the", "for"):
                    self._text[prefix].add(cik)

    def _weak(self, key: str) -> bool:
        """Too little to stand beside a company named in full: one word that is not a known filer's whole name, or a shortened
        form of a name known only from filing text ("Real Estate")."""
        if " " not in key:
            return key not in self.exact
        return key in self._text and key not in self._text_exact and key not in self.aliases

    def _pool(self, key: str, aliases, year: int | None) -> tuple[set[int], set[int]]:
        """-> (every candidate, those owning this exact name). A filer in the XBRL data keeps its name, unless only a filer
        known from filing text has a filing for the year asked about."""
        def filed(ciks) -> set[int]:
            return {c for c in ciks if (c, year) in (self.coverage or ())}

        known = set().union(*(self.aliases.get(k, ()) for k in aliases))
        exact, text_exact = self.exact.get(key, set()) & known, self._text_exact.get(key, set())
        if known and (filed(known) or not filed(text_exact)):
            return known, exact
        text = text_exact or set().union(*(self._text.get(k, ()) for k in aliases))
        if text_exact and not filed(text_exact):  # "Modtech" in 1999 is Modtech Holdings, the successor of Modtech, Inc.
            text = text | {c for c in filed(self._text.get(key, ())) for name in self.names[c]
                           if normalize_name(name).startswith(key + " ") and set(normalize_name(name)[len(key):].split()) <= _SUCCESSOR_WORDS}
        text = filed(text) or text
        return text, text & text_exact

    def shares_name(self, cik: int, other: int) -> bool:
        """Two registrants of one name, such as a company before and after it went private."""
        return not {normalize_name(n) for n in self.names.get(cik, ())}.isdisjoint(normalize_name(n) for n in self.names.get(other, ()))

    def xbrl_year_agrees(self, cik: int, year: int) -> bool:
        """False when XBRL's `year` facts for this filer belong to a period ending in another year (January-March year ends)."""
        return self._xbrl_period_year.get((cik, year), year) == year

    def _asked_year(self, text: str) -> int | None:
        from src.router.understanding import _BARE_YEAR_RE
        text = text.casefold()
        years = named_report_years(text) or {int(y) for y in _BARE_YEAR_RE.findall(text)}
        return next(iter(years)) if len(years) == 1 else None

    def _with_filing(self, key: str, exact: set[int], pool: set[int], year: int | None) -> set[int]:
        """Of the owners of one exact name, those with a filing for the year asked about. When none has one, a renamed
        holding company ("AMC Entertainment" -> "AMC Entertainment Holdings"); never merely a similar name."""
        covered = {c for c in pool if (c, year) in (self.coverage or ())}
        return (exact & covered) or {
            c for c in covered for name in self.names[c]
            if normalize_name(name).startswith(key + " ") and set(normalize_name(name)[len(key):].split()) <= _SUCCESSOR_WORDS
        } or exact

    def _pick(self, key: str, aliases, *, year: int | None = None, following: str = "") -> tuple[int | None, list[int], str]:
        """-> (winner or None, ranked candidates, why)."""
        pool, exact = self._pool(key, aliases, year)
        if exact:
            exact = self._with_filing(key, exact, pool, year)
        elif len(pool) > 1 and following:  # "Realmark Property Investors V": the next word tells the series apart
            pool = {c for c in pool if any(following in normalize_name(n).split() for n in self.names[c])} or pool
        candidates = exact or pool
        method = "exact normalized name" if candidates is not pool else "alias or typo match"
        # Compare like with like: one filer's revenues against another's assets is meaningless.
        size = next((d for d in (self.revenues, self.assets) if candidates <= d.keys()), self.prominence)
        ranked = sorted(candidates, key=lambda c: (-size.get(c, 0), c))
        if len(ranked) == 1:
            return ranked[0], ranked, method
        if candidates is not pool:
            # Parent and subsidiaries file one joint report, stored once for each of them: any copy will do.
            passages = getattr(self.coverage, "passages", {})
            copies = {passages.get((c, year)) for c in ranked}
            if len(copies) == 1 and None not in copies:
                filed = [sum(1 for c, _ in passages if c == cik) for cik in ranked]
                return ranked[filed.index(max(filed))], ranked, f"exact normalized name, joint report of {len(ranked)} filers"
            return None, ranked, ""  # several registrants own this exact name: ask, never guess by size
        # Size says who is meant by "Ford", not by a shortened name read in filing text: "San Diego" is a city.
        if any(k in self.aliases for k in aliases) and size.get(ranked[0], 0) > 0 and size[ranked[0]] >= 5 * size.get(ranked[1], 0):
            return ranked[0], ranked, f"prominence over {len(ranked) - 1} other"
        # "Ford Motor" is the root of "Ford Motor Credit": the parent is what a bare "Ford" means.
        keys = {c: {normalize_name(n) for n in self.names[c]} for c in ranked}
        for cik in ranked:
            if any(all(any(o.startswith(root + " ") for o in keys[other]) for other in ranked if other != cik)
                   for root in keys[cik]):
                return cik, ranked, f"parent name over {len(ranked) - 1} other"
        return None, ranked, ""

    def _drop_name_fragments(self, text: str, tokens, matches):
        """Leave out one-word matches that are part of a longer name this registry does not know."""
        def between(a: int, b: int) -> str:
            return text[tokens[a].end():tokens[b].start()] if 0 <= a and b < len(tokens) else ","

        def joined(a: int, b: int) -> bool:  # neighbouring tokens with only a space between them
            return between(a, b).isspace()

        def shortened(key: str) -> bool:  # not some filer's whole name, or one that is a word like "Bancorp"
            return key not in self.exact and key not in self._text_exact or key in self._generic

        def one_word(m) -> bool:
            return " " not in m[2][1]

        dropped = set()
        for i, (left, right) in enumerate(zip(matches, matches[1:])):
            if joined(left[1] - 1, right[0]) and not tokens[left[1] - 1].group().casefold().endswith("'s"):  # "View Tech", "Freeport-McMoRan Copper"
                dropped |= {j for j, m, other in ((i, left, right), (i + 1, right, left))
                            if one_word(m) and (one_word(other) or m[2][1] not in self.exact)}
        for i, (start, _, (_, key, _)) in enumerate(matches):
            if start > 1 and shortened(key) and re.fullmatch(r"\s*[&*]\s*", between(start - 1, start)) and tokens[start - 1].group()[0].isupper():
                dropped.add(i)  # "Data Systems & Software"
            elif start > 1 and " " in key and shortened(key) and joined(start - 1, start):
                before = tokens[start - 1].group()  # "Cardio Vascular Medical Device Corp" is not Medical Device Technologies
                if before[0].isupper() and not before.casefold().endswith("'s") and not _common(before.casefold()):
                    dropped.add(i)
            elif one_word(matches[i]) and shortened(key) and start > 1 and joined(start - 1, start):
                before = tokens[start - 1].group()  # "Sylvan Learning Systems" is not Learning Tree; "Unknown Group's Senior Notes"
                owner = before.casefold().endswith("'s") and not any(m[1] == start for m in matches)
                if before[0].isupper() and (owner or not before.casefold().endswith("'s") and not _common(before.casefold())):
                    dropped.add(i)
        for i, (start, end, (_, key, _)) in enumerate(matches):
            if one_word(matches[i]) and shortened(key) and tokens[start].group()[0].isupper() and re.fullmatch(r"\*", between(end - 1, end)):
                dropped.add(i)  # "Inter*Act" is not Inter Parfums
        return [m for i, m in enumerate(matches) if i not in dropped]

    def _report_owner(self, text: str, tokens, matches, picked, notes: list):
        """With several companies in a question that names one report, the company whose report it is. "How much did A pay for B, according
        to its 2010 10-K?" is answered by A's report; a comparison keeps both."""
        from src.api.comparison_guard import has_comparison_cue
        from src.router.understanding import mask_company_names

        if len({p[2] for p in picked if p[2] is not None}) < 2 or has_comparison_cue(mask_company_names(text.casefold(), [p[0] for p in picked])):
            return picked
        reports = list(_REPORT_OWNER.finditer(text))
        if len(reports) != 1:
            return picked
        report = reports[0]
        if report.group(1):
            if re.search(r"^\W*(?:which|what|who)\s+(?:company|companies|competitors?)\b", text, re.I):
                return picked
            named = [m for m, p in zip(matches, picked) if p[2] is not None]
            if any(re.fullmatch(rf"\s*{_COORDINATED}(?:\s+(?:and|or))?\s*", text[tokens[a[1] - 1].end():tokens[b[0]].start()], re.I) for a, b in zip(named, named[1:])):
                return picked  # "Did A or B sell more ...": about both
            owner = next(p for p in picked if p[2] is not None)
        else:
            inside = [p for m, p in zip(matches, picked) if p[2] is not None and report.start(2) <= tokens[m[0]].start() < report.end(2)]
            if len(inside) != 1:
                return picked
            owner = inside[0]
        notes.append(f'company: the report named is that of "{owner[0]}"; other companies are topics inside it')
        return [owner]

    def _drop_incidental(self, text: str, tokens, matches, picked, notes: list):
        """Next to a company named in full or used as one ("X's", "did X"), a capitalised word that merely starts some other filer's name ("European Union",
        "Senior Notes") is not a second company. Kept when the wording treats it as one."""
        from src.api.comparison_guard import has_comparison_cue
        from src.router.understanding import mask_company_names

        def weak(p) -> bool:
            return self._weak(p[1])

        def used_as_name(match) -> bool:
            start, end, _ = match
            before, after = text[:tokens[start].start()], text[tokens[end - 1].end():]
            return bool(re.search(rf"(?:\b(?:did|does|do)|(?:^|\s){_COORDINATED})\s+$", before, re.I) or re.match(rf"\s*{_COORDINATED}\s", after, re.I)
                        or tokens[end - 1].group().casefold().endswith(("'s", "s'")) or after.startswith("' "))

        if not any(p[2] is not None and (not weak(p) or used_as_name(m)) for m, p in zip(matches, picked)) or \
                has_comparison_cue(mask_company_names(text.casefold(), [p[0] for p in picked])):
            return picked
        kept = []
        for match, p in zip(matches, picked):
            if not weak(p) or used_as_name(match):
                kept.append(p)
            else:
                notes.append(f'company: "{p[0]}" ignored, not used as a company name here')
        return kept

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
                    if raw.casefold().endswith(("and", " new")) and normalize_name(raw) in self._keys:
                        continue  # "Merck and ..." / "Apple new ...": the shorter span already matches
                    bare = re.sub(r"'s?$", "", raw, flags=re.I)
                    for mention in dict.fromkeys((bare,) if fuzzy else (raw, bare)):  # "Asarco's" is no misspelt "Sarcos"
                        key = normalize_name(mention)
                        # "Research Solutions Inc" is a name; "research solutions" is ordinary wording.
                        if not key or (_common(key) and key == " ".join(_TOKEN.findall(mention.casefold()))):
                            continue
                        hits = (key,) if key in self._keys else ()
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
            matches = [m for m in matches if (m[0] == 0 and text[:1].isupper()) or (" " in m[2][1] and not self._weak(m[2][1])) or m[2][1] in self.exact
                       or max((self.prominence.get(c, 0) for h in m[2][2] for c in self.aliases.get(h, ())), default=0) >= _PROMINENT]
        matches.sort()
        if cased:
            matches = self._drop_name_fragments(text, tokens, matches)
        year = self._asked_year(text)
        following = {end: normalize_name(tokens[end].group()) if end < len(tokens) and tokens[end].group()[0].isupper() else "" for _, end, _ in matches}
        picked = [(mention, key, *self._pick(key, hits, year=year, following=following[end])) for _, end, (mention, key, hits) in matches]
        exchange = [p for (start, end, _), p in zip(matches, picked) if p[1] in _EXCHANGES and (
            _EXCHANGE_AFTER.match(text, tokens[end - 1].end()) or _EXCHANGE_BEFORE.search(text[:tokens[start].start()]))]
        if exchange and len(exchange) < len(picked):  # "the Nasdaq National Market" is where the stock trades
            matches, picked = zip(*((m, p) for m, p in zip(matches, picked) if p not in exchange))
            matches, picked = list(matches), list(picked)
        if cased:
            kept = self._drop_incidental(text, tokens, matches, picked, notes)
            matches = [m for m, p in zip(matches, picked) if any(p is k for k in kept)]
            picked = kept
        picked = self._report_owner(text, tokens, matches, picked, notes)
        mentions, resolved = [], []
        for mention, key, top, ranked, method in picked:
            if top is not None:
                mentions.append(CompanyMention(mention, (top,)))
                resolved.append(top)
                shown = min(self.names[top], key=lambda name: (normalize_name(name) != key, name))
                notes.append(f'company: "{mention}" -> {shown} (CIK {top}), by {method}')
                reasons.append("company_name_match")
            elif self._weak(key) and any(p[2] is not None for p in picked):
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

        for match in _RULE_NUMBER.finditer(text):
            reserve(match, " ")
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
                month_only = False
                for fmt in ("%B %Y", "%b %Y"):
                    try:
                        day, month_only = datetime.strptime(clean, fmt).date().replace(day=15), True
                    except ValueError:
                        pass
                if month_only and ciks and _FIGURE_WORDS.search(text):
                    continue  # "revenue in March 2018" asks for a month
                years = {int(match.group(1))} if not ciks else set()
                if day and len(ciks) == 1 and _HOLDS.search(text):
                    # "still own in June 2018" from a filer whose March year was filed that June: the report itself states it.
                    years = {fy for fy, end, filed in filings if filed and end < day and
                             ((filed.year, filed.month) == (day.year, day.month) if month_only else day <= filed)}
                if not years and day and len(ciks) == 1:
                    ends = sorted({end for _, end, _ in filings})
                    for fy, end, _ in filings:
                        previous = max((p for p in ends if p < end), default=end - timedelta(days=366))
                        if max(previous, end - timedelta(days=366)) < day <= end:
                            years.add(fy)
                known = min((end for _, end, _ in filings), default=None)
                if not years and day and len(ciks) == 1 and (known is None or day < known) and ((day.month, day.day) == (12, 31) or not _FIGURE_WORDS.search(text)):
                    years.add(day.year)  # no filing dates known (before XBRL): the year it falls in, as for a bare year
                if ciks and years and max(years) < _FIRST_YEAR and not _FIGURE_WORDS.search(text):
                    reserve(match, " ")  # "a contract dated January 8, 1988": older than every filing, so a detail inside a later one
                    notes.append(f"year: {match.group()} is older than the filings; read as a detail")
                    continue
                reserve(match, " ".join(f"fy{y}" for y in sorted(years)) if years else None)
                if years and (lead := _POINT_IN_TIME.search(text[:match.start()])) and re.search(r"\d,?\s+(?:19|20)\d{2}$", match.group()) and not _FIGURE_WORDS.search(text):
                    changes.append((lead.start(), lead.end(), " "))  # "called before March 18, 1997": the report of that year says so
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
                if len(report_years) == 1 and year not in report_years:
                    reserve(match)  # stays a plain year: "the 2015 Notes ... in its 2011 10-K" is about the 2011 report
                    notes.append(f"year: {year} read as a detail inside the {min(report_years)} report")
                    continue
                reserve(match, f"fy{year}")
                notes.append(f"year: {year} read as fiscal year {year}")
        for start, end, replacement in sorted(changes, reverse=True):
            text = text[:start] + replacement + text[end:]
        return text, tuple(notes)
