"""Collect the names that filings use for the company that filed them.

    python scripts/build_filer_names.py     # needs the full filings; writes src/router/filer_names.tsv (about half a minute)

The XBRL data names only recent filers, which leaves about three in four companies with filing text without a name. A filing states
it in several places, each read by one function below. A name is kept when it is seen twice, in two places or two filings. A name
seen once is kept only from a place that proved reliable on companies whose name is known (see docs/filer_names.md).
Names the XBRL data already has are left out.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "src" / "router" / "filer_names.tsv"

_LEGAL = (r"(?:Incorporated|Inc|Corporation|Corp|Company|Co|Limited\s+Partnership|Limited|Ltd|L\.\s?P|LP|L\.L\.C|LLC|PLC|plc|N\.V|S\.A|Trust|"
          r"Partnership|Bancorporation|Bancorp|Bancshares|Associates|Partners|Holdings|Group|Fund)")
_LEGAL = rf"(?:{_LEGAL}|{_LEGAL.upper()})"
_WORD = r"(?:[A-Z0-9][\w&.'’*/-]*|&)"
_JOIN = r"(?:of|and|the|for|in|de)"
_NAME = (rf"(?:The\s+|THE\s+)?{_WORD}(?:,?\s+(?:{_WORD}|{_JOIN}|\([A-Z]\w+(?:\s+[A-Z]\w+)?\))){{0,9}}?,?\s+{_LEGAL}\b\.?"
         rf"(?:\s+(?:of|OF)\s+[A-Z]\w+)?(?:,?\s+(?:L\.\s?P|LP|Inc|INC|Ltd|LTD|L\.L\.C|LLC|[IVX]+|\d+)\b\.?|-(?:[IVX]+|\d+|[A-Z])\b)?")
# "GENERAL", "Item 1. Business", "(a) General development of business", in front of the first sentence
_HEADING = re.compile(r"^(?:(?:item\s*\d?|\d{1,2}(?=\.)|\(?[a-z1]\)|general(?=\s*[.:-])|in\s+general|overview|introduction|background|history|business|index|"
                      r"note\s+\d+|the\s+company|the\s+partnership|description\s+of(?:\s+the)?\s+business|(?:general\s+)?development\s+of(?:\s+the)?\s+business|"
                      r"company\s+overview|organization|nature\s+of(?:\s+the)?\s+(?:business|operations)|basis\s+of\s+presentation|"
                      r"financial\s+statements(?:\s+and\s+supplementary\s+data)?|the\s+registrant|our\s+company|summary|and|of|part\s+i|\W+)"
                      r"(?:[\s.:;,–—-]+|$|(?=\()))+", re.I)
_SELF = r"(?:Company|COMPANY|Registrant|Partnership|Corporation|Trust|Bank|Fund|Issuer|we|us|our)"
_ASIDE = r"(?:,?\s+(?:an?|and\s+its|together\s+with)\s[^()\n]{0,120}?)?"
_ITEM_1 = re.compile(rf"^({_NAME}){_ASIDE}\s*,?\s*\((?=[^)]{{0,160}}\b{_SELF}\b)[^)]{{0,30}}[\"“”'‘’`]")
_ABBREVIATED = re.compile(rf"^({_NAME}){_ASIDE}\s*,?\s*\(\s*(?:the\s+)?[\"“”'‘’`]{{1,2}}([A-Z][\w&. -]{{1,30}}?)[,.]?[\"“”'‘’`]{{1,2}}")
_SUBJECT = re.compile(rf"^({_NAME})(?:,?\s+(?:an?|and\s+its)\s[^()]{{0,100}}?,)?\s*(?:\([^)]{{0,80}}\))?,?\s+(?:is\s+(?:an?|the|one|engaged|primarily)|"
                      r"was\s+(?:incorporated|organized|formed|founded|established)|(?:incorporated|organized|formed)\s+(?:in|under)|provides|operates|"
                      r"designs|develops|manufactures|engages|commenced|conducts)\b")
_AUDITOR = re.compile(rf"(?:balance\s+sheets?|statements?\s+of\s+(?:financial\s+(?:condition|position)|net\s+assets|condition))\s+of\s+({_NAME})"
                      rf"(?=\s*(?:,|\(|and\s+(?:its\s+)?(?:consolidated\s+)?(?:subsidiar|affiliat)|as\s+(?:of|at)))")
_NOTES = re.compile(r"(?:^|\n)\s*(?i:note\s+)?(?i:1|a|one)?[\s.:-]*(?i:the\s+company|organization|nature\s+of|description\s+of|summary\s+of)[^\n]{0,80}\n+\s*"
                    rf"({_NAME}){_ASIDE}\s*,?\s*\((?=[^)]{{0,160}}\b{_SELF}\b)[^)]{{0,30}}[\"“”'‘’`]")
_STATEMENT = re.compile(rf"^[ \t]*({_NAME})(?:,?\s*(?:and|AND|&)\s+(?:(?:its|ITS)\s+)?(?:(?:consolidated|CONSOLIDATED|wholly.owned)\s+)?(?i:subsidiar\w+))?[ \t]*\n+"
                        r"(?:[ \t]*\([^\n]{0,40}\)[ \t]*\n+)?[ \t]*(?i:consolidated\s+)?(?i:balance\s+sheets?|statements?\s+of|notes\s+to|selected\s+financial)", re.M)
# The end of 'X, Inc., a Delaware corporation (together with its subsidiaries, the "Company")', wherever it stands.
_DEFINED = re.compile(r"\((?:[^()]{0,120}?[\s,])?(?:the\s+)?[\"“”'‘’`]{1,2}(?:Company|COMPANY|Registrant|REGISTRANT|Partnership|Corporation|Trust|Fund)[,.]?[\"“”'‘’`]{1,2}[^()]{0,60}\)")
_BEFORE = re.compile(rf"(?:^|[\s\"“])({_NAME}){_ASIDE}\s*,?\s*$")
# 'the terms "Company," "we" and "us" refer to X Corp.'
_REFERS = re.compile(rf"\b(?:Company|Registrant|Partnership|we|us|our)\b[^.()]{{0,120}}?\brefers?\s+to\s+({_NAME})")
_ADDRESSEE = re.compile(rf"\bTo\s+(?:the\s+)?(?:(?:Board\s+of\s+Directors|Directors|Partners|Unit\s*holders|Stockholders|Shareholders|Shareowners|Trustees|Owners)"
                        rf"[\w\s,'’&]{{0,60}}?\s+of\s+)?({_NAME})(?=\s*(?::|and\s+[Ss]ubsidiar|We\s+have|In\s+our))")
_ADDRESSEE_START = re.compile(r"\bTo\s+(?:the\s+)?(?=[A-Z])")
_HEADER = re.compile(rf"^[ \t]*({_NAME})(?:,?\s*(?:and|AND|&)\s+(?:(?:its|ITS)\s+)?(?:(?:consolidated|CONSOLIDATED)\s+)?(?i:subsidiar\w+))?[ \t]*$", re.M)
_RENAMED = re.compile(rf"\b(?:changed\s+(?:its|the\s+company's|the)\s+(?:corporate\s+)?name(?:\s+(?:of\s+the\s+(?:company|corporation|registrant)|from\s+[^.\n]{{3,80}}?))?\s+to|"
                      rf"name\s+of\s+the\s+(?:company|corporation|registrant)\s+was\s+changed\s+to)\s+[\"“]?({_NAME})")
_BRAND = re.compile(r"^((?:[A-Z][\w&'’-]+|[A-Z]{2,})(?:\s+(?:[A-Z][\w&'’-]+|&)){0,3})\s+(?:is\s+(?:an?|the|one)|was\s+(?:incorporated|founded|formed|organized)|provides|"
                    r"operates|designs|develops|manufactures)\b")
_NOT_A_BRAND = re.compile(r"^(?:the|we|our|it|this|these|each|all|registrant|company|partnership|corporation|trust|management|item|business|general|bank|fund|holdings|"
                          r"there|forward|certain|both|in|on|as|for|at|since|during|parent|group|issuer|annual|report)\b", re.I)
_NOT_A_NAME = re.compile(r"^(?:on|in|as|we|during|effective|since|until|prior|after|before|by|at|for|under|a\s+development|pursuant|each|all|both|this|these|our|its|from|with|formed|nature|basis|organization|company|registrant|"
                         r"incorporated|founded|management|see|(?:agreement|certificate|declaration|by-laws)\s+of|item|overview|description|december|june|march|september)\b|\bthe\s+company\b|\b(?:19|20)\d\d,", re.I)
_OTHER = re.compile(r"\b(?:predecessor|subsidiary|subsidiaries|parent)\b", re.I)
_ONLY_LEGAL = re.compile(rf"^(?:(?:the|a|and|of|&|{_LEGAL}|company|partnership|fund|trust|bank|corporation|general|limited|master|operating|managing|partners?|registrant|issuer|depositor|servicer|trustee)\W*)+$", re.I)
# "Board of Directors and Stockholders of X", "Index X": never part of a name
_LEAD = re.compile(
    r"^(?:.{0,40}?\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+(?:19|20)\d\d\s+)?(?:(?:(?i:"
    r"\d{1,4}\.|[ivx]+-\d+|part\s+[iv]+\b,?(?:\s+item\s+\d+[ab]?\.?)?|(?:exhibit|schedule)\s+(?:index|[ivx]+\b|\d+)\.?|(?:financial\s+statement\s+)?index|table\s+of\s+contents?"
    r"|(?:notes?\s+to\s+)?(?:the\s+)?(?:consolidated\s+|condensed\s+|combined\s+)*financial\s+statements?|(?:consolidated\s+)?balance\s+sheets?"
    r"|(?:consolidated\s+)?statements?\s+of(?:\s+(?:comprehensive|consolidated|income|operations|cash|flows|and))+|\(continued\)|continued|see(?=\s+(?:accompanying|notes))|accompanying"
    r"|(?:executive|managing)\s+committee|boards?\s+of\s+(?:directors?|trustees|representatives|managers|governors)|general\s+partners?(?=\s+(?:and|of|the)\b)|general\s+partners(?=\s)|limited\s+partners\s+of"
    r")|Directors|To\s+the(?=\s+Board)|&(?=\s+Shareholders)|General\s+and\s+Limited\s+Partners|Limited\s+Partners|Stockholders?|Shareholders?|Shareowners?|Unit\s?holders|Partners|Members|Trustees|Owners|Sponsor|Trustee|Accountants|ACCOUNTANTS)"
    r"(?:[\s,.-]*\b(?:and|of|the|The)\b)*[\s,.-]+)+(?=\S+\s)|"
    r"^.{0,40}?\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+(?:19|20)\d\d\s+(?=\S+\s)")
# Words that end up in front of a name when a heading runs into it. "General Motors" stays: "Motors" alone is not seen as this filer's name.
_RUN_IN = frozenset("general overview background business index organization introduction company description operations development summary of and the "
                    "history form 10 k annual report nature basis presentation consolidation condensed financial information registrant continued statements to".split())
# Reliable enough to be believed on one sighting, in order of preference.
SINGLE = ("item_1", "auditor", "header", "addressee", "referred", "subject", "statement", "abbreviated")


def clean(name: str) -> str | None:
    name = re.sub(r"^(?:[A-Z]{0,2}-?\d{1,3}\s+(?=[A-Z][A-Za-z]{2}))?(?:THE\s+|The\s+)?", "", " ".join(name.replace("’", "'").split())).strip(" ,;")
    name = _LEAD.sub("", name)
    return name if 3 <= len(name) <= 90 and not _NOT_A_NAME.search(name) and not _ONLY_LEGAL.match(name) and re.search(r"[A-Za-z]{2}", name) else None


def _first_line(pattern: re.Pattern, section: str, accept=lambda match: True) -> str | None:
    for line in section[:6000].split("\n")[:14]:
        match = pattern.match(_HEADING.sub("", " ".join(line.split())))
        if match and accept(match):
            return clean(match.group(1))
    return None


def item_1_name(section: str) -> str | None:
    return _first_line(_ITEM_1, section)


def abbreviated_name(section: str) -> str | None:
    """'Krupp Realty Limited Partnership-V ("KRLP-V") was formed ...', when the filing goes on using the abbreviation."""
    return _first_line(_ABBREVIATED, section, lambda m: section.count(m.group(2)) >= 4)


def subject_name(section: str) -> str | None:
    return _first_line(_SUBJECT, section)


def brand_name(section: str) -> str | None:
    """'Retek is a leading provider ...': a name without a legal ending, used again and again."""
    return _first_line(_BRAND, section, lambda m: not _NOT_A_BRAND.match(m.group(1)) and section.count(m.group(1)) >= 6)


def auditor_name(section: str) -> str | None:
    match = _AUDITOR.search(" ".join(section[max(0, section.find("audited") - 1500):][:60000].split()))
    return clean(match.group(1)) if match and not _OTHER.search(match.group(1)) else None


def statement_name(section: str) -> str | None:
    """The line above "CONSOLIDATED BALANCE SHEETS"."""
    names = Counter(clean(m.group(1)) for m in _STATEMENT.finditer(section[:80000]))
    names.pop(None, None)
    return names.most_common(1)[0][0] if names else None


def notes_name(section: str) -> str | None:
    match = _NOTES.search(section[:80000])
    return clean(match.group(1)) if match else None


def defined_name(section: str) -> str | None:
    for match in _DEFINED.finditer(section[:20000]):
        before = " ".join(section[max(0, match.start() - 260):match.start()].split())
        if found := _BEFORE.search(before):
            return clean(found.group(1)) if not _OTHER.search(match.group()) else None
    return None


def referred_name(section: str) -> str | None:
    match = _REFERS.search(" ".join(section[:8000].split()))
    return clean(match.group(1)) if match else None


def addressee_name(section: str) -> str | None:
    """'To the Shareholders of X, Inc.: We have audited ...'."""
    for start in _ADDRESSEE_START.finditer(section):
        if match := _ADDRESSEE.match(" ".join(section[start.start():start.start() + 300].split())):
            return clean(match.group(1))
    return None


def header_name(section: str) -> str | None:
    """The company name printed on top of page after page, unless another name is printed nearly as often."""
    names = Counter(name for m in _HEADER.finditer(section) if (name := clean(m.group(1))))
    counts: Counter = Counter()
    for name, count in names.items():
        counts[name.casefold()] += count
    top = counts.most_common(2)
    if not top or top[0][1] < 3 or len(top) > 1 and top[0][1] < 2 * top[1][1]:
        return None
    return next(name for name in names if name.casefold() == top[0][0])


def new_name(section: str) -> str | None:
    match = _RENAMED.search(" ".join(section[:15000].split()))
    return clean(match.group(1)) if match else None


SURE = ("item_1", "auditor", "header", "referred")  # right in at least 94 of 100 filings

PLACES = {"item_1": (item_1_name, "section_1"), "auditor": (auditor_name, "section_8"), "subject": (subject_name, "section_1"),
          "statement": (statement_name, "section_8"), "abbreviated": (abbreviated_name, "section_1"), "notes": (notes_name, "section_8"),
          "renamed": (new_name, "section_1"), "defined": (defined_name, "section_1"), "referred": (referred_name, "section_1"),
          "addressee": (addressee_name, "statements"), "header": (header_name, "statements"), "brand": (brand_name, "section_1")}


def names_in(rows: list[dict]) -> list[tuple[int, int, dict[str, str]]]:
    """(cik, year, {place: name}) of each filing."""
    return [(int(r["cik"]), int(r["year"]), {place: name for place, (find, section) in PLACES.items() if (name := find(r[section]))}) for r in rows]


def choose(seen: dict[str, Counter]) -> list[str]:
    """`seen`: place -> how often each normalized name was found there, for one company."""
    everywhere = set().union(*seen.values()) if seen else set()

    def without_heading(name: str) -> str:
        words = name.split()
        for start in range(1, len(words)):
            if words[start - 1] not in _RUN_IN:
                break
            if " ".join(words[start:]) in everywhere:
                return " ".join(words[start:])
        return name

    merged: dict[str, Counter] = {}
    for place, counts in seen.items():
        merged[place] = Counter()
        for name, count in counts.items():
            merged[place][without_heading(name)] += count
    seen = merged
    total = sum((counts for place, counts in seen.items() if place != "brand"), Counter())
    twice = sorted(name for name, count in total.items() if count >= 2)
    once = next((sorted(seen[place]) for place in SINGLE if seen.get(place)), [])
    if twice:  # a former or later name may stand in one filing only
        once = {name for place in SURE for name in seen.get(place, ())}
        twice = sorted({*twice, *(name for name in once if not any(other.startswith(name + " ") for other in twice))})
    # A product can open Item 1 as well as a company ("Niraparib is ..."), so a bare name is the last resort and must recur.
    return twice or once or sorted(name for name, count in seen.get("brand", {}).items() if count >= 2)


def read_filings():
    import pyarrow.parquet as pq
    limits = {"section_1": 40000, "section_8": 80000, "section_14": 60000, "section_15": 60000}
    for path in sorted((ROOT / "data" / "edgar_corpus").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=300, columns=["cik", "year", *limits]):
            rows = [{**r, **{k: (r[k] or "")[:n] for k, n in limits.items()}} for r in batch.to_pylist()]
            yield [{**r, "statements": "\n".join((r["section_8"], r.pop("section_14"), r.pop("section_15")))} for r in rows]


def extract(workers: int = 5):
    with ProcessPoolExecutor(workers) as pool:
        waiting = []
        for batch in read_filings():
            waiting.append(pool.submit(names_in, batch))
            if len(waiting) > 2 * workers:  # keeps only a few batches in memory
                yield from waiting.pop(0).result()
        for job in waiting:
            yield from job.result()


def main() -> int:
    import duckdb
    from src.router.company_resolver import normalize_name

    with duckdb.connect(str(ROOT / "data" / "xbrl.duckdb"), read_only=True) as xbrl:
        known = defaultdict(set)
        for cik, name in xbrl.execute("SELECT DISTINCT cik, name FROM submissions WHERE name IS NOT NULL").fetchall():
            known[cik].add(normalize_name(name))
    seen, shown = defaultdict(lambda: defaultdict(Counter)), {}
    for cik, _, names in extract():
        for place, name in names.items():
            if key := normalize_name(name):
                seen[cik][place][key] += 1
                shown.setdefault((cik, key), name)
    lines = [f"{cik}\t{shown[cik, key]}" for cik in sorted(seen) for key in choose(seen[cik]) if key not in known[cik]]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(lines)} names for {len({line.split(chr(9))[0] for line in lines})} companies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
