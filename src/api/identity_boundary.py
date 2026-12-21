"""Group 3 Task 4.B7e - default-deny identity boundary grammar (pure, deterministic, no I/O).

Why: a registrant name found inside free text is only evidence of *that* company when the text
around it is ordinary question syntax. Words that could extend a name ("Former X", "X Latam",
"X revenue partners") may denote a different entity that merely contains a registered name, and no
blacklist can enumerate them (B7d). So the rule is inverted - **a neighbour must be demonstrably safe**:

    SUPPORTED GRAMMAR  The (up to) two whitespace-adjacent words on each side of a recognised company name
    must all come from the closed vocabulary below (function words, question/verb frames, period and form
    words, numbers, financial / section vocabulary, plus the frozen tag-registry label words). Any other word
    - unknown, capitalised or not - refuses the request. Punctuation that is separated from the name by
    whitespace or a comma/colon/paren is a clean boundary (the window stops there). A continuation glued to
    the name across punctuation only ("X.Holdings", "X-owned") refuses. A possessive ('s) is skipped, and a
    trailing "." or "/" belongs to the registrant name ("QUUX CO.", "CORP /DE/").

Out-of-grammar neighbours are refused even when harmless. B7i includes ordinary SEC narrative
topics and distinguishes possessive topic heads ("X's properties") from bare name extensions
("X Properties"). Registered longer names are judged on their own neighbours. Ordinary-word
names are linguistically ambiguous; accepting their topic reading does not prove entity identity.
"""

from __future__ import annotations

import re

from src.router.understanding import normalize_query

# organisational / name-extension words are NEVER safe, even if a label also uses them
DENY = frozenset("""
holding holdings international intl group ltd limited llc lp llp plc gmbh sa ag nv inc incorporated corp corporation co company companies
enterprises partners partnership subsidiary subsidiaries affiliate affiliates division foundation trust fund funds former formerly successor
predecessor reorganized renamed new old
""".split())

# B7g supported contract: these words / pairs DIRECTLY after a company name usually continue the name ("X Properties", "X Asset
# Management") although each word is ordinary vocabulary. They are refused there; the same words elsewhere in the sentence
# ("properties of X", "X's risk management") are unaffected. Pairs such as ("risk", "management") are NOT listed: ordinary phrases.
HEAD_DENY = frozenset({"properties", "resources", "systems", "technologies", "industries", "logistics"})
DENY_PAIRS = frozenset({("asset", "management"), ("capital", "management"), ("wealth", "management"), ("investment", "management"), ("portfolio", "management"),
                        ("property", "management"), ("fund", "management"), ("asset", "managers"), ("investment", "advisors"), ("capital", "partners"), ("financial", "services")})

SAFE = frozenset("""
description descriptions
a an the and or of for in on at by from to with without about as per is are was were be been being am did does do doing done has have had having
its their his her our your my what whats which who whom whose how why when where whether that this these those it me us we you i please can could
would should will shall may might must than then also still just only both any each all some many much more most less least few other another such
same very approximately around over under between during after before since until through throughout within across into onto upon via if so not no
nor yet but because while whereas though although either neither own along together well plus alongside addition
tell show give list find get report reports reported say says said describe described explain summarize summarise provide provided state stated
disclose disclosed discuss discussed mention mentioned identify outline review analyze analyse check lookup look up out pull fetch retrieve extract
compute calculate know need want see read gives lists shows tells explains describes discloses mentions according
fy fiscal year years annual quarter quarterly calendar filed filing filings during ended ending end period date form k q 10k 10 report
item items risk risks factor factors business management discussion analysis results operations competition competitive cybersecurity liquidity
legal proceedings properties employees headcount strategy segment segments market customers customer revenue revenues sales income earnings eps per
share shares stock dividend dividends debt cash flow flows assets asset liabilities liability equity expenses expense cost costs profit loss margin
margins growth outlook plans plan policy policies governance compensation executive officers officer directors board audit auditor auditors controls
disclosure statement statements note notes exhibit summary overview highlights key main primary total net gross operating basic diluted common
preferred long short term current research development acquisitions acquisition goodwill tax taxes interest pension lease leases inventory
receivable receivables payable payables capital expenditures expenditure equivalents accounts deferred accrued comprehensive retained treasury paid
outstanding issued authorized weighted average dilution number amount value fair carrying book price range high low increase decrease change
changes percent percentage ratio rate rates million billion thousand usd dollars dollar repurchase repurchases buyback litigation lawsuits
regulation regulatory uncertainties climate supply chain suppliers competitors ownership shareholders stockholders holders headquarters
financial position performance condition guidance forecast total's balance sheet sheets income's operating's investing financing activities
cashflow filings 10-k reported's mda md&a ceo cfo cik
figure figures data information info details detail answer question amount amounts kt
regarding concerning via re discusses states reports provides lists mentions covers cover addresses address outlines highlights highlight details notes
hold holds held pay pays make makes made earn earned generate generated spend spent use used own owned record recorded recognize recognized
book booked sell sold buy bought raise raised borrow borrowed owe owed incur incurred carry carried expect expected plan planned grow grew
human workforce labor labour talent diversity inclusion hiring retention training collective bargaining union unions benefits culture safety health
environmental environment sustainability emissions pollution resilience patents intellectual property trademarks technology technologies innovation
product products production distribution manufacturing consumer consumers demand pricing brand brands marketing dependence concentration contracts
contractual credit obligations commitments contingencies control internal material significant impact exposed exposure insurance coverage resources
facility facilities geographic locations foreign domestic history lines profile background approach efforts priorities challenges opportunities
accounting estimates judgments judgements assumptions critical practices procedures effectiveness weaknesses remediation oversight compliance
disruptions shortages capacity utilization utilisation seasonality seasonal backlog customer supplier relationships equipment machinery licenses
licences licensing agreements transactions related parties restructuring impairment impairments valuation amortization
depreciation borrowings maturities maturity covenants collateral guarantees severance retirement
employee personnel wages salaries incentive incentives healthcare accidents incidents protections
operates operated markets sells selling purchases purchasing sourced sourcing raw materials energy water waste consumption
assessment assessments mitigation mitigate mitigating maintains maintained maintain monitors monitoring manages managing managed addresses
affect affected affecting affects faced faces facing depends dependent relies reliance associated involves involved described describing
present presents presented discusses discussing explains explaining explain reasons drivers trends developments performance details evidence
carefully briefly concise concisely plain language words quick question focus focused focusing specifically particular
sections page pages narrative disclosed disclosures context facts factual relevant major principal important significant substantial actual typical usual
including include includes included besides beyond additionally separately similarly likewise too respectively respective
capex r&d r d services solutions systems industries logistics general corporate publicly traded consolidated consolidation
""".split())

_NUMBERISH = re.compile(r"^(?:fy\d{2,4}|q[1-4]|10k|10q|8k|\d+(?:st|nd|rd|th)?)$")
_TOKEN = re.compile(r"[^\W_]+")
_WS = re.compile(r"\s")


def safe_vocabulary(extra: frozenset | set = frozenset()) -> frozenset:
    return (SAFE | frozenset(extra)) - DENY


def word_is_safe(word: str, safe: frozenset) -> bool:
    t = word.casefold()
    if t in DENY:
        return False
    return t in safe or bool(_NUMBERISH.match(t))


def boundary_violation(question: str, mention_names, safe: frozenset) -> tuple[bool, set]:
    """-> (violation, token indices covered by recognised company names).
    `mention_names` are the extractor's normalised (casefold, punctuation-squashed) names."""
    norm = normalize_query(question)
    toks = [(m.group(), m.start(), m.end()) for m in _TOKEN.finditer(norm)]
    low = [t[0].casefold() for t in toks]
    covered: set = set()
    violation = False
    for name in mention_names:
        nt = name.split()
        n = len(nt)
        for i in range(len(toks) - n + 1):
            if low[i:i + n] != nt:
                continue
            j = i + n
            covered.update(range(i, j))
            # ---- left window (2 words)
            k, checked, first = i, 0, True
            while checked < 2 and k > 0:
                gap = norm[toks[k - 1][2]:toks[k][1]]
                if gap.strip() == "":
                    if not word_is_safe(toks[k - 1][0], safe):
                        violation = True
                    k -= 1
                    checked += 1
                elif not _WS.search(gap):
                    if first:
                        violation = True                  # glued to the name across punctuation only ("X-ACME CORP")
                        break
                    if not word_is_safe(toks[k - 1][0], safe):   # hyphen / apostrophe INSIDE a neighbouring word ("10-K", "long-term")
                        violation = True
                    k -= 1
                elif gap.strip() == "." and len(toks[k - 1][0]) < 4:
                    if not word_is_safe(toks[k - 1][0], safe):   # abbreviation dot ("Mr. X", "Dr. X"): the abbreviation is a neighbour
                        violation = True
                    k -= 1
                    checked += 1
                else:
                    break                                 # clean punctuation boundary
                first = False
            # ---- right window (2 words; a possessive "'s" is skipped and does not use a slot)
            k = j - 1
            first, checked, rights = True, 0, []
            possessive = False
            while checked < 2 and k + 1 < len(toks):
                gap = norm[toks[k][2]:toks[k + 1][1]]
                if first and gap.endswith(("'", "’")) and low[k + 1] == "s":
                    k += 1
                    first = False
                    possessive = True
                    continue
                stripped = gap.lstrip("./)") if first else gap     # the name's own trailing "." / "/" / ")" (QUUX CO., CORP /DE/, TRUST (BTC))
                if stripped.strip() == "":
                    if not word_is_safe(toks[k + 1][0], safe):
                        violation = True
                    rights.append(low[k + 1])
                    k += 1
                    checked += 1
                elif not _WS.search(gap):
                    if first:
                        violation = True                   # glued continuation ("X.Holdings", "X-owned")
                        break
                    if not word_is_safe(toks[k + 1][0], safe):   # hyphen / apostrophe INSIDE a neighbouring word ("10-K", "long-term")
                        violation = True
                    k += 1
                else:
                    break
                first = False
            if not possessive and rights and (rights[0] in HEAD_DENY or tuple(rights[:2]) in DENY_PAIRS):
                violation = True                           # B7g supported contract: entity-like head directly after the name
    return violation, covered


__all__ = ["DENY", "SAFE", "HEAD_DENY", "DENY_PAIRS", "safe_vocabulary", "word_is_safe", "boundary_violation"]
