"""Task 4.B7g - coordination anywhere in the question, entity-like continuations, official-name controls.
Red-first against the B7f findings. REAL orchestration; backends are spies; expectations are fixture facts."""

from __future__ import annotations

import types

import pytest

from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.api.service import handle_query
from src.eval.tag_registry import get_registry
from src.router.concepts import ConceptResolver
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor
from tests.test_b7c_identity_boundaries import Gen, Xbrl

REG = get_registry()
PAIRS = [
    ("ACME CORP", 111), ("ZEBRA INC", 600), ("GLOBEX CORPORATION", 222), ("PREMIER CORP /DE/", 800), ("O'BRIEN & SONS INC", 500),
    ("INDEPENDENCE TAX CREDIT PLUS LP IV", 950), ("ALPHA AND OMEGA HOLDINGS CO", 960), ("BRAZIL FUND LTD", 900), ("NEW HORIZON INC", 902),
    ("AT&T INC", 970), ("TWO RIVERS / AB LTD", 980),
    ("MEDICINES CO /DE", 985), ("WELLS FARGO & COMPANY/MN", 986), ("GRAYSCALE BITCOIN TRUST (BTC)", 987),
]


def run(q, allow_unscoped=False, pairs=PAIRS):
    g = CompanyGazetteer.from_pairs(pairs)
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True, allow_unscoped=allow_unscoped)
    x, gen = Xbrl(), Gen()
    out = handle_query(q, max_length=2000, generator=gen, gazetteer=g, registry=REG, xbrl_index=x, scope_policy=pol, concept_resolver=ConceptResolver(REG))
    return out, x, gen


def untouched(q, **kw):
    out, x, gen = run(q, **kw)
    return out.status == "rejected" and not x.calls and not gen.calls


KNOWN = ["ZEBRA INC", "ACME CORP", "PREMIER CORP /DE/", "O'BRIEN & SONS INC", "INDEPENDENCE TAX CREDIT PLUS LP IV"]


# ------------------------------------------------------------------ coordinators NOT adjacent to the known name

@pytest.mark.parametrize("name", KNOWN)
@pytest.mark.parametrize("tail", [
    "and Zzyzx Industries", "or Zzyzx Industries", "& Zzyzx Industries", "; Zzyzx Industries", ", Zzyzx Industries", "/ Zzyzx Industries", "plus Zzyzx Industries",
    "along with Zzyzx Industries", "together with Zzyzx Industries", "as well as Zzyzx Industries", "alongside Zzyzx Industries", "versus Zzyzx Industries", "vs. Zzyzx Industries",
    "and also Zzyzx Industries", "and zzyzx industries", "; zzyzx industries", "and the Zzyzx Group", "and Qwerty Co. and Zzyzx Industries",
])
def test_unknown_second_entity_after_any_coordinator_is_never_narrowed_to_the_known_one(name, tail):
    assert untouched(f"{name} total assets FY2019 {tail}"), tail
    assert untouched(f"{name} total assets and net income for fiscal year 2019 {tail}"), tail
    assert untouched(f"What were {name} total assets? {tail}. FY2019"), tail


@pytest.mark.parametrize("name", KNOWN)
def test_unknown_entity_before_the_known_one_is_also_refused(name):
    for q in (f"Zzyzx Industries, {name} total assets FY2019", f"Zzyzx Industries; {name} total assets FY2019", f"Zzyzx Industries & {name} total assets FY2019",
              f"total assets FY2019 for Zzyzx Industries and {name}"):
        assert untouched(q), q


def test_known_plus_known_still_refused_and_opt_in_never_bypasses():
    assert untouched("ZEBRA INC total assets FY2019 and ACME CORP")
    assert untouched("ZEBRA INC; ACME CORP total assets FY2019", allow_unscoped=True)
    assert untouched("ZEBRA INC total assets FY2019 and Zzyzx Industries", allow_unscoped=True)


# ------------------------------------------------------------------ controls: coordinator-like words INSIDE official names / ordinary financial lists

@pytest.mark.parametrize("q,cik", [
    ("What were INDEPENDENCE TAX CREDIT PLUS LP IV total assets for fiscal year 2019?", 950),
    ("What were ALPHA AND OMEGA HOLDINGS CO total assets for fiscal year 2019?", 960),
    ("What were O'BRIEN & SONS INC total assets for fiscal year 2019?", 500),
    ("What were AT&T INC total assets for fiscal year 2019?", 970),
    ("What were PREMIER CORP /DE/ total assets for fiscal year 2019?", 800),
    ("What were TWO RIVERS / AB LTD total assets for fiscal year 2019?", 980),
    ("ZEBRA INC total assets and net income FY2019", 600),
    ("ZEBRA INC revenue, cost and total assets for fiscal year 2019", 600),
    ("ZEBRA INC cash and cash equivalents; total assets FY2019", 600),
    ("ZEBRA INC assets and liabilities FY2019", 600),
])
def test_coordinator_like_tokens_inside_names_and_ordinary_lists_do_not_cause_refusal(q, cik):
    out, x, gen = run(q)
    assert out.status == "answered", q
    assert [c[0] for c in x.calls] == [cik] or [(f or {}).get("cik") for f in gen.calls] == [cik], q


# ------------------------------------------------------------------ entity-like continuations: explicit supported contract

@pytest.mark.parametrize("name", ["ZEBRA INC", "ACME CORP", "PREMIER CORP /DE/"])
@pytest.mark.parametrize("cont", ["asset management", "capital management", "wealth management", "properties", "Properties", "PROPERTIES", "Asset Management"])
def test_entity_like_continuations_directly_after_the_name_are_refused(name, cont):
    assert untouched(f"What were {name} {cont} total assets for fiscal year 2019?"), cont


@pytest.mark.parametrize("q", [
    "What were ZEBRA INC capital expenditures for fiscal year 2019?",
    "ZEBRA INC risk management policies for fiscal year 2019",
    "Describe the properties of ZEBRA INC for fiscal year 2019",
    "ZEBRA INC description of properties, fiscal year 2019",
    "ZEBRA INC equity compensation for fiscal year 2019",
    "ZEBRA INC research and development expense for fiscal year 2019",
])
def test_ordinary_phrases_with_the_same_words_elsewhere_keep_working(q):
    out, x, gen = run(q)
    assert out.status == "answered", q


def test_documented_undecidable_cases_are_not_claimed_solved():
    # "N risk management", "N research", "N development", "N equity" and "The N" read as ordinary phrases and stay accepted;
    # whether they name another entity cannot be decided from text alone (B7f oracle over-reach, recorded in the B7g report).
    for q in ("ZEBRA INC risk management for fiscal year 2019", "ZEBRA INC research for fiscal year 2019", "The ZEBRA INC total assets for fiscal year 2019"):
        out, x, gen = run(q)
        assert out.status == "answered", q


def test_shared_names_and_nested_names_unchanged():
    out, x, gen = run("BRAZIL FUND LTD total assets FY2019")
    assert [c[0] for c in x.calls] == [900]
    pairs = PAIRS + [("DISNEYLAND CO", 301), ("DISNEYLAND CO", 302)]
    out, x, gen = run("DISNEYLAND CO total assets FY2019", pairs=pairs)
    assert out.reason_code == "scope_company_ambiguous" and not x.calls and not gen.calls


@pytest.mark.parametrize("name", ["MEDICINES CO /DE", "WELLS FARGO & COMPANY/MN"])
@pytest.mark.parametrize("sep", ["/", ";", "&", "and", ","])
def test_state_code_without_closing_slash_does_not_swallow_a_following_separator(name, sep):
    assert untouched(f"{name} {sep} Zzyzx Industries total assets FY2019")
    out, x, gen = run(f"What were {name} total assets for fiscal year 2019?")
    assert out.status == "answered"


@pytest.mark.parametrize("cont", ["asset management", "capital management", "properties", "wealth management"])
def test_name_ending_in_a_parenthesis_still_gets_the_entity_like_head_check(cont):
    assert untouched(f"GRAYSCALE BITCOIN TRUST (BTC) {cont} total assets FY2019")
    out, x, gen = run("What were GRAYSCALE BITCOIN TRUST (BTC) total assets for fiscal year 2019?")
    assert out.status == "answered"
