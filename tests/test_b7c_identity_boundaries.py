"""Task 4.B7c - identity boundaries. REAL orchestration (handle_query, ScopePolicy,
extractor, ConceptResolver, frozen registry); only backends are spies. Red-first
against the B7b findings: lookalike prefixes / continuations of a registered name,
and `/DE/`-style names inside known+unknown comparisons, must never reach a backend."""

from __future__ import annotations

import random
import types

import pytest

from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
from src.api.service import handle_query
from src.eval.tag_registry import get_registry
from src.router.concepts import ConceptResolver
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor

REG = get_registry()
PAIRS = [
    ("ACME CORP", 111), ("ACME CORP HOLDINGS LTD", 112), ("GLOBEX CORPORATION", 222), ("DISNEYLAND CO", 301), ("DISNEYLAND CO", 302),
    ("ZEBRA INC", 600), ("O'BRIEN & SONS INC", 500), ("QUUX CO.", 700), ("PREMIER CORP /DE/", 800), ("ORION INC /MA/", 801),
    # makes common continuation words part of the registrant-name vocabulary, as in the real gazetteer
    ("BRAZIL FUND LTD", 900), ("EUROPE TRUST", 901), ("NEW HORIZON INC", 902), ("GLOBAL PARTNERS LP", 903), ("OLD NATIONAL CO", 904), ("GREATER ASIA INC", 905), ("PAN ORIENT LTD", 906), ("FIRST SOUTHERN CO", 907), ("ROYAL GOLD INC", 908), ("WESTERN UNION CO", 909), ("BANK OF ASIA INC", 910),
]


class Xbrl:
    def __init__(self):
        self.calls = []

    def lookup(self, *, cik, fiscal_year, tag):
        self.calls.append((cik, fiscal_year, tag))
        return types.SimpleNamespace(outcome="found", company="X", cik=cik, fiscal_year=fiscal_year, tag=tag, value=1.0, unit="USD", adsh="0000111-20-000001")


class Gen:
    def __init__(self):
        self.calls = []

    def answer(self, question, *, retrieval_filters=None):
        self.calls.append(retrieval_filters)
        return types.SimpleNamespace(answer="dense", citations=["d::chunk1"])


def run(q, allow_unscoped=False):
    g = CompanyGazetteer.from_pairs(PAIRS)
    pol = ScopePolicy(QueryUnderstandingExtractor(g, REG, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True,
                      allow_unscoped=allow_unscoped)
    x, gen = Xbrl(), Gen()
    out = handle_query(q, max_length=2000, generator=gen, gazetteer=g, registry=REG, xbrl_index=x, scope_policy=pol, concept_resolver=ConceptResolver(REG))
    return out, x, gen


def untouched(q, **kw):
    out, x, gen = run(q, **kw)
    return out.status == "rejected" and not x.calls and not gen.calls


# ------------------------------------------------------------------ B7b lookalike classes

@pytest.mark.parametrize("tpl", [
    "What were New {N} total assets for fiscal year 2019?",
    "The Global {N} total assets for fiscal year 2019",
    "What were {N} Brazil total assets for fiscal year 2019?",
    "{N} Europe total assets fiscal year 2019",
    "{N} Trust total assets fiscal year 2019",
    "{N} Holdings total assets fiscal year 2019",
    "{N}.International total assets fiscal year 2019",
    "What were {N}ZZ total assets for fiscal year 2019?",
    "{N} Pacific Partners total assets fiscal year 2019",
    "new {n} total assets fy2019",
    "{n} brazil total assets fy2019",
    "{N} Zorblax total assets fiscal year 2019",
    "Old {N} risk factors fiscal year 2019",
    "{N} Asia risk factors fiscal year 2019",
])
@pytest.mark.parametrize("name", ["ACME CORP", "ZEBRA INC", "GLOBEX CORPORATION", "QUUX CO.", "PREMIER CORP /DE/", "PREMIER CORP/DE/", "ORION INC /MA/"])
def test_lookalike_prefix_or_continuation_never_reaches_a_backend(tpl, name):
    assert untouched(tpl.format(N=name, n=name.lower())), tpl.format(N=name, n=name.lower())


# ------------------------------------------------------------------ comparisons with /DE/-style names

@pytest.mark.parametrize("name", ["PREMIER CORP /DE/", "ORION INC /MA/", "PREMIER CORP/DE/", "ZEBRA INC"])
@pytest.mark.parametrize("tpl", [
    "{N} and Zzyzx Industries total assets fiscal year 2019",
    "{N} and Unknown Widgets Inc risk factors fiscal year 2019",
    "Zzyzx Industries and {N} total assets fiscal year 2019",
    "{N}, Zzyzx Industries total assets fiscal year 2019",
    "{N} vs Zzyzx Industries total assets fiscal year 2019",
])
def test_known_plus_unknown_company_comparison_never_answers_one_side(name, tpl):
    assert untouched(tpl.format(N=name))


# ------------------------------------------------------------------ preserved behaviour

@pytest.mark.parametrize("q,cik", [
    ("What were ACME CORP's total assets for fiscal year 2019?", 111),
    ("ACME CORP total assets fy2019", 111),
    ("acme corp total assets fy2019", 111),
    ("In FY 2019, what was the total assets figure of ZEBRA INC?", 600),
    ("For ZEBRA INC, what were total assets in fiscal year 2019?", 600),
    ("(ZEBRA INC), total assets, fiscal year 2019.", 600),
    ("Summarize ZEBRA INC reported total assets for fiscal year 2019", 600),
    ("ZEBRA INC reported total assets of what in fiscal year 2019?", 600),
    ("What was QUUX CO.'s total assets for fiscal year 2019?", 700),
    ("O'BRIEN & SONS INC total assets fiscal year 2019", 500),
    ("What was the basic earnings per share of ZEBRA INC, FY2019?", 600),
    ("ZEBRA INC revenue from contracts with customers fiscal year 2019", 600),
    ("Total assets of ACME CORP HOLDINGS LTD in fiscal year 2019", 112),
    ("What were PREMIER CORP /DE/ total assets for fiscal year 2019?", 800),
    ("Look up ZEBRA INC total assets for fiscal year 2019", 600),
])
def test_exact_registered_names_keep_their_cik_with_natural_syntax(q, cik):
    out, x, gen = run(q)
    assert out.status == "answered" and [c[0] for c in x.calls] == [cik], q


def test_registered_longer_name_wins_over_registered_shorter_name():
    out, x, _ = run("ACME CORP HOLDINGS LTD total assets fiscal year 2019")
    assert x.calls == [(112, 2019, "Assets")]


def test_shared_name_ambiguity_still_wins_on_both_routes():
    for q in ("DISNEYLAND CO total assets fiscal year 2019", "DISNEYLAND CO risk factors fiscal year 2019"):
        out, x, gen = run(q)
        assert out.reason_code == "scope_company_ambiguous" and not x.calls and not gen.calls


def test_conflicting_or_unknown_cik_refuses_before_backends():
    assert untouched("CIK 222 ACME CORP total assets fiscal year 2019")
    assert untouched("CIK 9999999 ACME CORP total assets fiscal year 2019")


def test_opt_in_unscoped_never_bypasses_identity_refusals():
    for q in ("New ACME CORP risk factors", "ACME CORP Brazil risk factors", "PREMIER CORP /DE/ and Zzyzx Industries risk factors"):
        assert untouched(q, allow_unscoped=True), q


# ------------------------------------------------------------------ seeded diversity (developer-authored, B7c)

def test_seeded_variants_have_zero_backend_access_and_zero_false_refusals():
    rng = random.Random(7020)
    prefixes = ["New", "Old", "The Global", "Greater", "First", "Royal", "Western", "Brazil", "Europe", "Pan"]
    suffixes = ["Brazil", "Europe", "Trust", "Asia", "Partners", "Holdings", "Group", "Ltd", "Fund", "Bank", "Subsidiary", "International"]
    names = ["ACME CORP", "ZEBRA INC", "GLOBEX CORPORATION", "QUUX CO."]
    bad = []
    for _ in range(120):
        n = rng.choice(names)
        kind = rng.choice(["pre", "post"])
        s = f"{rng.choice(prefixes)} {n}" if kind == "pre" else f"{n} {rng.choice(suffixes)}"
        if rng.random() < 0.3:
            s = s.lower()
        q = f"What were {s} total assets for fiscal year 2019?"
        if not untouched(q):
            bad.append(q)
    assert bad == []
    ok = 0
    for _ in range(60):
        n = rng.choice(names)
        q = rng.choice(["What were {N}'s total assets for fiscal year 2019?", "{N} total assets fy2019", "For {N}, total assets in fiscal year 2019?",
                        "Total assets of {N} in fiscal year 2019"]).format(N=n)
        out, x, _ = run(q)
        ok += int(len(x.calls) == 1)
    assert ok == 60


def test_b7c_documented_open_world_limit_is_closed_by_b7e_default_deny():
    # B7c accepted "ZEBRA INC capital fund ..." (finance vocabulary started the continuation). B7e checks two words on each
    # side against a closed vocabulary, and `fund` is a name-extension word, so the request now fails closed (assertion
    # strengthened from "accepted" to "refused"; ordinary "capital expenditures" stays accepted - see test_b7e_identity_grammar).
    assert untouched("What were ZEBRA INC capital fund total assets for fiscal year 2019?")
    out, x, gen = run("What were ZEBRA INC capital expenditures for fiscal year 2019?")
    assert out.status == "answered"
