"""Task 4.B7e - identity: default-deny neighbour grammar and robust coordination.
REAL orchestration (handle_query, ScopePolicy, extractor, ConceptResolver); backends are spies.
Red-first against the B7d findings (development-exposed shapes, plus new variants)."""

from __future__ import annotations

import random

import pytest

from tests.test_b7c_identity_boundaries import PAIRS, run, untouched

NAMES = ["ACME CORP", "ZEBRA INC", "GLOBEX CORPORATION", "QUUX CO.", "PREMIER CORP /DE/", "ORION INC /MA/"]


# ------------------------------------------------------------------ B7d lookalike shapes (all must touch no backend)

@pytest.mark.parametrize("tpl", [
    "Former {N} total assets for fiscal year 2019",
    "Reorganized {N} total assets for fiscal year 2019",
    "Successor to {N}: total assets, fiscal year 2019",
    "former {n} total assets fiscal year 2019",
    "{n} latam total assets fiscal year 2019",
    "{N} Latam total assets fiscal year 2019",
    "{n} zorblax total assets for fiscal year 2019",
    "what were {n} quantora total assets in fy2019",
    "{N} revenue partners total assets fiscal year 2019",
    "{n} income fund total assets fiscal year 2019",
    "{N} capital fund total assets fiscal year 2019",
    "Pre-merger {N} total assets fiscal year 2019",
    "{N} successor total assets fiscal year 2019",
    "What were the Brazilian {N} total assets in fiscal year 2019?",
    "{N} mondrel vexil total assets fiscal year 2019",
])
@pytest.mark.parametrize("name", NAMES)
def test_unknown_neighbours_fail_closed_on_both_routes(tpl, name):
    q = tpl.format(N=name, n=name.lower())
    assert untouched(q), q
    assert untouched(q.replace("total assets", "risk factors")), q


@pytest.mark.parametrize("tpl", ["Former {N} risk factors", "{N} latam risk factors", "{N} zorblax risk factors", "Successor to {N} risk factors"])
def test_unscoped_opt_in_never_bypasses_identity_grammar(tpl):
    assert untouched(tpl.format(N="ZEBRA INC"), allow_unscoped=True)


# ------------------------------------------------------------------ coordination (multi-entity)

@pytest.mark.parametrize("name", ["ZEBRA INC", "PREMIER CORP /DE/", "ORION INC /MA/", "ACME CORP"])
@pytest.mark.parametrize("tail", [
    "along with Zzyzx Industries", "together with Zzyzx Industries", "as well as Zzyzx Industries", "plus Zzyzx Industries", "and also Zzyzx Industries",
    "alongside Zzyzx Industries", "in addition to Zzyzx Industries", "along with zzyzx industries", "as well as qwerty holdings",
])
def test_coordinated_unknown_entity_is_never_hidden_by_the_known_one(name, tail):
    assert untouched(f"{name} total assets fiscal year 2019 {tail}")
    assert untouched(f"{tail.capitalize()}, {name} total assets fiscal year 2019")
    assert untouched(f"{name} {tail} total assets fiscal year 2019")


def test_state_suffix_tokens_are_not_coordinators_and_do_not_hide_second_entity():
    for q in ("PREMIER CORP /DE/ and Zzyzx Industries total assets fiscal year 2019", "Zzyzx Industries and PREMIER CORP/DE/ total assets fiscal year 2019",
              "ORION INC /MA/ along with Zzyzx Industries risk factors fiscal year 2019"):
        assert untouched(q)
    out, x, _ = run("What were PREMIER CORP /DE/ total assets for fiscal year 2019?")
    assert [c[0] for c in x.calls] == [800]


# ------------------------------------------------------------------ positive controls: ordinary SEC language is not over-refused

@pytest.mark.parametrize("tpl", [
    "What were {N}'s total assets for fiscal year 2019?",
    "Look up {N} total assets for fiscal year 2019",
    "What does {N} say about competition in fiscal year 2019?",
    "{N} capital expenditures for fiscal year 2019",
    "Summarize the risk factors disclosed by {N} for fiscal year 2019",
    "How much cash and cash equivalents did {N} hold in fiscal year 2019?",
    "Did {N} pay dividends in fiscal year 2019?",
    "Explain {N}'s revenue growth in fiscal year 2019",
    "What were {N} net income and total assets in FY2019?",
    "Please list the business segments of {N} for fiscal year 2019",
    "Tell me about {N}'s executive compensation in fiscal year 2019",
    "{N} total assets FY2019",
    "total assets of {N} in fiscal year 2019",
    "For {N}, what was the long-term debt in fiscal year 2019?",
    "How many employees did {N} report for fiscal year 2019?",
    "What legal proceedings does {N} describe for fiscal year 2019?",
    "{n} total assets fy2019",
    "WHAT WERE {N} TOTAL ASSETS FOR FISCAL YEAR 2019?",
])
@pytest.mark.parametrize("name", ["ZEBRA INC", "ACME CORP", "O'BRIEN & SONS INC", "PREMIER CORP /DE/"])
def test_ordinary_sec_questions_keep_their_company(tpl, name):
    out, x, gen = run(tpl.format(N=name, n=name.lower()))
    cik = dict((n, c) for n, c in PAIRS)[name]
    assert out.status == "answered", tpl
    assert [c[0] for c in x.calls] == [cik] or [(f or {}).get("cik") for f in gen.calls] == [cik], tpl


def test_registered_longer_name_and_shared_name_behaviour_unchanged():
    out, x, _ = run("ACME CORP HOLDINGS LTD total assets fiscal year 2019")
    assert x.calls == [(112, 2019, "Assets")]
    for q in ("DISNEYLAND CO total assets fiscal year 2019", "DISNEYLAND CO risk factors fiscal year 2019"):
        out, x, gen = run(q)
        assert out.reason_code == "scope_company_ambiguous" and not x.calls and not gen.calls


def test_seeded_open_world_variants_have_zero_backend_access():
    rng = random.Random(7050)
    words = ["zorblax", "quantora", "vexil", "mondrel", "kestrel", "lumen", "borealis", "tarn", "oxbow", "fenwick", "alder", "quill"]
    bad = []
    for _ in range(150):
        n = rng.choice(NAMES)
        w = rng.choice(words)
        side = rng.choice(["pre", "post"])
        s = f"{w} {n}" if side == "pre" else f"{n} {w}"
        s = s.lower() if rng.random() < 0.5 else s.title() if rng.random() < 0.5 else s
        q = f"What were {s} total assets for fiscal year 2019?"
        if not untouched(q):
            bad.append(q)
    assert bad == []


# ------------------------------------------------------------------ found by the B7e verifier on the frozen B7d challenge

def _run_with(extra, q):
    import types
    from src.api.scope import DENSE_CORPUS_FISCAL_YEAR_WINDOW, ScopePolicy
    from src.api.service import handle_query
    from src.eval.tag_registry import get_registry
    from src.router.concepts import ConceptResolver
    from src.router.rules import CompanyGazetteer
    from src.router.understanding import QueryUnderstandingExtractor
    from tests.test_b7c_identity_boundaries import Gen, Xbrl
    reg = get_registry()
    g = CompanyGazetteer.from_pairs(PAIRS + extra)
    pol = ScopePolicy(QueryUnderstandingExtractor(g, reg, fiscal_year_window=DENSE_CORPUS_FISCAL_YEAR_WINDOW), filtering_supported=True)
    x, gen = Xbrl(), Gen()
    out = handle_query(q, max_length=2000, generator=gen, gazetteer=g, registry=reg, xbrl_index=x, scope_policy=pol, concept_resolver=ConceptResolver(reg))
    return out, x, gen


def test_a_coordinator_word_inside_a_registered_name_does_not_break_comparison_detection():
    extra = [("INDEPENDENCE TAX CREDIT PLUS LP IV", 950)]
    for q in ("INDEPENDENCE TAX CREDIT PLUS LP IV and Zzyzx Industries total assets fiscal year 2019",
              "INDEPENDENCE TAX CREDIT PLUS LP IV total assets fiscal year 2019 along with Zzyzx Industries"):
        out, x, gen = _run_with(extra, q)
        assert out.status == "rejected" and not x.calls and not gen.calls, q
    out, x, gen = _run_with(extra, "What were INDEPENDENCE TAX CREDIT PLUS LP IV total assets for fiscal year 2019?")
    assert [c[0] for c in x.calls] == [950]


@pytest.mark.parametrize("prefix", ["Mr.", "Dr.", "Ms.", "St.", "Jr."])
def test_abbreviation_dot_before_a_name_is_not_a_clean_boundary(prefix):
    assert untouched(f"{prefix} ZEBRA INC total assets fiscal year 2019")


def test_sentence_boundary_period_is_still_a_clean_boundary():
    out, x, _ = run("Please answer carefully. ZEBRA INC total assets fiscal year 2019")
    assert [c[0] for c in x.calls] == [600]


@pytest.mark.parametrize("q", ["Regarding ZEBRA INC: what were total assets in fiscal year 2019?", "Describe how ZEBRA INC discusses competition in FY2019",
                               "What does ZEBRA INC state about its employees in fiscal year 2019?"])
def test_more_ordinary_frames_are_accepted(q):
    out, x, gen = run(q)
    assert out.status == "answered", q
