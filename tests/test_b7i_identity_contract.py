"""B7i implementer-authored identity regression; not independent release evidence."""

import pytest

from src.api.comparison_guard import comparison_reasons
from src.api.identity_boundary import boundary_violation, safe_vocabulary
from tests.test_b7g_coordination_identity import PAIRS, run


@pytest.mark.parametrize("separator", ["|", "—", "–", "•", "\n", "；", "，", "＋", "：", ".", "?", "!"])
@pytest.mark.parametrize("name", ["ZEBRA INC", "O'BRIEN & SONS INC", "PREMIER CORP /DE/", "INDEPENDENCE TAX CREDIT PLUS LP IV"])
def test_unknown_references_survive_punctuation_and_name_masking(separator, name):
    for unknown in ("Meridian Ventures", "meridian ventures"):
        for query in (f"{name} total assets FY2019 {separator} {unknown}",
                      f"{unknown} {separator} {name} total assets FY2019"):
            out, xbrl, generator = run(query, allow_unscoped=True)
            assert out.status == "rejected" and not xbrl.calls and not generator.calls, query


@pytest.mark.parametrize("tail", [
    "Please give the same facts for meridian ventures.",
    "What about meridian ventures?",
    "Also describe meridian ventures.",
    "Include Meridian Ventures in the answer.",
    "The total assets of meridian ventures too.",
    "What did meridian ventures report?",
    "Please provide a narrative on meridian ventures.",
    "Please describe financial details mentioning meridian ventures.",
    "Also report the total assets of capital services llc.",
    "Give the same figures for the company called meridian.",
    "Give the same figures for the company named capital.",
])
def test_unknown_reference_in_later_sentence_never_executes_one_company(tail):
    out, xbrl, generator = run(f"ZEBRA INC total assets FY2019. {tail}")
    assert out.status == "rejected" and not xbrl.calls and not generator.calls


@pytest.mark.parametrize("query", [
    "meridian ventures risk factors FY2019",
    "Describe the risk factors of meridian ventures in FY2019",
    "Meridian Ventures employees FY2019",
])
def test_unknown_identity_is_hard_even_without_known_company(query):
    out, xbrl, generator = run(query, allow_unscoped=True)
    assert out.status == "rejected" and not xbrl.calls and not generator.calls


@pytest.mark.parametrize("topic", [
    "employees and human capital", "workforce diversity and inclusion", "supply chain and supplier relationships",
    "products and services", "liquidity and capital resources", "business lines", "executive officers",
    "history", "internal controls and compliance", "research and development", "customer concentration",
    "manufacturing capacity", "environmental risks and emissions", "strategy and governance",
])
@pytest.mark.parametrize("template", [
    "Describe ZEBRA INC's {topic} for fiscal year 2019",
    "What does ZEBRA INC report about {topic} in FY2019?",
    "Tell me about the {topic} of ZEBRA INC",
])
def test_ordinary_supported_narrative_routes_with_exact_company(topic, template):
    query = template.format(topic=topic)
    out, xbrl, generator = run(query)
    assert out.status == "answered", (query, out.reason_code)
    assert not xbrl.calls and generator.calls == [{"cik": 600, **({"fiscal_year": 2019} if "2019" in query else {})}]


def test_possessive_separates_a_topic_from_a_bare_name_extension():
    for topic in ("properties", "resources", "financial services", "asset management"):
        bad, _, _ = run(f"ZEBRA INC {topic} total assets FY2019")
        good, _, gen = run(f"Describe ZEBRA INC's {topic} for fiscal year 2019")
        assert bad.status == "rejected"
        assert good.status == "answered" and gen.calls == [{"cik": 600, "fiscal_year": 2019}]


def test_punctuation_joined_unknown_word_is_not_masked_as_part_of_known_name():
    for query in ("ZEBRA INC|meridian total assets FY2019", "ZEBRA INC-meridian total assets FY2019",
                  "ZEBRA INC/meridian total assets FY2019", "ZEBRA INC.meridian total assets FY2019"):
        assert comparison_reasons(query, name_keys={"zebra inc"}, max_name_tokens=2)


def test_coordinator_cues_inside_official_name_are_masked():
    pairs = PAIRS + [("VERSUS SYSTEMS INC", 991)]
    out, xbrl, gen = run("VERSUS SYSTEMS INC total assets FY2019", pairs=pairs)
    assert out.status == "answered" and xbrl.calls == [(991, 2019, "Assets")] and not gen.calls


def test_name_free_unscoped_opt_in_is_still_available():
    out, _, gen = run("risk factors FY2019", allow_unscoped=True)
    assert out.status == "answered" and gen.calls == [{"fiscal_year": 2019}]


@pytest.mark.parametrize("referent", ["its subsidiaries", "its Subsidiaries", "its SUBSIDIARIES", "the Company"])
def test_generic_company_references_do_not_change_with_capitalization(referent):
    query = f"What does ZEBRA INC report about {referent} in FY2019?"
    out, _, gen = run(query)
    assert out.status == "answered" and gen.calls == [{"cik": 600, "fiscal_year": 2019}]


def test_closed_vocabulary_does_not_claim_to_disambiguate_ordinary_english():
    query = "ZEBRA INC risk management for fiscal year 2019"
    assert not comparison_reasons(query, name_keys={"zebra inc"}, max_name_tokens=2)
    assert not boundary_violation(query, ["zebra inc"], safe_vocabulary())[0]
    # The same bytes can describe a topic or an unregistered entity: no text-only oracle distinguishes them.
