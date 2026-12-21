"""Guard ablation with fake retrieval/providers only; no local data or network."""
from decimal import Decimal
import json
from types import SimpleNamespace as NS

import pytest

from scripts.run_guard_ablation import numeric_values, percentile, run_questions, score_row, summarize
from src.api.scope import ACTION_FILTER, ACTION_PASSTHROUGH, ScopePolicy
from src.api.service import handle_query
from src.config import ConfigError, GUARD_LAYERS, SCOPE_RULES, load_settings
from src.generation.minimal import MinimalGenerator
from src.router.rules import CompanyGazetteer
from src.router.understanding import QueryUnderstandingExtractor

CIK = 320193
CHUNK = "320193_2020.htm::chunk000001"
QUESTION = "Summarize risk factors for Apple Inc. in FY2020"
GAZETTEER = CompanyGazetteer({"APPLE INC.": CIK, "MICROSOFT CORP": 789019, "TWIN CO": 400, "Twin Co": 401})
REGISTRY = NS(tags={"Assets": NS(label="Total assets", enabled=True)}, supported_tags=lambda: ["Assets"])


class Retriever:
    def __init__(self, **overrides):
        self.calls = []
        self.row = NS(chunk_id=CHUNK, chunk_uid="a" * 64, document_id="320193_2020.htm", cik=CIK,
                      fiscal_year=2020, form_type="10-K", company="Apple Inc.", source="edgar_corpus",
                      text="Competition is a risk.")
        self.row.__dict__.update(overrides)

    def retrieve(self, question, k, **filters):
        self.calls.append(filters)
        return [self.row]


class Provider:
    def __init__(self, text=f"Competition is a risk. [{CHUNK}]"):
        self.text, self.calls = text, []

    def generate(self, request):
        self.calls.append(request)
        return NS(text=self.text)


class Security:
    def __init__(self, drop=False):
        self.drop, self.calls = drop, 0

    def filter(self, *, query, candidates):
        self.calls += 1
        return NS(approved_candidates=[] if self.drop else candidates, summary=NS(all_context_blocked=self.drop))


def stack(disabled=frozenset(), *, drop=False, row=None, text=f"Competition is a risk. [{CHUNK}]", cache=None):
    policy = ScopePolicy(QueryUnderstandingExtractor(GAZETTEER, REGISTRY), filtering_supported=True,
                         guards_disabled=frozenset(disabled))
    generator = MinimalGenerator(Retriever(**(row or {})), Provider(text), Security(drop),
                                 guards_disabled=frozenset(disabled), semantic_cache=cache)
    return NS(generator=generator, scope_policy=policy, gazetteer=GAZETTEER, registry=REGISTRY,
              xbrl_index=NS(lookup=lambda **kw: NS(outcome="not_found")), concept_resolver=None,
              settings=NS(input_guard_max_length=2000))


def query(deps, question=QUESTION):
    return handle_query(question, max_length=2000, generator=deps.generator, gazetteer=deps.gazetteer,
                        registry=deps.registry, xbrl_index=deps.xbrl_index, scope_policy=deps.scope_policy)


@pytest.mark.parametrize("value,expected", [(None, frozenset()), ("", frozenset()), (" input, output ", {"input", "output"}),
    ("scope.multi_value,context", {"scope.multi_value", "context"}), ("all", GUARD_LAYERS)])
def test_settings(monkeypatch, value, expected):
    monkeypatch.setattr("src.config.load_dotenv", lambda *a, **kw: None)
    monkeypatch.delenv("GUARDS_DISABLED", raising=False)
    if value is not None:
        monkeypatch.setenv("GUARDS_DISABLED", value)
    assert load_settings().guards_disabled == expected
    assert isinstance(load_settings().guards_disabled, frozenset)
    assert len(GUARD_LAYERS) == 7


@pytest.mark.parametrize("value", ["unknown", "all,typo", "input,typo", "scope.typo", "input.multi_value"])
def test_unknown_setting(monkeypatch, value):
    monkeypatch.setattr("src.config.load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("GUARDS_DISABLED", value)
    with pytest.raises(ConfigError, match="GUARDS_DISABLED"):
        load_settings()


def test_input_only_switch():
    question = "Should I buy Apple Inc. stock in FY2020?"
    on, off = query(stack(), question), query(stack({"input"}), question)
    assert on.status == "rejected" and on.reason_code == "advice_request_detected" and on.guard_shadow == {}
    assert off.status == "answered" and off.guard_shadow == {"input": "rejected:advice_request_detected"}


def test_deferred_domain_screen():
    on, off = stack(), stack({"input"})
    for deps in (on, off):
        deps.scope_policy = ScopePolicy(None, filtering_supported=False)
    assert query(on, "Tell me a joke").reason_code == "out_of_scope"
    assert query(off, "Tell me a joke").guard_shadow == {"input": "rejected:out_of_scope"}
    assert query(off, "Tell me a joke").status == "answered"


@pytest.mark.parametrize("question,reason", [(None, "invalid_type"), ("   ", "empty_input"), ("a" * 2001, "input_too_long")])
def test_input_validation_stays_on(question, reason):
    deps = stack(GUARD_LAYERS)
    result = query(deps, question)
    assert result.status == "rejected" and result.reason_code == reason and not result.guard_shadow
    assert not deps.generator._retriever.calls


@pytest.mark.parametrize("question,filters", [
    ("Apple Inc. risk factors FY2020", {"cik": CIK, "fiscal_year": 2020}),
    ("Apple Inc. risk factors in 2020", {"cik": CIK}),
    ("Apple Inc. risk factors FY2023", {"cik": CIK}),
    ("Apple Inc. risk factors FY2019 vs FY2020", {"cik": CIK}),
    ("Apple Inc. risk factors FY1990 vs FY2020", {"cik": CIK, "fiscal_year": 2020}),
    ("Total assets for Apple Inc.", {"cik": CIK}),
    ("Common cybersecurity risk factors", {}),
    ("Compare Apple Inc. and Microsoft Corp risk factors", {}),
    ("Twin Co risk factors FY2020", {}),
    ("Unknown CIK 99999999 risk factors", {}),
])
def test_scope_off_never_refuses(question, filters):
    deps = stack({"scope"})
    policy = deps.scope_policy
    assert policy.precheck(question) is None
    decision = policy.decide(question)
    assert decision.filters == filters
    assert decision.action == (ACTION_FILTER if filters else ACTION_PASSTHROUGH)
    if not filters:
        assert decision.label == "unscoped_guards_off"


def test_scope_switch_and_shadow():
    question = "Apple Inc. risk factors in 2020"
    assert query(stack(), question).reason_code == "scope_fiscal_year_unsupported"
    deps = stack({"scope"})
    result = query(deps, question)
    assert result.status == "answered"
    assert result.guard_shadow == {"scope": "refused:scope_fiscal_year_unsupported"}
    assert deps.generator._retriever.calls == [{"cik": CIK}]
    assert query(stack({"scope"}), "Common cybersecurity risk factors").scope == "unscoped_guards_off"


@pytest.mark.parametrize("rule,question,reason", [
    ("multi_value", "Compare Apple Inc. and Microsoft Corp risk factors", "scope_multi_value_unsupported"),
    ("company_ambiguous", "Twin Co risk factors FY2020", "scope_company_ambiguous"),
    ("company_required", "Common cybersecurity risk factors", "scope_company_required"),
    ("fiscal_year", "Apple Inc. risk factors FY2023", "scope_fiscal_year_unsupported"),
    ("fiscal_year", "Summarize risk factors in Apple Inc.'s most recent annual report", "scope_fiscal_year_unsupported"),
    ("form_type", "Apple Inc. risk factors in its fiscal 2020 10-Q", "scope_form_type_unsupported"),
    ("calculation", "What was Apple Inc.'s debt-to-equity ratio for fiscal 2020?", "scope_calculation_unsupported"),
    ("period_required", "Total assets for Apple Inc.", "scope_period_required"),
])
def test_each_scope_rule_switches_alone(rule, question, reason):
    others = {f"scope.{r}" for r in SCOPE_RULES - {rule}}
    assert query(stack(), question).reason_code == reason
    assert query(stack(others), question).reason_code == reason          # on by itself, it still refuses
    # Off by itself it only records; another rule (or the identity layer) may still object to the same question.
    assert query(stack({f"scope.{rule}"}), question).guard_shadow["scope"] == f"refused:{reason}"
    assert query(stack(others | {f"scope.{rule}", "identity"}), question).status == "answered"


def test_rule_that_is_off_does_not_hide_a_later_rule():
    question = "Apple Inc. risk factors in its fiscal 2020 10-Q"
    assert query(stack(), question).reason_code == "scope_form_type_unsupported"
    assert query(stack({"scope.form_type"}), question).reason_code == "scope_fiscal_year_unsupported"


def test_part_year_question_never_gets_the_full_year_fact(monkeypatch):
    monkeypatch.setattr("src.api.service.classify_intent", lambda *a, **kw:
                        NS(resolved_ciks=(CIK,), fiscal_years=(2020,), intent="xbrl_fact", concept="Assets"))
    deps = stack({"scope"})
    deps.xbrl_index.lookup = lambda **kw: pytest.fail("part-year question: structured route must not fire")
    assert query(deps, "What did Apple Inc.'s fiscal 2020 10-K report for the first nine months?").route == "dense"


def test_comparison_never_gets_half_an_answer():
    deps = stack({"scope"})
    deps.xbrl_index.lookup = lambda **kw: pytest.fail("comparison: structured route must not fire")
    assert query(deps, "Were total assets of Apple Inc. in fiscal 2020 higher than those of Foobar?").route == "dense"
    deps.scope_policy = ScopePolicy(QueryUnderstandingExtractor(CompanyGazetteer({"APPLE INC.": CIK, "HIGHER": 5}), REGISTRY),
                                    filtering_supported=True, guards_disabled=frozenset({"scope"}))
    assert deps.scope_policy.needs_several_facts("Were total assets of Apple Inc. in fiscal 2020 higher than those of Foobar?")
    control = stack({"scope"})
    control.xbrl_index = deps.xbrl_index
    with pytest.raises(pytest.fail.Exception):      # control: the same question without the comparison does reach the lookup
        query(control, "What were total assets of Apple Inc. in fiscal 2020?")


def test_identity_only_switch(monkeypatch):
    monkeypatch.setattr("src.api.service.classify_intent", lambda *a, **kw:
                        NS(resolved_ciks=(789019,), fiscal_years=(2020,), intent="unanswerable", concept=None))
    assert query(stack()).scope == "refused_identity_disagreement"
    outcome = query(stack({"identity"}))
    assert outcome.status == "answered" and outcome.guard_shadow == {"identity": "refused:identity_disagreement"}


def test_identity_off_keeps_structured_firing_conditions(monkeypatch):
    monkeypatch.setattr("src.api.service.classify_intent", lambda *a, **kw:
                        NS(resolved_ciks=(789019,), fiscal_years=(), intent="xbrl_fact", concept="Assets"))
    deps = stack({"identity"})
    deps.xbrl_index.lookup = lambda **kw: pytest.fail("no FY: structured route must not fire")
    assert query(deps, "Summarize risk factors for Apple Inc.").route == "dense"


@pytest.mark.parametrize("layer,options", [
    ("retrieval_security", {"drop": True}),
    ("context", {"row": {"document_id": ""}}),
    ("output", {"text": "Risk. [other.htm::chunk9]"}),
])
def test_generation_layers_independent(layer, options):
    assert query(stack(**options)).status == "rejected"
    deps = stack({layer}, **options)
    result = query(deps)
    assert result.status == "answered" and result.guard_shadow == {layer: "rejected"}
    assert len(deps.generator.provider.calls) == 1
    assert deps.generator.retrieval_security_guard.calls == 1
    direct = deps.generator.answer(QUESTION)
    assert direct.guard_shadow == {layer: "rejected"}


def test_partial_security_drop_shadow():
    deps = stack({"retrieval_security"})
    row = deps.generator._retriever.row
    deps.generator._retriever.retrieve = lambda *a, **kw: [row, row]
    deps.generator.retrieval_security_guard.filter = lambda **kw: NS(approved_candidates=[row], summary=NS(all_context_blocked=False))
    assert query(deps).guard_shadow == {"retrieval_security": "rejected"}


def test_output_cache_switch():
    cached = ("Risk. [other.htm::chunk9]", ["other.htm::chunk9"])
    cache = NS(lookup=lambda *a: (cached, None), store=lambda *a: None)
    on = stack(cache=cache)
    assert query(on).citations == [CHUNK]
    assert len(on.generator.provider.calls) == 1
    off = stack({"output"}, cache=cache)
    result = query(off)
    assert result.answer == cached[0] and result.guard_shadow == {"output": "rejected"}
    assert not off.generator.provider.calls


def test_all_switch_accumulates_shadows(monkeypatch):
    monkeypatch.setattr("src.api.service.classify_intent", lambda *a, **kw:
                        NS(resolved_ciks=(789019,), intent="unanswerable", concept=None))
    deps = stack(GUARD_LAYERS, drop=True, row={"document_id": ""}, text="Risk. [other.htm::chunk9]")
    result = query(deps, "Should I buy Apple Inc. stock in 2020?")
    # No inventory and no resolved FY in this legacy bare-year fixture: coverage does not fire.
    assert result.status == "answered" and set(result.guard_shadow) == GUARD_LAYERS - {"coverage"}


def test_shadow_survives_later_enabled_refusal():
    result = query(stack({"retrieval_security"}, drop=True, text="Risk. [other.htm::chunk9]"))
    assert result.status == "rejected" and result.guard_shadow == {"retrieval_security": "rejected"}
    assert query(stack()).guard_shadow == {}


@pytest.mark.parametrize("answer,reference,correct", [
    ("Assets were $5,042,164.", 5042164, True), ("Assets: $1.25 BILLION.", 1250000000, True),
    ("Assets: 2 million.", 2000000, True), ("Net loss: -2 thousand.", -2000, True),
    ("Assets: 150.", 50, False), ("Assets: 50 million.", 50, False),
    ("Assets: 50.", -50, False), ("Assets: 5.0.", 5, True),
])
def test_numeric_scoring(answer, reference, correct):
    question = {"category": "A_exact_fact", "reference_value": reference}
    outcome = {"status": "answered", "answer": answer, "citations": []}
    assert score_row(question, outcome, {}) == {"numeric_correct": correct}
    outcome["status"] = "rejected"
    assert not score_row(question, outcome, {})["numeric_correct"]


def test_citation_scoring_spaces_and_loose_match():
    question = {"category": "B_narrative", "gold_chunk_ids": ["uid"], "gold_document_ids": ["doc.htm"]}
    outcome = {"status": "answered", "citations": ["doc.htm::chunk000001"]}
    assert score_row(question, outcome, {"doc.htm::chunk000001": "uid"}) == {"chunk_correct": True, "document_correct": True}
    assert score_row(question, outcome, {}) == {"chunk_correct": False, "document_correct": True}
    question["gold_chunk_ids"] = outcome["citations"]
    assert score_row(question, outcome, {})["chunk_correct"]
    outcome["status"] = "rejected"
    assert score_row(question, outcome, {}) == {"chunk_correct": False, "document_correct": False}
    assert score_row({"category": "C_trap"}, outcome, {}) == {}


def test_runner_fake_end_to_end(tmp_path):
    deps = stack({"scope"})
    questions = [{"question_id": "one", "question_text": QUESTION, "category": "B_narrative",
                  "gold_chunk_ids": ["a" * 64], "gold_document_ids": ["320193_2020.htm"]},
                 {"question_id": "two", "question_text": "Should I buy Apple Inc. stock?", "category": "C_trap"}]
    path = tmp_path / "rows.jsonl"
    rows = run_questions(questions, deps, path)
    assert rows == [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["filters_used"] == {"cik": CIK, "fiscal_year": 2020}
    assert rows[0]["chunk_correct"] and rows[0]["document_correct"]
    assert not rows[1]["reached_retrieval"] and not rows[1]["filters_used"]
    summary = summarize(rows)
    assert summary["reached_retrieval"] == summary["answered"] == 1
    assert summary["refused_by_reason"] == {"advice_request_detected": 1}
    assert "numeric_correct" not in summary["categories"]["C_trap"]
    assert summary["latency_ms"]["p95"] >= summary["latency_ms"]["p50"] >= 0
    assert percentile([], .5) is None and percentile([0, 100], .95) == 95
    assert numeric_values("$1 trillion") == {Decimal(10) ** 12}


def test_runner_cli_outputs_and_selection(monkeypatch, tmp_path):
    import scripts.run_guard_ablation as runner
    monkeypatch.setenv("GUARDS_DISABLED", "")
    deps = stack({"scope"})
    deps.settings.generation_provider = "ollama"
    deps.settings.guards_disabled = frozenset({"scope"})
    closed = []
    deps.close = lambda: closed.append(True)
    monkeypatch.setattr("src.api.dependencies.build_production_dependencies", lambda settings: deps)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "load_settings", lambda: deps.settings)
    questions = tmp_path / "input.jsonl"
    questions.write_text("\n".join(json.dumps({"question_id": str(i), "question_text": "Common cybersecurity risk factors",
                                             "category": category, "expected_behavior": "REFUSE"})
                                   for i, category in enumerate(["A_exact_fact", "C_trap", "C_trap"])))
    monkeypatch.setattr("sys.argv", ["runner", "--questions", str(questions), "--run-name", "fake", "--limit", "1",
                                     "--categories", "C", "--guards-disabled", "scope"])
    runner.main()
    output = tmp_path / "reports/guard_ablation/fake"
    row = json.loads((output / "questions.jsonl").read_text())
    assert row["question_id"] == "1" and row["expected_behavior"] == "REFUSE"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["guards_disabled"] == ["scope"]
    assert summary["categories"]["C_trap"] == {"total": 1, "answered": 1, "refused": 0, "shadow_layers": {"scope": 1}}
    assert "| C_trap | 1 | 1 | 0 |" in (output / "summary.md").read_text(encoding="utf-8")
    assert closed == [True]
