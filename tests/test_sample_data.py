"""The committed sample dataset, through the real startup code and the real request flow. Only the models are fakes."""
import dataclasses
import json
import re

import numpy as np
import pytest

import src.api.dependencies as dependencies
import src.storage
from scripts import sample_data
from scripts.demo import SAMPLE_SETTINGS
from scripts.smoke_server import CHECKS
from src.api.service import handle_query
from src.config import load_settings
from src.generation.provider import ProviderResponse


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("sample") / "built"
    assert sample_data.build(built=path) == path
    return path


@pytest.fixture
def deps(built, monkeypatch):
    for key, value in {**SAMPLE_SETTINGS, "SAMPLE_DATA": "true"}.items():
        monkeypatch.setenv(key, value)
    settings = load_settings()
    assert settings.storage_root == (sample_data.SAMPLE_DIR / "built").resolve()
    settings = dataclasses.replace(settings, storage_root=built)
    monkeypatch.setattr(src.storage, "get_settings", lambda: settings)

    def no_model(*_args, **_kwargs):
        raise AssertionError("a model was loaded")
    monkeypatch.setattr(dependencies, "load_embedding_model", no_model)
    built_deps = dependencies.build_production_dependencies(settings)
    yield built_deps
    built_deps.close()


def ask(deps, question):
    return handle_query(question, max_length=2000, generator=deps.generator, gazetteer=deps.gazetteer, registry=deps.registry,
                        xbrl_index=deps.xbrl_index, scope_policy=deps.scope_policy, concept_resolver=deps.concept_resolver,
                        ratio_calculator=deps.ratio_calculator)


@pytest.mark.parametrize("question,status,expected", CHECKS)
def test_figures_ratios_and_refusals_need_no_model(deps, question, status, expected):
    out = ask(deps, question)
    assert out.status == status
    assert expected.lower() in (out.answer.replace(",", "") if status == "answered" else out.reason_code).lower()


def test_filing_question_reaches_the_answer_model_with_passages_from_the_right_filing(deps, monkeypatch):
    seen = {}

    class Provider:
        def generate(self, request):
            seen["request"] = str(request)
            chunk = re.search(r"909832_2020\.htm::chunk\d+", seen["request"])[0]
            return ProviderResponse(text=f"Costco operated 795 warehouses [{chunk}].", requested_model="fake", response_model="fake",
                                    provider_name="fake", response_provider=None, prompt_tokens=1, completion_tokens=1, total_tokens=2,
                                    temperature_requested=0.0, latency_ms=0.1)

    loads = []
    monkeypatch.setattr(dependencies, "load_embedding_model", lambda spec, device: loads.append(device) or object())
    monkeypatch.setattr(dependencies, "encode_queries", lambda spec, model, texts, batch_size: np.full((len(texts), 1024), 1 / 32, np.float32))
    monkeypatch.setattr(deps.generator, "_provider", Provider())
    for _ in range(2):
        out = ask(deps, "How many warehouses did Costco operate at the end of fiscal 2020?")
    assert out.status == "answered" and out.citations and all(c.startswith("909832_2020") for c in out.citations)
    assert "795" in seen["request"]
    assert loads == ["cpu"]  # loaded on first use, once


def test_sample_never_shares_the_full_index_identity(deps):
    full = json.loads((sample_data.ROOT / "configs/phase_4_4_full_corpus_vector_index.json").read_text(encoding="utf-8"))
    assert deps.dense_runtime["artifact_status"] == "sample"
    assert deps.dense_runtime["dense_index_identity_hash"] != full["index_identity_hash"]
    expected = {(cik, fy) for cik, years in sample_data.FILINGS.items() for fy in years}
    assert deps.scope_policy.coverage_pairs == expected


def test_damaged_or_outdated_sample_is_detected(built, tmp_path):
    assert sample_data.is_built(built=built)
    copy = tmp_path / "sample"
    copy.mkdir()
    for name in ("chunks.parquet", "facts.parquet", "submissions.parquet", "manifest.json"):
        (copy / name).write_bytes((sample_data.SAMPLE_DIR / name).read_bytes())
    (copy / "facts.parquet").write_bytes(b"damaged")
    with pytest.raises(SystemExit, match="facts.parquet"):
        sample_data.build(copy)
    assert not sample_data.is_built(copy)


def test_missing_build_gives_a_clear_startup_error(tmp_path, monkeypatch):
    monkeypatch.setenv("SAMPLE_DATA", "true")
    settings = dataclasses.replace(load_settings(), storage_root=tmp_path)
    monkeypatch.setattr(src.storage, "get_settings", lambda: settings)
    with pytest.raises(dependencies.DependencyInitializationError, match="sample_data.py build"):
        dependencies.build_production_dependencies(settings)


def test_container_mode_accepts_bridge_clients_but_keeps_the_other_checks(monkeypatch):
    import uvicorn

    from src.api.local_server import main
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(app=app, **kw))
    assert main(["--container"]) == 0
    boundary = seen["app"].state.request_boundary
    assert seen["host"] == "0.0.0.0" and boundary.cfg.require_loopback_client is False
    assert boundary.cfg.allowed_hostnames == {"127.0.0.1", "localhost", "[::1]"}
    assert main([]) == 0 and seen["app"].state.request_boundary.cfg.require_loopback_client is True
