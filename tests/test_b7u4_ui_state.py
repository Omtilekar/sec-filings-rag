"""B7u4 - UI state correctness for the workbench (static source/DOM tests; the dynamic behaviour is verified in a REAL browser by scripts/b7u4_browser.py).

These pin the properties behind the reproduced defects: New Chat left a ready plan, the original note and the draft in place; the Run result read a mutable
`scope.source` after an `await`; the workbench must never prefill from prose; a finished run must not leave Run enabled on a consumed plan. The source directory can be
redirected with B7U4_STATIC_OVERRIDE so the same assertions can be run against the pristine (pre-B7u4) copy to prove they fail there. Dynamic browser tests are opt-in
(RUN_B7U4_BROWSER=1) because they launch Chrome. Developer-authored; not independent."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.api.app import STATIC_DIR as DEFAULT_STATIC

STATIC = Path(os.environ.get("B7U4_STATIC_OVERRIDE") or DEFAULT_STATIC)
JS = (STATIC / "app.js").read_text(encoding="utf-8")
HTML = (STATIC / "index.html").read_text(encoding="utf-8")
CSS = (STATIC / "styles.css").read_text(encoding="utf-8")
REPO = Path(__file__).resolve().parents[1]


def fn_body(name: str, nxt: str | None = None) -> str:
    start = JS.index(name)
    if nxt:
        return JS[start:JS.index(nxt, start + len(name))]
    depth, i = 0, JS.index("{", start)
    for j in range(i, len(JS)):
        depth += JS[j] == "{"
        depth -= JS[j] == "}"
        if depth == 0:
            return JS[start:j + 1]
    raise AssertionError(name)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not available")
def test_app_js_parses_as_an_es_module(tmp_path):
    """A duplicate top-level `const` is a SyntaxError that only a MODULE parse reports (found during B7u4: a plain `node --check app.js` missed it)."""
    mjs = tmp_path / "app_check.mjs"
    mjs.write_text(JS, encoding="utf-8")
    out = subprocess.run(["node", "--check", str(mjs)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[:400]


def test_new_chat_resets_the_scope_state_and_the_reset_clears_everything():
    handler = JS[JS.index('newChatBtn.addEventListener("click"'):JS.index("/* ---", JS.index('newChatBtn.addEventListener("click"'))]
    assert "resetScopeForNewChat()" in handler and "conversationToken += 1" in handler
    reset = fn_body("function resetScopeForNewChat")
    for needle in ("scope.previewSeq += 1", "scope.runSeq += 1", "scope.coverageSeq += 1", "scope.searchSeq += 1", 'scope.source = ""', "scope.digest = null", "scope.planId = null",
                   "scope.readyKey = null", "scope.running = false", "scope.run.disabled = true", 'scope.original.textContent = scope.originalDefault', "scope.topics.value", "scope.company.value",
                   "scope.form", "scope.mode", "scope.kind", "scope.year.value", 'setScopeState("empty")'):
        assert needle in reset, needle


def test_the_run_result_uses_an_immutable_snapshot_and_never_reads_mutable_state_after_the_await():
    ex = fn_body("async function executeScoped", "async function handleScopedOriginal")
    head, tail = ex[:ex.index("await fetchJSONFull")], ex[ex.index("await fetchJSONFull"):]
    assert "const sentSource = scope.source" in head and "const sentPlanId = scope.planId" in head and "const sentLabel" in head
    assert "scope.source" not in tail, "the note shown with a result must be the one captured at click time"
    assert "scope.readback" not in tail and "scopeDraft()" not in tail


def test_a_finished_run_consumes_the_preview_client_side_too():
    ex = fn_body("async function executeScoped", "async function handleScopedOriginal")
    before_await = ex[:ex.index("await fetchJSONFull")]
    for needle in ("scope.digest = null", "scope.planId = null", "scope.readyKey = null", "scope.running = true", 'setScopeState("executing")'):
        assert needle in before_await, needle
    assert "if (runId === scope.runSeq) scope.running = false" in ex and "runId !== scope.runSeq" in ex


def test_a_result_after_new_chat_is_discarded_by_token_and_run_id():
    ex = fn_body("async function executeScoped", "async function handleScopedOriginal")
    assert ex.count("myToken !== conversationToken || runId !== scope.runSeq") == 2          # success and failure paths


def test_the_workbench_never_prefills_from_prose():
    assert "applySuggestions: !scope.workbench" in JS and "applySuggestions: true" not in JS
    pv = fn_body("async function previewScope", "async function executeScoped")
    assert "!scope.workbench || scope.company.value.trim() || scope.choice.value" in pv, "company options come only from what the user typed or chose"
    seg = JS[JS.index("if (applySuggestions && data.suggestions)"):JS.index("if (data.choices)")]
    assert "scope.form" not in seg and "scope.kind" not in seg and "scope.topics" not in seg


def test_catalogue_candidates_need_a_deliberate_click_and_are_never_auto_selected():
    cand = fn_body("function renderCandidates")
    assert 'addEventListener("click", () => { pickCandidate(c); })' in cand and "scope.choice.value" not in cand
    pick = fn_body("function pickCandidate")
    assert "invalidateConfirmation(" in pick and "scope.company.value = \"\"" in pick
    assert "pickCandidate(" not in fn_body("async function runCatalogueSearch")


def test_stale_search_and_coverage_responses_are_ignored():
    assert "mySeq !== scope.searchSeq" in fn_body("async function runCatalogueSearch")
    assert "mySeq !== scope.coverageSeq" in fn_body("async function refreshCoverage")


def test_every_state_of_the_machine_is_reachable_and_mirrored_to_the_dom():
    states = set(re.findall(r'setScopeState\("(\w+)"\)', JS))
    assert {"empty", "editing", "previewing", "ready", "executing", "result", "error"} <= states
    assert "scope.panel.dataset.wbState = next" in fn_body("function setScopeState")


def test_any_edit_invalidates_the_confirmation_and_marks_editing():
    inv = fn_body("function invalidateConfirmation", "function syncScopeFields")
    for needle in ("scope.previewSeq += 1", "scope.digest = null", "scope.planId = null", "scope.readyKey = null", "scope.run.disabled = true", 'setScopeState("editing")'):
        assert needle in inv, needle


def test_workbench_dom_is_hidden_by_default_and_activated_only_for_the_workbench_contract():
    for el_id in ("wb-search", "wb-search-status", "wb-results", "wb-coverage"):
        assert f'id="{el_id}"' in HTML
    assert re.search(r'id="wb-search-field"[^>]*hidden', HTML) and re.search(r'id="wb-coverage"[^>]*hidden', HTML)
    assert 'contract !== "confirmed_scope_v1" && contract !== "workbench_v1"' in JS and 'scope.workbench = contract === "workbench_v1"' in JS


def test_result_rendering_names_each_outcome_and_never_claims_the_original_question_was_answered():
    for kind in ("answered", "generation_failed", "abstained", "no_evidence", "rejected"):
        assert re.search(rf"\b{kind}\s*:", JS[JS.index("const RESULT_KIND_LABEL"):JS.index("function acceptedTaskText")]), kind
    assert "Accepted task:" in JS and "Execution ID:" in JS and "answer_uncited" in JS
    assert "answers the original question" not in JS.lower()


def test_untrusted_text_is_only_written_as_text_in_the_new_code():
    assert not re.search(r"\.innerHTML\s*=|insertAdjacentHTML|document\.write|outerHTML\s*=", JS)


def test_narrow_layout_rules_exist_for_the_panel():
    m = re.search(r"@media \(max-width: 480px\)\s*\{(.*?)\n\}", CSS, re.S)
    assert m and "grid-template-columns: minmax(0, 1fr)" in m.group(1) and ".scope-actions .btn" in m.group(1)
    assert ".wb-pick" in CSS and "overflow-wrap: anywhere" in CSS


def test_run_stays_inert_to_keyboard_focus_and_hover_and_has_one_click_listener():
    calls = [l for l in JS.splitlines() if "executeScoped(" in l and "function executeScoped" not in l]
    assert calls and all('addEventListener("click"' in l for l in calls)
    assert re.search(r'id="scope-run"[^>]*disabled', HTML)


# ---------------------------------------------------------------- dynamic, opt-in (launches Chrome)
browser = pytest.mark.skipif(os.environ.get("RUN_B7U4_BROWSER") != "1", reason="set RUN_B7U4_BROWSER=1 to launch the real-browser scenarios")


@browser
def test_real_browser_core_scenarios_pass_at_desktop_and_390px():
    import sys
    sys.path.insert(0, str(REPO / "scripts"))
    import b7u4_browser as b
    args = b.argparse.Namespace(phase="pytest", label="pytest", mode="workbench_v1", scenarios="V0,N1,S1,D1,V1", static=None, stale=False, port=8110, cdp_port=9343, no_write=True)
    res = b.run(args)
    assert [r["verdict"] for r in res] == ["PASS"] * 5, [(r["scenario"], r["verdict"]) for r in res]
    v1 = next(r for r in res if r["scenario"] == "V1")
    assert v1["viewport_measured"]["innerWidth"] == 390
