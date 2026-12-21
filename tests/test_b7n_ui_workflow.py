"""B7n P1 - Preview -> Run keyboard workflow and confirmation UX (repair-team tests).

These are STATIC source/DOM-order tests (no browser or jsdom exists in this repository): they pin the properties that produced the B7m keyboard finding and
the surrounding confirmation guards. Dynamic behaviour is verified separately in a real browser against a loopback fake-backend server (see the B7n report)."""

from __future__ import annotations

import re

from src.api.app import STATIC_DIR


def _read(name):
    return (STATIC_DIR / name).read_text(encoding="utf-8")


HTML, JS, CSS = _read("index.html"), _read("app.js"), _read("styles.css")
PANEL = HTML[HTML.index('id="scope-panel"'):HTML.index('id="chat-form"')]


def _focusable_ids_in_order(fragment):
    """ids of natively focusable, enabled-at-load-or-not controls in DOM order (tabindex=-1 elements are skipped, as the browser does)."""
    out = []
    for m in re.finditer(r"<(input|select|textarea|button)\b([^>]*)>", fragment):
        attrs = m.group(2)
        idm = re.search(r'id="([^"]+)"', attrs)
        if idm and 'tabindex="-1"' not in attrs:
            out.append(idm.group(1))
    return out


def test_run_is_the_next_focusable_control_after_preview_in_dom_order():
    order = _focusable_ids_in_order(PANEL)
    assert order.index("scope-run") == order.index("scope-preview") + 1, order


def test_the_status_region_is_not_a_tab_stop_and_does_not_sit_between_preview_and_run():
    assert re.search(r'id="scope-status"[^>]*tabindex="-1"', HTML)
    seg = HTML[HTML.index('id="scope-preview"'):HTML.index('id="scope-run"')]
    assert 'id="scope-status"' not in seg


def test_preview_never_steals_focus_after_a_result():
    assert "{ focus: true }" not in JS and "scope.status.focus()" in JS            # the optional helper remains but no caller passes focus:true
    pv = JS[JS.index("async function previewScope"):JS.index("async function executeScoped")]
    assert ".focus(" not in pv and "focus:" not in pv and "focus =" not in pv


def test_run_is_described_by_the_readback_and_the_live_status():
    m = re.search(r'id="scope-run"[^>]*aria-describedby="([^"]+)"', HTML)
    assert m and set(m.group(1).split()) == {"scope-status", "scope-readback"}
    assert re.search(r'id="scope-status"[^>]*role="status"[^>]*aria-live="polite"|id="scope-status"[^>]*aria-live="polite"[^>]*role="status"', HTML)


def test_visible_focus_styles_exist_for_the_action_buttons():
    assert re.search(r"\.scope-actions \.btn:focus-visible\s*\{[^}]*outline:\s*3px", CSS)


def test_run_starts_disabled_and_requires_a_click_never_a_key_or_focus_event():
    assert re.search(r'id="scope-run"[^>]*disabled', HTML)
    calls = [l for l in JS.splitlines() if "executeScoped(" in l and "function executeScoped" not in l]
    assert calls and all('addEventListener("click"' in l for l in calls)
    assert not re.search(r'addEventListener\(\s*"(?:keydown|keyup|keypress|focus|blur|focusin|focusout)"[^)]*(?:executeScoped|scope\.run)', JS)
    assert "requestSubmit" in JS and "executeScoped" not in JS[JS.index("function init()"):JS.index("\n}\n", JS.index("function init()"))]


def test_run_has_a_duplicate_click_guard_and_stale_response_guards():
    ex = JS[JS.index("async function executeScoped"):JS.index("async function handleScopedOriginal")]
    assert "if (scope.running) return;" in ex and "scope.running = true" in ex and "scope.digest" in ex and "scope.readyKey !== scopeKey()" in ex
    pv = JS[JS.index("async function previewScope"):JS.index("async function executeScoped")]
    assert "mySeq !== scope.previewSeq" in pv and "myKey !== scopeKey()" in pv


def test_every_input_that_defines_the_task_invalidates_the_confirmation():
    for needle in ("scope.company, scope.year, scope.topics", "scope.choice, scope.mode, scope.kind, scope.tag, scope.form", "scope.textarea" if False else "textarea.value.trim() !== scope.source"):
        assert needle in JS, needle
    inv = JS[JS.index("function invalidateConfirmation"):JS.index("function syncScopeFields")]
    assert "scope.previewSeq += 1" in inv and "scope.digest = null" in inv and "scope.run.disabled = true" in inv


def test_form_is_never_preselected_or_hard_coded_and_unselected_form_is_omitted_from_the_draft():
    sel = HTML[HTML.index('id="scope-form"'):HTML.index("</select>", HTML.index('id="scope-form"'))]
    assert 'value="">' in sel and "selected" not in sel
    assert 'form: "10-K"' not in JS and "if (scope.form.value) draft.form = scope.form.value" in JS


def test_suggestions_are_editable_proposals_only_and_never_fill_form_or_task():
    seg = JS[JS.index("if (applySuggestions && data.suggestions)"):JS.index("if (data.choices)")]
    assert "scope.form" not in seg and "scope.kind" not in seg and "scope.topics" not in seg and "executeScoped" not in seg and "scope.run.disabled = false" not in seg


def test_untrusted_text_is_only_ever_written_as_text():
    assert not re.search(r"\.innerHTML\s*=|insertAdjacentHTML|document\.write|outerHTML\s*=", JS)
    for fn in ("renderReadback", "describePrepare"):
        assert fn in JS


def test_reason_specific_messages_exist_for_the_new_and_existing_failure_codes():
    for code in ("generation_failed", "scope_no_evidence", "advice_request_detected", "scope_confirmation_required", "scope_form_required", "scope_confirmation_stale"):
        assert re.search(rf"\b{code}\s*:", JS), code
    assert "source_relative_period" in JS and "source_period_end_uncertain" in JS and "source_multiple_or_ambiguous_entities" in JS
    assert "declined by an input guardrail before retrieval" not in JS


def test_the_original_question_and_scope_statement_remain_separate_and_visible():
    assert 'id="scope-original"' in HTML and 'id="scope-readback"' in HTML and "chat-msg-scope" in JS and "Original question (not answered by this result)" in JS


def test_guard_reason_codes_without_a_scope_prefix_get_their_own_guidance_not_the_generic_text():
    dp = JS[JS.index("function describePrepare"):JS.index("async function previewScope")]
    assert "REASON_GUIDANCE[r] ? r" in dp, "codes such as advice_request_detected must be looked up as given before the scope_ prefix is tried"
    assert re.search(r"\badvice_request_detected\s*:", JS) and re.search(r"\bprompt_injection_detected\s*:", JS)


def test_flags_about_the_original_question_are_announced_for_ready_plans_as_well():
    pv = JS[JS.index("async function previewScope"):JS.index("async function executeScoped")]
    assert "Noticed about your original question" in pv
    assert pv.index("if (data.status === \"ready\")") < pv.index("Noticed about your original question")
    assert "} else if (Array.isArray(data.flags)" not in pv
