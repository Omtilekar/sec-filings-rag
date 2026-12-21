"""B7u4a Phase 2 - the intermittent confirmed_scope_v1 browser failure.

Root cause (reproduced 10/10 in a real browser, both opt-in modes): the chat submit handler returned focus to the chat box in its `finally`, AFTER the asynchronous
preview chain finished. A user (or the harness) who had meanwhile moved to another control lost focus, so a following Arrow/typing went to the chat box and the form
never completed. The fix refocuses the chat box only when focus is nowhere in particular (body) or already on the chat box/send button. Static test here; the dynamic
proof is scripts/b7u4a_confirmed_trials.py (results/group3_b7u4a_confirmed_mode_browser.jsonl). Developer-authored; not independent."""

from __future__ import annotations

import os
import re
from pathlib import Path

from src.api.app import STATIC_DIR as DEFAULT_STATIC

STATIC = Path(os.environ.get("B7U4A_STATIC_OVERRIDE") or DEFAULT_STATIC)
JS = (STATIC / "app.js").read_text(encoding="utf-8")


def submit_handler() -> str:
    start = JS.index('form.addEventListener("submit", async (event) => {')
    return JS[start:JS.index("  initScopedMode();", start)]


def test_the_submit_handler_does_not_steal_focus_from_a_control_the_user_moved_to():
    h = submit_handler()
    fin = h[h.index("} finally {"):]
    assert "textarea.focus()" in fin, "focus must still return to the chat box in the ordinary case"
    guard = re.search(r"if \(([^)]*)\)\s*textarea\.focus\(\);", fin)
    assert guard, "the late refocus must be conditional"
    cond = guard.group(1)
    assert "document.activeElement" in cond and "document.body" in cond and "textarea" in cond and "sendBtn" in cond, cond
    assert not re.search(r"^\s*textarea\.focus\(\);\s*$", fin, re.M), "an unconditional refocus after an await is the defect"


def test_the_empty_submit_and_new_chat_refocus_are_synchronous_user_actions_and_stay_unconditional():
    h = submit_handler()
    assert h.index("textarea.focus();") < h.index("inFlight = true"), "the empty-question branch refocuses synchronously"
    nc = JS[JS.index('newChatBtn.addEventListener("click"'):]
    assert "textarea.focus();" in nc[:700]
