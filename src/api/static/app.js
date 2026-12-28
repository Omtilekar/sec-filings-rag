// Task 4.12 - SEC RAG project showcase + query UI.
// Zero-build vanilla JS (ES module). Same-origin relative requests only -
// never hardcodes a host/port. Never uses innerHTML for API-returned or
// data-file text; every dynamic value goes through textContent or an
// explicit safe DOM builder below.

import { PROJECT_DATA } from "./project-data.js";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

function el(tag, { className, text, attrs } = {}) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  }
  return node;
}

/** Answer text, with pipe-table blocks drawn as tables. Everything is set as text, never as HTML. */
function appendAnswer(parent, text) {
  for (const block of text.split(/\n{2,}/)) {
    const lines = block.split("\n");
    if (lines.length < 3 || !/^\| ---/.test(lines[1]) || !lines.every((line) => line.startsWith("|"))) {
      parent.appendChild(el("p", { className: "chat-msg-answer", text: block }));
      continue;
    }
    const cells = (line) => line.slice(1, -1).split("|").map((cell) => cell.trim());
    const table = el("table", { className: "dashboard-table" });
    const addRow = (section, tag, line) => {
      const row = el("tr");
      cells(line).forEach((cell) => row.appendChild(el(tag, { text: cell, attrs: tag === "th" ? { scope: "col" } : {} })));
      section.appendChild(row);
    };
    const head = el("thead");
    const body = el("tbody");
    addRow(head, "th", lines[0]);
    lines.slice(2).forEach((line) => addRow(body, "td", line));
    table.append(head, body);
    const scroll = el("div", { className: "table-scroll", attrs: { tabindex: "0", role: "region", "aria-label": "Reported figures" } });
    scroll.appendChild(table);
    parent.appendChild(scroll);
  }
}

/* ------------------------------------------------------------- theme --- */

function initTheme() {
  const toggle = $("#theme-toggle");
  if (!toggle) return;
  const stored = safeGet("sec-rag-theme");
  if (stored === "light" || stored === "dark") {
    document.documentElement.setAttribute("data-theme", stored);
    toggle.setAttribute("aria-pressed", String(stored === "light"));
  }
  toggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const prefersLight = window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
    const effectiveCurrent = current || (prefersLight ? "light" : "dark");
    const next = effectiveCurrent === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    toggle.setAttribute("aria-pressed", String(next === "light"));
    safeSet("sec-rag-theme", next);
  });
}

function safeGet(key) {
  try { return window.localStorage.getItem(key); } catch { return null; }
}
function safeSet(key, value) {
  try { window.localStorage.setItem(key, value); } catch { /* ignore */ }
}

/* ------------------------------------------------------------ live status */

// B7u3 local session capability. POST /session exists only when the server enforces the request boundary (404/405 = not required).
// The token lives in memory only (never localStorage) and is sent as a custom header, which a cross-site page cannot add without a preflight
// the server never answers. The server remains the authority: this is plumbing, not the control.
const GUARDED_POSTS = new Set(["/query", "/query/prepare", "/query/execute"]);
let sessionToken = null;
let sessionChecked = false;
let sessionInFlight = null;

async function ensureSession(force = false) {
  if (!force && sessionChecked) return sessionToken;
  if (!sessionInFlight) {
    sessionInFlight = (async () => {
      const res = await fetch("/session", { method: "POST" });
      if (res.status === 404 || res.status === 405) { sessionToken = null; sessionChecked = true; return null; }
      if (!res.ok) { const err = new Error(`session request failed with ${res.status}`); err.status = res.status; throw err; }
      sessionToken = (await res.json()).token || null;
      sessionChecked = true;
      return sessionToken;
    })().finally(() => { sessionInFlight = null; });
  }
  return sessionInFlight;
}

async function fetchJSONFull(path, options) {
  const opts = { ...(options || {}) };
  const guarded = (opts.method || "GET").toUpperCase() === "POST" && GUARDED_POSTS.has(path);
  const send = async () => {
    const o = { ...opts, headers: { ...(opts.headers || {}) } };
    if (guarded) { const t = await ensureSession(); if (t) o.headers["X-Session-Token"] = t; }
    return fetch(path, o);
  };
  let res = await send();
  // A 401 is rejected before any backend work, so one session refresh + retry is safe for everything EXCEPT execute, whose plan is bound to the old session.
  if (res.status === 401 && guarded && path !== "/query/execute") { await ensureSession(true); res = await send(); }
  if (!res.ok) {
    const err = new Error(`request to ${path} failed with ${res.status}`);
    err.status = res.status;
    throw err;
  }
  return { data: await res.json(), headers: res.headers };
}

async function fetchJSON(path, options) {
  return (await fetchJSONFull(path, options)).data;
}

function setStatusDot(dotEl, state) {
  if (!dotEl) return;
  dotEl.setAttribute("data-state", state);
}

async function refreshLiveStatus() {
  const heroDot = $("#hero-status-dot");
  const heroLabel = $("#hero-status-label");

  try {
    await fetchJSON("/health");
  } catch {
    setStatusDot(heroDot, "down");
    if (heroLabel) heroLabel.textContent = "Service unreachable";
    return;
  }

  try {
    const status = await fetchJSON("/status");
    const ready = Boolean(status.ready);
    setStatusDot(heroDot, ready ? "ok" : "unknown");
    if (heroLabel) heroLabel.textContent = ready ? "Live and ready" : "Starting up";
    updateGenerationProviderNote(status);
  } catch {
    setStatusDot(heroDot, "unknown");
    if (heroLabel) heroLabel.textContent = "Status unavailable";
  }
}

function updateGenerationProviderNote(status) {
  const note = $("#provider-note");
  if (!note) return;
  const provider = status && status.config ? status.config.generation_provider : null;
  if (provider) {
    note.hidden = false;
    const textEl = $("#provider-note-text", note);
    if (textEl) textEl.textContent = `This deployment currently resolves generation through "${provider}". Answers on the dense route may call that external provider.`;
  } else {
    note.hidden = true;
  }
}

/* ---------------------------------------------------------------- chat -- */

const CHAT_MAX_LENGTH = 2000; // matches src/config.py's DEFAULT_INPUT_GUARD_MAX_LENGTH
const CHAT_NEAR_LIMIT_THRESHOLD = 1800;
const CHAT_REQUEST_TIMEOUT_MS = 30000;

function autosizeTextarea(textarea) {
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(textarea.scrollHeight, 200)}px`;
}

// Reason-appropriate guidance (no generic "declined by a guardrail" for every refusal). Never shows blocked text.
const REASON_GUIDANCE = {
  scope_confirmation_required: "This service runs only a confirmed scoped task. Free text is never executed: use the Scoped task panel to choose the company, period and task, preview it, then confirm.",
  scope_confirmation_stale: "The scoped task changed after it was previewed. Preview it again, review it, then run it.",
  scope_task_invalid: "The scoped task was malformed or contained an unsupported field. Check each field and preview again.",
  scope_company_required: "Choose a company.",
  scope_company_unknown: "That company is not in the registry. Use the whole official name or pick one of the suggested registrants.",
  scope_company_ambiguous: "More than one registrant matches. Choose the exact one from the list.",
  scope_company_conflict: "The name and the CIK refer to different registrants. Fix one of them.",
  scope_period_required: "Choose a period: one fiscal year, or any available fiscal year (narrative only).",
  scope_fiscal_year_unsupported: "That period is not supported. Supported: one fiscal year (1993–2020 narrative, 2016–2020 XBRL fact) or any available year (narrative only). Quarters, calendar years, filing years and ranges are not supported.",
  scope_form_type_unsupported: "Only annual 10-K filings are supported.",
  scope_multi_value_unsupported: "Only one company and one period per task is supported.",
  scope_calculation_unsupported: "This needs a calculation (a ratio, margin, return or growth rate) that this tool does not run. Ask for the reported figures one at a time instead.",
  scope_form_required: "Choose the filing form. Only annual 10-K filings are supported; nothing is selected for you.",
  scope_task_required: "Choose a task and fill in its topics or concept.",
  scope_execution_unavailable: "The production executor is not available, so nothing was run.",
  plan_required: "This task was not previewed in this session, so nothing was run. Preview it again, then run it.",
  plan_invalid: "The preview no longer matches this session or has already been replaced, so nothing was run. Preview it again.",
  plan_expired: "The preview expired, so nothing was run. Preview it again to confirm the task.",
  execution_failed: "The previous run of this preview failed. To avoid a duplicate run, preview the task again before running it.",
  generation_failed: "The generation provider returned no usable answer, so nothing is shown. The scoped task and evidence were valid; nothing was retried or widened. You may run it again.",
  answer_uncited: "The model's reply cited no passage, so it is not shown as an answer. This usually means the filing passages found do not contain the answer. Nothing was retried or widened; try naming the topic more exactly.",
  scope_no_evidence: "No approved evidence was found for this scope (or the generated answer failed the output check), so no answer is shown. Nothing was widened or retried.",
  prompt_injection_detected: "The input looked like an attempt to override the system's instructions and was blocked before anything ran.",
  advice_request_detected: "Personalized investment advice is out of scope.",
  pii_detected: "The input appears to contain personal information and was blocked before anything ran.",
  input_too_long: "The input is too long.",
  empty_input: "The input is empty.",
  disallowed_control_character: "The input contains a disallowed control character.",
  invalid_type: "The input had the wrong type.",
  out_of_scope: "The question has no discernible connection to SEC filings or financial topics.",
};

function reasonGuidance(code) {
  if (code && REASON_GUIDANCE[code]) return REASON_GUIDANCE[code];
  return code ? `The request was rejected (${code}).` : "The request was rejected.";
}

// B7u4 (workbench_v1 only): the finer response type the server reports. Shown as text, never colour alone. No label claims the original question was answered.
const RESULT_KIND_LABEL = {
  answered: "Answered (cited)", generation_failed: "Generation failed", abstained: "Abstained (no cited answer)", no_evidence: "No evidence for this scope", rejected: "Rejected",
};

function acceptedTaskText(t) {
  if (!t || !t.company) return "";
  const period = t.period && t.period.mode === "fiscal_year" ? `fiscal year ${t.period.fiscal_year}` : "any available fiscal year";
  const task = t.task && t.task.kind === "xbrl_fact" ? `exact XBRL fact ${t.task.tag}` : `narrative summary of ${(t.task && t.task.topics ? t.task.topics : []).length} subject(s)`;
  return `Accepted task: ${t.company.name} (CIK ${t.company.cik}) \u00b7 ${t.form} \u00b7 ${period} \u00b7 ${task}`;
}

function renderMetricStrip(id, items) {
  const target = $(id);
  if (!target) return;
  target.textContent = "";
  (items || []).forEach((item) => {
    const card = el("div", { className: "metric-item" });
    card.appendChild(el("strong", { text: String(item.value ?? "—") }));
    card.appendChild(el("span", { text: item.label || "" }));
    target.appendChild(card);
  });
}

function renderDashboardTable(target, headers, rows) {
  target.textContent = "";
  const table = el("table", { className: "dashboard-table" });
  const head = el("thead");
  const headRow = el("tr");
  headers.forEach((header) => headRow.appendChild(el("th", { text: header })));
  head.appendChild(headRow);
  table.appendChild(head);
  const body = el("tbody");
  rows.forEach((row) => {
    const tr = el("tr");
    row.forEach((value) => tr.appendChild(el("td", { text: String(value ?? "—") })));
    body.appendChild(tr);
  });
  table.appendChild(body);
  target.appendChild(table);
}

function appendEvidenceCards(bubble, data) {
  if (!Array.isArray(data.citations) || data.citations.length === 0) return;
  const section = el("div", { className: "evidence-cards" });
  section.appendChild(el("strong", { text: "Evidence used" }));
  data.citations.forEach((citation) => {
    const card = el("div", { className: "evidence-card" });
    const head = el("div", { className: "evidence-card-head" });
    head.appendChild(el("code", { text: citation }));
    const button = el("button", { className: "chat-msg-copy", text: "Inspect", attrs: { type: "button" } });
    const detail = el("p", { className: "evidence-card-detail", text: "Citation identity is present; inspect provenance details." });
    button.addEventListener("click", async () => {
      button.disabled = true;
      try {
        const info = await fetchJSON(`/evidence?citation=${encodeURIComponent(citation)}`);
        detail.textContent = `${info.kind || "evidence"} · ${info.document_id || info.citation || citation} · ${info.verification || ""}`;
      } catch {
        detail.textContent = "Evidence metadata is unavailable in this deployment.";
      } finally { button.disabled = false; }
    });
    head.appendChild(button);
    card.appendChild(head);
    card.appendChild(detail);
    section.appendChild(card);
  });
  bubble.appendChild(section);
}

function appendClaimVerification(bubble, data) {
  if (!data.answer) return;
  const box = el("div", { className: "claim-verification" });
  const button = el("button", { className: "btn btn-secondary", text: data.route === "structured_xbrl_chart" ? "Verify chart facts" : "Verify claim citations", attrs: { type: "button" } });
  const result = el("div", { className: "dashboard-result" });
  button.addEventListener("click", async () => {
    button.disabled = true;
    result.textContent = "Checking citation structure…";
    try {
      const checked = await fetchJSON("/verify/claims", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ answer: data.answer, citations: data.citations || [], route: data.route, chart: data.chart || null }) });
      result.textContent = "";
      result.appendChild(el("p", { className: "dashboard-note", text: `${checked.status} · mechanical citation check only` }));
      (checked.claims || []).forEach((claim) => {
        const row = el("div", { className: "claim-verification-row" });
        row.appendChild(el("span", { text: claim.claim }));
        row.appendChild(el("span", { className: "claim-verification-status", text: claim.status }));
        result.appendChild(row);
      });
      result.appendChild(el("p", { className: "dashboard-note", text: checked.note || "" }));
    } catch {
      result.textContent = "The verifier is unavailable in this deployment.";
    } finally { button.disabled = false; }
  });
  box.appendChild(button);
  box.appendChild(result);
  bubble.appendChild(box);
}

function appendBarChart(bubble, data) {
  const chart = data && data.chart;
  if (!chart || chart.type !== "bar" || !Array.isArray(chart.series)) return;
  const box = el("div", { className: "rag-bar-chart" });
  box.appendChild(el("strong", { className: "rag-bar-chart-title", text: chart.title || "SEC comparison" }));
  const values = chart.series.flatMap((series) => (series.values || []).map((point) => Number(point.value)).filter(Number.isFinite));
  const max = Math.max(...values, 1);
  const legend = el("div", { className: "rag-bar-chart-legend" });
  (chart.series || []).forEach((series, index) => {
    const item = el("span", { className: "rag-bar-chart-legend-item" });
    item.appendChild(el("i", { className: `rag-bar-chart-swatch chart-series-${index % 6}` }));
    item.appendChild(el("span", { text: series.name || `Series ${index + 1}` }));
    legend.appendChild(item);
  });
  box.appendChild(legend);
  (chart.years || []).forEach((year) => {
    const row = el("div", { className: "rag-bar-chart-row" });
    row.appendChild(el("span", { className: "rag-bar-chart-year", text: String(year) }));
    const bars = el("div", { className: "rag-bar-chart-bars" });
    (chart.series || []).forEach((series, index) => {
      const point = (series.values || []).find((value) => value.year === year) || {};
      const line = el("div", { className: "rag-bar-chart-bar-line" });
      const bar = el("div", { className: `rag-bar-chart-bar chart-series-${index % 6}` });
      const hasValue = point.value !== null && point.value !== undefined && point.value !== "";
      const numeric = hasValue ? Number(point.value) : NaN;
      if (Number.isFinite(numeric)) bar.style.width = `${Math.max(2, (numeric / max) * 100)}%`;
      else bar.classList.add("is-missing");
      bar.title = Number.isFinite(numeric) ? `${series.name}: ${numeric.toLocaleString()} ${point.unit || ""}` : `${series.name}: unavailable`;
      line.appendChild(bar);
      line.appendChild(el("span", { className: "rag-bar-chart-value", text: Number.isFinite(numeric) ? numeric.toLocaleString() : "—" }));
      bars.appendChild(line);
    });
    row.appendChild(bars);
    box.appendChild(row);
  });
  if (chart.note) box.appendChild(el("p", { className: "dashboard-note", text: chart.note }));
  bubble.appendChild(box);
}

function initChat() {
  const form = $("#chat-form");
  if (!form) return;
  const textarea = $("#chat-input");
  const sendBtn = $("#chat-send");
  const newChatBtn = $("#new-chat-btn");
  const messagesEl = $("#chat-messages");
  const emptyState = $("#chat-empty");
  const charCount = $("#chat-char-count");

  let inFlight = false;
  let conversationToken = 0;

  function updateCharCount() {
    if (!charCount) return;
    const len = textarea.value.length;
    if (len >= CHAT_NEAR_LIMIT_THRESHOLD) {
      charCount.hidden = false;
      charCount.textContent = `${len} / ${CHAT_MAX_LENGTH}`;
      charCount.setAttribute("data-near-limit", String(len >= CHAT_MAX_LENGTH));
    } else {
      charCount.hidden = true;
    }
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function hideEmptyState() {
    if (emptyState && !emptyState.hidden) emptyState.hidden = true;
  }

  function appendUserMessage(text) {
    const wrap = el("div", { className: "chat-msg chat-msg-user" });
    wrap.appendChild(el("div", { className: "chat-msg-bubble", text }));
    messagesEl.appendChild(wrap);
    scrollToBottom();
  }

  function appendThinking() {
    const wrap = el("div", { className: "chat-msg chat-msg-assistant" });
    const bubble = el("div", { className: "chat-msg-bubble" });
    const thinking = el("div", { className: "chat-thinking" });
    const dots = el("span", { className: "chat-thinking-dots", attrs: { "aria-hidden": "true" } });
    dots.appendChild(el("span"));
    dots.appendChild(el("span"));
    dots.appendChild(el("span"));
    thinking.appendChild(dots);
    thinking.appendChild(el("span", { text: "Thinking through SEC filings and financial data…" }));
    bubble.appendChild(thinking);
    wrap.appendChild(bubble);
    messagesEl.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function appendSystemMessage(text, { isError = false } = {}) {
    const wrap = el("div", { className: `chat-msg chat-msg-system${isError ? " is-error" : ""}` });
    wrap.appendChild(el("div", { className: "chat-msg-bubble", text }));
    messagesEl.appendChild(wrap);
    scrollToBottom();
  }

  function replaceWithAssistantMessage(placeholderNode, data, elapsedMs, scopeNote, extra = {}) {
    const wrap = el("div", { className: "chat-msg chat-msg-assistant" });
    const bubble = el("div", { className: "chat-msg-bubble" });
    if (scopeNote) {
      bubble.appendChild(el("p", { className: "chat-msg-scope", text: scopeNote }));
    }

    const metaRow = el("div", { className: "chat-msg-meta" });
    metaRow.appendChild(el("span", {
      className: `badge ${data.status === "answered" ? "badge-answered" : "badge-rejected"}`,
      text: data.outcome_kind ? (RESULT_KIND_LABEL[data.outcome_kind] || data.outcome_kind) : data.status,
    }));
    if (data.route) {
      metaRow.appendChild(el("span", { className: "badge badge-route", text: data.route }));
    }
    if (data.reason_code) {
      metaRow.appendChild(el("span", { className: "badge badge-rejected", text: data.reason_code }));
    }
    bubble.appendChild(metaRow);
    if (data.accepted_task) {
      bubble.appendChild(el("p", { className: "chat-msg-accepted", text: acceptedTaskText(data.accepted_task) }));
    }

    const answerText = data.answer || (data.status === "rejected"
      ? reasonGuidance(data.reason_code)
      : "No answer text was returned.");
    appendAnswer(bubble, answerText);

    if (Array.isArray(data.citations) && data.citations.length > 0) {
      const list = el("ul", { className: "chat-msg-citations" });
      for (const citation of data.citations) {
        list.appendChild(el("li", { text: citation }));
      }
      bubble.appendChild(list);
    }

    appendBarChart(bubble, data);
    appendEvidenceCards(bubble, data);
    appendClaimVerification(bubble, data);

    const footer = el("div", { className: "chat-msg-footer" });
    const footerMeta = el("span", { text: `Client-observed latency: ${elapsedMs} ms${data.request_id ? ` · request_id: ${data.request_id}` : ""}${extra.executionId ? ` · Execution ID: ${extra.executionId}` : ""}` });
    footer.appendChild(footerMeta);
    if (data.answer) {
      const copyBtn = el("button", { className: "chat-msg-copy", text: "Copy", attrs: { type: "button" } });
      copyBtn.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(data.answer);
          copyBtn.textContent = "Copied";
          setTimeout(() => { copyBtn.textContent = "Copy"; }, 1500);
        } catch {
          /* clipboard API unavailable - silently no-op, never throw to the user */
        }
      });
      footer.appendChild(copyBtn);
    }
    bubble.appendChild(footer);

    wrap.appendChild(bubble);
    placeholderNode.replaceWith(wrap);
    scrollToBottom();
  }

  function replaceWithSystemMessage(placeholderNode, text) {
    placeholderNode.remove();
    appendSystemMessage(text, { isError: true });
  }

  async function sendQuery(question) {
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timeoutId = controller ? setTimeout(() => controller.abort(), CHAT_REQUEST_TIMEOUT_MS) : null;
    try {
      return await fetchJSON("/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
        signal: controller ? controller.signal : undefined,
      });
    } finally {
      if (timeoutId) clearTimeout(timeoutId);
    }
  }

  function messageForError(err) {
    if (err && err.name === "AbortError") {
      return "That took longer than expected. Please try again.";
    }
    if (err && err.status === 503) {
      return "The generation provider is temporarily unavailable. Please try again in a moment.";
    }
    if (err && err.status === 500) {
      return "Something went wrong on the server. Please try again.";
    }
    if (err && err.status === 422) {
      return "That request wasn't valid. Try rephrasing your question.";
    }
    if (err && err.status === 401) {
      return "Your local session was reset (for example the server restarted). Nothing was run. Preview the task again.";
    }
    if (err && err.status === 409) {
      return "This task is already running or its outcome is unknown. It was not started a second time. Wait, or preview it again to start a new run deliberately.";
    }
    if (err && err.status === 429) {
      return "Too many requests. Wait a moment and try again.";
    }
    if (err && err.status) {
      return `The service returned an error (HTTP ${err.status}). Please try again.`;
    }
    return "Couldn't reach the RAG service. Check your connection and try again.";
  }

  /* ---- confirmed_scope_v1 (opt-in). Active only when /status reports query_contract=confirmed_scope_v1. ----
     Free text is never executed. Preview (prepare) is non-executing; Run is enabled only for a ready plan whose
     digest still matches the current form. Any edit invalidates the confirmation immediately. */
  const scope = {
    active: false, workbench: false, state: "empty", previewSeq: 0, runSeq: 0, coverageSeq: 0, searchSeq: 0, source: "", digest: null, planId: null, readyKey: null, running: false,
    originalDefault: "", readbackDefault: "",
    search: $("#wb-search"), searchStatus: $("#wb-search-status"), results: $("#wb-results"), coverage: $("#wb-coverage"),
    panel: $("#scope-panel"), company: $("#scope-company"), choice: $("#scope-company-choice"), mode: $("#scope-period-mode"), form: $("#scope-form"), year: $("#scope-year"),
    kind: $("#scope-kind"), topics: $("#scope-topics"), tag: $("#scope-tag"), topicsWrap: $("#scope-topics-wrap"), tagWrap: $("#scope-tag-wrap"),
    preview: $("#scope-preview"), run: $("#scope-run"), status: $("#scope-status"), original: $("#scope-original"), readback: $("#scope-readback"),
  };

  const SCOPE_FLAG_TEXT = {
    source_period_unsupported: "the original question seems to contain a period this task cannot express (quarter, half-year, month/date, calendar or filing year, range)",
    source_form_unsupported: "the original question seems to name a form other than the 10-K",
    source_period_end_uncertain: "the original question describes a fiscal year END; that does not establish which fiscal-year label to use, so choose the year yourself",
    source_instruction_override: "the original question contains text that tries to change how the assistant behaves; it has no effect on the scoped task, which comes only from the fields you choose",
    source_relative_period: "the original question uses relative timing (\u201clatest\u201d, \u201cmost recent\u201d, \u201ccurrently\u201d, \u201cthis year\u201d\u2026); this service never guesses which fiscal year that means, so choose a specific fiscal year or \u201cany available year\u201d yourself",
    source_unrecognized_terms: "part of the original question was not understood and is not part of the scoped task",
    source_multiple_or_ambiguous_entities: "the original question seems to involve more than one company or an ambiguous name",
  };

  function setScopeStatus(text, { focus = false } = {}) {
    scope.status.textContent = text;
    if (focus) scope.status.focus();
  }

  function scopeDraft() {
    const typed = scope.company.value.trim();
    const chosen = scope.choice.value;
    const company = {};
    if (chosen) company.cik = Number(chosen);
    else if (/^\d+$/.test(typed)) company.cik = Number(typed);
    else if (typed) company.name = typed;
    const period = {};
    if (scope.mode.value) period.mode = scope.mode.value;
    if (scope.mode.value === "fiscal_year" && scope.year.value !== "") period.fiscal_year = Number(scope.year.value);
    const task = {};
    if (scope.kind.value) task.kind = scope.kind.value;
    if (scope.kind.value === "narrative_summary") {
      task.topics = scope.topics.value.split("\n").map((t) => t.trim()).filter((t) => t);
    } else if (scope.kind.value === "xbrl_fact" && scope.tag.value) {
      task.tag = scope.tag.value;
    }
    // B7k: the form is whatever the user explicitly selected; an unselected form is OMITTED (never defaulted), so the server reports it as missing.
    const draft = { company, period, task };
    if (scope.form.value) draft.form = scope.form.value;
    return { source_question: scope.source || null, task: draft };
  }

  function scopeKey() {
    return JSON.stringify(scopeDraft());
  }

  function invalidateConfirmation(message) {
    scope.previewSeq += 1; // a response still in flight for the old text is ignored
    scope.digest = null;
    scope.planId = null;
    scope.readyKey = null;
    scope.run.disabled = true;
    if (!scope.running) setScopeState("editing");
    if (message) setScopeStatus(message);
  }

  function syncScopeFields() {
    const xbrl = scope.kind.value === "xbrl_fact";
    scope.topicsWrap.hidden = xbrl;
    scope.tagWrap.hidden = !xbrl;
    scope.year.disabled = scope.mode.value !== "fiscal_year";
  }

  function fillSelect(selectEl, items, makeValue, makeLabel, emptyLabel) {
    const keep = selectEl.value;
    while (selectEl.firstChild) selectEl.removeChild(selectEl.firstChild);
    selectEl.appendChild(el("option", { text: emptyLabel, attrs: { value: "" } }));
    for (const item of items) {
      selectEl.appendChild(el("option", { text: makeLabel(item), attrs: { value: String(makeValue(item)) } }));
    }
    if (keep && Array.from(selectEl.options).some((o) => o.value === keep)) selectEl.value = keep;
  }

  function renderReadback(data) {
    while (scope.readback.firstChild) scope.readback.removeChild(scope.readback.firstChild);
    if (data.plan) {
      const dl = el("dl", { className: "scope-plan" });
      for (const [k, label] of [["company", "Company"], ["form", "Form"], ["period", "Period"], ["task", "Task"]]) {
        dl.appendChild(el("dt", { text: label }));
        dl.appendChild(el("dd", { text: String(data.plan[k]) }));
      }
      scope.readback.appendChild(dl);
    } else {
      scope.readback.appendChild(el("p", { text: "Not ready: nothing will run until the scoped task is complete and previewed." }));
    }
    scope.readback.appendChild(el("p", { className: "scope-notice", text: data.notice || "" }));
    if (Array.isArray(data.flags) && data.flags.length > 0) {
      const list = el("ul", { className: "scope-flags" });
      for (const f of data.flags) list.appendChild(el("li", { text: SCOPE_FLAG_TEXT[f] || f }));
      scope.readback.appendChild(list);
    }
  }

  function describePrepare(data) {
    if (data.status === "ready") return "Ready. Review the scoped task above, then choose “Run this scoped task”.";
    // B7n: look the code up as given first (guard codes such as advice_request_detected have no scope_ prefix), then with the scope_ prefix.
    const reasons = (data.reasons || []).map((r) => reasonGuidance(REASON_GUIDANCE[r] ? r : (r.startsWith("scope_") ? r : `scope_${r}`))).filter((t, i, a) => a.indexOf(t) === i);
    const head = data.status === "rejected" ? "Rejected" : "More information needed";
    return `${head}: ${reasons.length ? reasons.join(" ") : "complete the scoped task."}`;
  }

  /* ---- workbench_v1 (opt-in). Catalogue candidates are SUGGESTIONS: nothing is selected until the user clicks, and the server validator decides what can run.
     Coverage is informational (indexed chunks, XBRL presence); it never means a filing exists or a question can be answered. ---- */
  function setScopeState(next) {
    scope.state = next;
    if (scope.panel) scope.panel.dataset.wbState = next;
  }

  function clearNode(node) {
    while (node && node.firstChild) node.removeChild(node.firstChild);
  }

  function coverageRow(label, state, detail) {
    const row = el("p", { className: "wb-cov-row" });
    row.appendChild(el("span", { className: "wb-cov-label", text: `${label}: ` }));
    row.appendChild(el("span", { className: "wb-cov-state", text: String(state), attrs: { "data-state": String(state) } }));
    if (detail) row.appendChild(el("span", { className: "wb-cov-detail", text: ` \u2014 ${detail}` }));
    return row;
  }

  function renderCoverage(cov, name) {
    clearNode(scope.coverage);
    if (!cov) { scope.coverage.hidden = true; return; }
    scope.coverage.hidden = false;
    scope.coverage.appendChild(el("h3", { className: "scope-subheading", text: `Coverage for ${name ? name + " " : ""}(CIK ${cov.cik}${cov.fiscal_year ? ", FY " + cov.fiscal_year : ""})` }));
    const d = cov.dense || {};
    if (d.cik_state === "unverified") {
      scope.coverage.appendChild(coverageRow("Dense index (CIK)", "unverified", `not verified against the running index: ${(d.reasons || []).join("; ") || "no reason given"}`));
    } else {
      const years = d.fiscal_years && d.fiscal_years.length ? `; indexed fiscal years ${d.fiscal_years[0]}\u2013${d.fiscal_years[d.fiscal_years.length - 1]}` : "";
      scope.coverage.appendChild(coverageRow("Dense index (CIK)", d.cik_state, `${d.indexed_chunks} indexed chunks${years}`));
    }
    if (d.fy_state) {
      scope.coverage.appendChild(coverageRow(`Dense index (FY ${cov.fiscal_year})`, d.fy_state, d.fy_state === "present" ? `${d.fy_indexed_chunks} indexed chunks` : (d.note || (d.fy_state === "unverified" ? "not verified" : "no indexed chunks for this year"))));
    }
    scope.coverage.appendChild(coverageRow("XBRL submissions (CIK level)", cov.xbrl_submissions.state, "catalogue snapshot; says nothing about a year or concept"));
    scope.coverage.appendChild(coverageRow("XBRL facts (CIK level)", cov.xbrl_facts.state, "catalogue snapshot; says nothing about a year or concept"));
    scope.coverage.appendChild(coverageRow("Exact fact for this CIK, year and concept", "not checked", "checked only when you run the task"));
    scope.coverage.appendChild(el("p", { className: "wb-cov-note", text: d.basis || "Coverage is informational and does not show that a filing exists or that a question can be answered." }));
  }

  function candidateLabel(c) {
    return c.identified ? `${c.name} (CIK ${c.cik})` : `CIK ${c.cik}`;
  }

  function renderCandidates(data) {
    clearNode(scope.results);
    const n = data.candidates.length;
    const notes = (data.notices || []).join(" ");
    scope.searchStatus.textContent = `${n} candidate${n === 1 ? "" : "s"}. Suggestions only: choose one yourself. ${notes}`.trim();
    for (const c of data.candidates) {
      const li = el("li", { className: "wb-result" });
      if (c.identified) {
        const btn = el("button", { className: "wb-pick btn btn-secondary", text: candidateLabel(c), attrs: { type: "button", "data-cik": String(c.cik) } });
        btn.addEventListener("click", () => { pickCandidate(c); });
        li.appendChild(btn);
      } else {
        li.appendChild(el("span", { className: "wb-nameless", text: `CIK ${c.cik}: indexed metadata only. Registrant identity is not verified by this catalogue, and this CIK is not currently executable here (the task validator has no registrant record for it). Indexed chunks do not show that a filing exists or that a question can be answered.` }));
      }
      const meta = el("div", { className: "wb-meta" });
      if (c.provenance) meta.appendChild(el("p", { text: `${c.provenance.label}; snapshot ${c.provenance.snapshot_date}${c.provenance.observed_fy_range ? `; observed FY ${c.provenance.observed_fy_range[0]}\u2013${c.provenance.observed_fy_range[1]}` : ""}.` }));
      if (c.shared_name) meta.appendChild(el("p", { className: "wb-warn", text: `Shared name: the same registrant name is also used by CIK ${c.shared_with.join(", ")}${c.shared_with_total > c.shared_with.length ? ` and ${c.shared_with_total - c.shared_with.length} more` : ""}. Choose by CIK.` }));
      if (c.common_word_risk) meta.appendChild(el("p", { className: "wb-warn", text: "Short ordinary-word name: check it is the registrant you mean." }));
      for (const o of c.other_names || []) meta.appendChild(el("p", { text: `Also filed as ${o.name} (${o.type === "former_legal_name" ? "former name" : "name"}${o.observed_fy_range ? `, FY ${o.observed_fy_range[0]}\u2013${o.observed_fy_range[1]}` : ""}).` }));
      if (c.accepted_by_validator === false) meta.appendChild(el("p", { className: "wb-warn", text: "The task validator does not currently accept this CIK." }));
      li.appendChild(meta);
      scope.results.appendChild(li);
    }
  }

  async function runCatalogueSearch(q) {
    const mySeq = ++scope.searchSeq;
    if (q.trim().length < 2) { clearNode(scope.results); scope.searchStatus.textContent = q.trim() ? "Type at least 2 characters." : ""; return; }
    scope.searchStatus.textContent = "Searching\u2026";
    let data;
    try {
      data = await fetchJSON(`/workbench/catalogue/search?q=${encodeURIComponent(q.trim())}`);
    } catch {
      if (mySeq === scope.searchSeq) { clearNode(scope.results); scope.searchStatus.textContent = "Catalogue search is unavailable. Enter a CIK number manually; it is validated when you preview."; }
      return;
    }
    if (mySeq !== scope.searchSeq) return; // a newer search (or New Chat) replaced this one
    renderCandidates(data);
  }

  function currentCik() {
    const d = scopeDraft().task.company;
    return d && d.cik ? d.cik : null;
  }

  async function refreshCoverage() {
    const mySeq = ++scope.coverageSeq;
    const cik = currentCik();
    if (!scope.workbench || !cik) { renderCoverage(null); return; }
    const fy = scope.mode.value === "fiscal_year" && scope.year.value !== "" ? Number(scope.year.value) : null;
    let cov;
    try {
      cov = await fetchJSON(`/workbench/catalogue/coverage?cik=${cik}${fy !== null ? `&fy=${fy}` : ""}`);
    } catch {
      if (mySeq === scope.coverageSeq) renderCoverage(null);
      return;
    }
    if (mySeq !== scope.coverageSeq) return;
    const opt = scope.choice.selectedOptions && scope.choice.selectedOptions[0];
    renderCoverage(cov, opt && opt.value ? opt.textContent.replace(/ \(CIK \d+\)$/, "") : "");
  }

  function pickCandidate(c) {
    fillSelect(scope.choice, [c], (x) => x.cik, (x) => `${x.name} (CIK ${x.cik})`, "(choose a registrant)");
    scope.choice.value = String(c.cik);
    scope.company.value = "";
    invalidateConfirmation("Registrant chosen. Complete the other fields, then preview the scope.");
    setScopeState("editing");
    refreshCoverage();
  }

  /* New Chat: documented reset state = EVERYTHING back to its initial, unselected state. A late result from before the reset is ignored (counters below). */
  function resetScopeForNewChat() {
    scope.previewSeq += 1;
    scope.runSeq += 1;
    scope.coverageSeq += 1;
    scope.searchSeq += 1;
    scope.source = "";
    scope.digest = null;
    scope.planId = null;
    scope.readyKey = null;
    scope.running = false;
    scope.company.value = "";
    fillSelect(scope.choice, [], (x) => x.cik, (x) => x.name, "(none yet \u2013 preview to search)");
    scope.choice.value = "";
    for (const node of [scope.form, scope.mode, scope.kind, scope.tag]) node.value = "";
    scope.year.value = "";
    scope.topics.value = "";
    syncScopeFields();
    scope.original.textContent = scope.originalDefault;
    clearNode(scope.readback);
    scope.readback.textContent = scope.readbackDefault;
    if (scope.search) scope.search.value = "";
    if (scope.searchStatus) scope.searchStatus.textContent = "";
    clearNode(scope.results);
    renderCoverage(null);
    scope.run.disabled = true;
    setScopeState("empty");
    setScopeStatus("New chat: the original note, every field, the preview and the plan were cleared. Choose a company, form, period and task, then preview.");
  }

  async function previewScope({ applySuggestions = false } = {}) {
    const myKey = scopeKey();
    const mySeq = ++scope.previewSeq;
    scope.digest = null;
    scope.planId = null;
    scope.readyKey = null;
    scope.run.disabled = true;
    setScopeState("previewing");
    setScopeStatus("Previewing… (nothing is executed)");
    let data;
    let planId = null;
    try {
      const full = await fetchJSONFull("/query/prepare", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(scopeDraft()) });
      data = full.data;
      planId = full.headers.get("X-Plan-Id");
    } catch (err) {
      if (mySeq === scope.previewSeq) { setScopeStatus(messageForError(err)); setScopeState("error"); }
      return;
    }
    if (mySeq !== scope.previewSeq) return; // late or out-of-order response
    if (applySuggestions && data.suggestions) {
      const sg = data.suggestions;
      if (Array.isArray(sg.companies) && sg.companies.length > 0) {
        fillSelect(scope.choice, sg.companies, (c) => c.cik, (c) => `${c.name} (CIK ${c.cik})`, "(choose a registrant)");
        if (sg.companies.length === 1 && !scope.choice.value) scope.choice.value = String(sg.companies[0].cik);
      }
      if (sg.fiscal_year && !scope.mode.value) { scope.mode.value = "fiscal_year"; scope.year.value = String(sg.fiscal_year); }
      syncScopeFields();
      return previewScope(); // re-preview with the (editable) suggestions applied; still non-executing
    }
    if (data.choices) {
      // workbench: company candidates come only from what the user typed/chose, never from the original-question text
      if (Array.isArray(data.choices.companies) && data.choices.companies.length > 0 && (!scope.workbench || scope.company.value.trim() || scope.choice.value)) {
        fillSelect(scope.choice, data.choices.companies, (c) => c.cik, (c) => `${c.name} (CIK ${c.cik})`, "(choose a registrant)");
      }
      if (Array.isArray(data.choices.tags) && scope.tag.options.length <= 1) {
        fillSelect(scope.tag, data.choices.tags, (t) => t.tag, (t) => `${t.label || t.tag}`, "Choose a concept…");
      }
    }
    renderReadback(data);
    if (myKey !== scopeKey()) { setScopeStatus("The form changed while previewing. Preview again."); return; }
    let message = describePrepare(data);
    if (data.status === "ready") {
      scope.digest = data.confirmation_digest;
      scope.planId = planId; // null when the server does not enforce the request boundary
      scope.readyKey = myKey;
      scope.run.disabled = false;
      setScopeState("ready");
    } else {
      setScopeState("editing");
    }
    if (scope.workbench) refreshCoverage();
    // B7n: a flag about the ORIGINAL question is announced in the status line for ready plans too (not only in the readback list).
    if (Array.isArray(data.flags) && data.flags.length > 0) {
      message += ` Noticed about your original question: ${data.flags.map((f) => SCOPE_FLAG_TEXT[f] || f).join("; ")}.`;
    }
    // B7n: do NOT move focus. The status region is announced through its aria-live role; focus stays on the control the user used (Preview), so the
    // next forward Tab is the adjacent Run button. Run is described by the readback and the status (aria-describedby in index.html).
    setScopeStatus(message);
  }

  async function executeScoped() {
    if (scope.running) return;
    if (!scope.digest || scope.readyKey !== scopeKey()) {
      invalidateConfirmation("Preview the scope again before running.");
      return;
    }
    // Immutable snapshot taken at click time: nothing after an `await` reads the mutable form, the note or the plan state again.
    const body = { ...scopeDraft(), confirmation_digest: scope.digest };
    const sentPlanId = scope.planId;
    const sentSource = scope.source;
    const sentLabel = scope.readback.querySelector(".scope-plan") ? Array.from(scope.readback.querySelectorAll("dd")).map((d) => d.textContent).join(" · ") : "(preview)";
    const runId = ++scope.runSeq;
    scope.running = true;
    scope.run.disabled = true;
    // The server plan is single-use: consume the preview client-side too, so a finished run can only be repeated by a deliberate new Preview.
    scope.digest = null;
    scope.planId = null;
    scope.readyKey = null;
    setScopeState("executing");
    setScopeStatus("Running the scoped task\u2026");
    hideEmptyState();
    appendUserMessage(`Run scoped task: ${sentLabel}`);
    const placeholder = appendThinking();
    const myToken = conversationToken;
    const started = performance.now();
    try {
      const execHeaders = { "Content-Type": "application/json" };
      if (sentPlanId) execHeaders["X-Plan-Id"] = sentPlanId;
      const full = await fetchJSONFull("/query/execute", { method: "POST", headers: execHeaders, body: JSON.stringify(body) });
      if (myToken !== conversationToken || runId !== scope.runSeq) return; // New Chat happened: the result is discarded (a provider call already started is NOT cancelled)
      const data = full.data;
      let note = data.scope_statement || "";
      if (sentSource) note += `\nOriginal question (not answered by this result): ${sentSource}`;
      replaceWithAssistantMessage(placeholder, data, Math.round(performance.now() - started), note, { executionId: full.headers.get("X-Execution-Id") });
      setScopeState("result");
      setScopeStatus("Finished. Preview again to run another task.");
    } catch (err) {
      if (myToken !== conversationToken || runId !== scope.runSeq) return;
      replaceWithSystemMessage(placeholder, messageForError(err));
      setScopeState("error");
      setScopeStatus(messageForError(err));
    } finally {
      if (runId === scope.runSeq) scope.running = false;
      if (runId === scope.runSeq && scope.digest && scope.readyKey === scopeKey()) scope.run.disabled = false;
    }
  }

  async function handleScopedOriginal(question) {
    hideEmptyState();
    appendUserMessage(question);
    scope.source = question;
    scope.original.textContent = question;
    invalidateConfirmation();
    appendSystemMessage("Your original question is shown for reference and is not executed. Review and confirm the scoped task in the panel above.");
    await previewScope({ applySuggestions: !scope.workbench });
  }

  async function initScopedMode() {
    if (!scope.panel) return;
    let status;
    try {
      status = await fetchJSON("/status");
    } catch {
      return; // legacy / unreachable: leave the classic chat untouched
    }
    const contract = status && status.config ? status.config.query_contract : null;
    if (contract !== "confirmed_scope_v1" && contract !== "workbench_v1") return;
    scope.active = true;
    scope.workbench = contract === "workbench_v1";
    scope.originalDefault = scope.original.textContent;
    scope.readbackDefault = scope.readback.textContent;
    scope.panel.hidden = false;
    setScopeState("empty");
    if (scope.workbench) {
      $$(".wb-only").forEach((n) => { if (n.id !== "wb-coverage") n.hidden = false; });
      let searchTimer = null;
      scope.search.addEventListener("input", () => { clearTimeout(searchTimer); searchTimer = setTimeout(() => runCatalogueSearch(scope.search.value), 200); });
      scope.search.addEventListener("keydown", (event) => {
        if (event.key === "Enter") { event.preventDefault(); clearTimeout(searchTimer); runCatalogueSearch(scope.search.value); }
      });
      let covTimer = null;
      const soon = () => { clearTimeout(covTimer); covTimer = setTimeout(refreshCoverage, 250); };
      scope.year.addEventListener("input", soon);
      scope.mode.addEventListener("change", soon);
      scope.company.addEventListener("input", soon);
    }
    textarea.placeholder = "Optional: type an original question to get suggestions (it is never executed)…";
    textarea.removeAttribute("required");
    const hint = $("#chat-hint");
    if (hint) hint.textContent = "Original question is for reference only · confirm the scoped task above to run it";
    syncScopeFields();
    for (const node of [scope.company, scope.year, scope.topics]) node.addEventListener("input", () => invalidateConfirmation("Edited. Preview the scope again."));
    scope.company.addEventListener("input", () => { scope.choice.value = ""; });
    for (const node of [scope.choice, scope.mode, scope.kind, scope.tag, scope.form]) {
      node.addEventListener("change", () => { syncScopeFields(); invalidateConfirmation("Edited. Preview the scope again."); });
    }
    scope.preview.addEventListener("click", () => { previewScope(); });
    scope.run.addEventListener("click", () => { executeScoped(); });
    previewScope(); // loads the concept list and shows the empty-plan guidance; non-executing
  }

  async function handleSubmit(question) {
    if (scope.active) {
      await handleScopedOriginal(question);
      return;
    }
    hideEmptyState();
    appendUserMessage(question);
    const placeholder = appendThinking();
    const myToken = conversationToken;
    const started = performance.now();

    try {
      const data = await sendQuery(question);
      if (myToken !== conversationToken) return; // a New Chat happened meanwhile
      const elapsedMs = Math.round(performance.now() - started);
      replaceWithAssistantMessage(placeholder, data, elapsedMs);
    } catch (err) {
      if (myToken !== conversationToken) return;
      replaceWithSystemMessage(placeholder, messageForError(err));
    }
  }

  textarea.addEventListener("input", () => {
    autosizeTextarea(textarea);
    updateCharCount();
    if (scope.active && textarea.value.trim() !== scope.source) invalidateConfirmation("The original question text changed. Preview the scope again.");
  });

  textarea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  $$(".suggestion-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      textarea.value = chip.dataset.prompt || chip.textContent;
      autosizeTextarea(textarea);
      updateCharCount();
      textarea.focus();
    });
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (inFlight) return;
    const question = textarea.value.trim();
    if (!question) {
      textarea.focus();
      return;
    }

    inFlight = true;
    sendBtn.disabled = true;
    textarea.value = "";
    autosizeTextarea(textarea);
    updateCharCount();

    try {
      await handleSubmit(question);
    } finally {
      inFlight = false;
      sendBtn.disabled = false;
      // B7u4a: this runs AFTER an await (the preview chain). Return focus to the chat box only if focus is nowhere in particular or already on the composer; never pull it
      // away from a control the user has since moved to (that made typing/arrow keys land in the chat box and the scoped form never complete).
      if (!document.activeElement || document.activeElement === document.body || document.activeElement === textarea || document.activeElement === sendBtn) textarea.focus();
    }
  });

  initScopedMode();

  if (newChatBtn) {
    newChatBtn.addEventListener("click", () => {
      conversationToken += 1;
      if (scope.active) resetScopeForNewChat();
      $$(".chat-msg", messagesEl).forEach((n) => n.remove());
      if (emptyState) emptyState.hidden = false;
      textarea.value = "";
      autosizeTextarea(textarea);
      updateCharCount();
      textarea.focus();
    });
  }
}

/* --------------------------------------------------------- data cards --- */

function renderMetricCards(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(items)) return;
  container.textContent = "";
  for (const item of items) {
    const card = el("div", { className: "card" });
    if (item.status_type) {
      card.appendChild(el("span", { className: `status-type status-type-${item.status_type}`, text: labelForStatusType(item.status_type) }));
    }
    card.appendChild(el("p", { className: "card-label", text: item.label }));
    card.appendChild(el("p", { className: "card-value", text: formatValue(item) }));
    if (item.context) card.appendChild(el("p", { className: "card-context", text: item.context }));
    if (item.source_path) {
      card.appendChild(el("span", {
        className: "card-source",
        text: `Source: ${item.source_path}${item.source_key ? ` → ${item.source_key}` : ""}`,
      }));
    }
    container.appendChild(card);
  }
}

function formatValue(item) {
  if (item.value === null || item.value === undefined) return "—";
  return item.unit ? `${item.value} ${item.unit}` : String(item.value);
}

function labelForStatusType(type) {
  return {
    frozen: "Frozen result",
    "current-build": "Current build",
    "live-runtime": "Live runtime",
    roadmap: "Roadmap",
  }[type] || type;
}

/* ------------------------------------------------------------ bar charts */

function buildBarChart({ rows, winnerLabel, unit }) {
  const wrap = el("div");
  const max = Math.max(...rows.map((r) => Number(r.value) || 0), 1);
  const chart = el("div", { className: "bar-chart", attrs: { role: "img", "aria-label": `Bar chart comparing ${rows.map((r) => r.label).join(", ")}` } });
  for (const row of rows) {
    const isWinner = winnerLabel && row.label === winnerLabel;
    const rowEl = el("div", { className: `bar-row${isWinner ? " is-winner" : ""}` });
    rowEl.appendChild(el("span", { className: "bar-row-label", text: row.label }));
    const track = el("div", { className: "bar-track" });
    const pct = Math.max(2, Math.round(((Number(row.value) || 0) / max) * 100));
    const fill = el("div", { className: "bar-fill" });
    fill.style.width = `${pct}%`;
    track.appendChild(fill);
    rowEl.appendChild(track);
    rowEl.appendChild(el("span", { className: "bar-row-value", text: `${row.value}${unit ? ` ${unit}` : ""}` }));
    chart.appendChild(rowEl);
  }
  wrap.appendChild(chart);

  // Accessible fallback: a visible data table alongside the visual bars,
  // per standard chart-accessibility guidance (never encode meaning by
  // color/bar-length alone).
  const tableWrap = el("div", { className: "table-scroll" });
  const table = el("table", { className: "data-table" });
  const thead = el("thead");
  const headRow = el("tr");
  headRow.appendChild(el("th", { text: "Candidate" }));
  headRow.appendChild(el("th", { text: unit ? `Value (${unit})` : "Value" }));
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = el("tbody");
  for (const row of rows) {
    const tr = el("tr");
    if (winnerLabel && row.label === winnerLabel) tr.classList.add("is-winner");
    tr.appendChild(el("td", { text: row.label }));
    tr.appendChild(el("td", { text: String(row.value) }));
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  tableWrap.appendChild(table);
  wrap.appendChild(tableWrap);
  return wrap;
}

/* --------------------------------------------------------- experiments */

const OUTCOME_LABEL = {
  selected: "Selected",
  rejected: "Evaluated — not selected",
  evaluated: "Evaluated",
};

function renderExperiments(containerId, experiments) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(experiments)) return;
  container.textContent = "";
  for (const exp of experiments) {
    const card = el("div", { className: "card", attrs: { style: "margin-bottom:var(--space-5);" } });
    if (exp.status_type) {
      card.appendChild(el("span", { className: `status-type status-type-${exp.status_type}`, text: labelForStatusType(exp.status_type) }));
    }
    card.appendChild(el("h3", { text: exp.title, attrs: { style: "margin:0 0 var(--space-2);font-size:1.05rem;" } }));
    if (exp.outcome) {
      const badgeClass = exp.outcome === "rejected" ? "badge-rejected" : "badge-answered";
      card.appendChild(el("span", { className: `badge ${badgeClass}`, text: OUTCOME_LABEL[exp.outcome] || exp.outcome }));
    }
    card.appendChild(el("p", { text: exp.summary, attrs: { style: "margin:var(--space-3) 0;color:var(--color-muted-foreground);" } }));
    if (Array.isArray(exp.candidates) && exp.candidates.length > 0) {
      card.appendChild(buildBarChart({ rows: exp.candidates, winnerLabel: exp.winnerLabel, unit: exp.unit }));
    }
    if (exp.detail) {
      card.appendChild(el("p", { text: exp.detail, attrs: { style: "font-size:0.88rem;" } }));
    }
    if (exp.source_path) {
      card.appendChild(el("span", { className: "card-source", text: `Source: ${exp.source_path}${exp.source_key ? ` → ${exp.source_key}` : ""}` }));
    }
    container.appendChild(card);
  }
}

/* ------------------------------------------------------------- timeline */

function renderTimeline(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(items)) return;
  container.textContent = "";
  for (const item of items) {
    const li = el("div", { className: "timeline-item", attrs: { "data-status": item.status } });
    li.appendChild(el("p", { className: "timeline-title", text: item.title }));
    li.appendChild(el("p", { className: "timeline-desc", text: item.description }));
    container.appendChild(li);
  }
}

/* -------------------------------------------------------- roadmap cols */

function renderRoadmapColumn(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(items)) return;
  container.textContent = "";
  for (const item of items) {
    container.appendChild(el("li", { text: item }));
  }
}

/* --------------------------------------------------------- comparisons --- */

function comparisonTable(headers, rows) {
  const wrap = el("div", { className: "table-scroll" });
  const table = el("table", { className: "comparison-table" });
  const thead = el("thead");
  const headRow = el("tr");
  headers.forEach((header) => headRow.appendChild(el("th", { text: header })));
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = el("tbody");
  rows.forEach((row) => {
    const tr = el("tr");
    row.forEach((cell) => {
      const td = el("td");
      if (cell && typeof cell === "object") {
        if (cell.strong) td.appendChild(el("strong", { text: cell.text }));
        else td.textContent = cell.text || "";
        if (cell.sub) td.appendChild(el("span", { className: "comparison-cell-sub", text: cell.sub }));
        if (cell.source) td.appendChild(el("span", { className: "comparison-source", text: cell.source }));
      } else td.textContent = String(cell ?? "");
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.appendChild(table);
  return wrap;
}

function renderComparisonSummary(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(items)) return;
  container.textContent = "";
  items.forEach((item) => {
    const card = el("div", { className: "comparison-summary-card" });
    card.appendChild(el("strong", { text: item.value }));
    card.appendChild(el("span", { text: item.label }));
    if (item.context) card.appendChild(el("small", { text: item.context }));
    container.appendChild(card);
  });
}

function renderComparisonBars(containerId, rows, { valueKey = "value", displayKey = null, winner = null } = {}) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(rows)) return;
  container.textContent = "";
  const max = Math.max(...rows.map((row) => Number(row[valueKey]) || 0), 1);
  rows.forEach((row) => {
    const line = el("div", { className: `comparison-bar-row${winner && (row.name || row.label) === winner ? " is-selected" : ""}` });
    const label = el("div", { className: "comparison-bar-label" });
    label.appendChild(el("strong", { text: row.name || row.label }));
    if (row.role || row.result || row.detail || row.decision) label.appendChild(el("span", { text: row.role || row.result || row.detail || row.decision }));
    const track = el("div", { className: "comparison-bar-track" });
    const fill = el("div", { className: "comparison-bar-fill" });
    fill.style.width = `${Math.max(0, Math.min(100, ((Number(row[valueKey]) || 0) / max) * 100))}%`;
    track.appendChild(fill);
    line.appendChild(label);
    line.appendChild(track);
    line.appendChild(el("strong", { className: "comparison-bar-value", text: displayKey ? row[displayKey] : String(row[valueKey]) }));
    container.appendChild(line);
  });
}

function renderComparison() {
  const data = PROJECT_DATA.comparison;
  if (!data) return;

  const flow = $("#comparison-architecture-flow");
  if (flow) {
    flow.textContent = "";
    data.architecture.flow.forEach((step, index) => {
      const item = el("div", { className: "comparison-flow-step" });
      item.appendChild(el("span", { className: "comparison-flow-number", text: String(index + 1).padStart(2, "0") }));
      item.appendChild(el("strong", { text: step.label }));
      item.appendChild(el("span", { text: step.detail }));
      flow.appendChild(item);
    });
  }
  const architectureTable = $("#comparison-architecture-table");
  if (architectureTable) {
    architectureTable.textContent = "";
    architectureTable.appendChild(comparisonTable(
      ["Layer", "What it does", "Why it exists", "Source"],
      data.architecture.rows.map((row) => [{ text: row.name, strong: true }, row.what, row.why, { text: row.source, source: "repository artifact" }]),
    ));
  }

  renderComparisonSummary("comparison-model-summary", data.models.summary);
  renderComparisonBars("comparison-model-chart", data.models.rows, { displayKey: "display", winner: "Bonsai 2 4B" });
  const modelTable = $("#comparison-model-table");
  if (modelTable) {
    modelTable.textContent = "";
    modelTable.appendChild(comparisonTable(
      ["Model", "Ollama tag", "Answerable", "Safe refusals", "Median", "File", "Decision"],
      data.models.rows.map((row) => [{ text: row.name, strong: row.name === "Bonsai 2 4B" }, row.tag, row.answerable, row.safety, row.median, row.size, row.decision]),
    ));
    modelTable.appendChild(el("p", { className: "comparison-source-note", text: `Source: ${data.models.source} -> final selection` }));
  }

  renderComparisonSummary("comparison-engine-summary", data.engines.summary);
  renderComparisonBars("comparison-engine-chart", data.engines.rows.filter((row) => Number.isFinite(row.value)), { displayKey: "display", winner: "llama.cpp direct" });
  const engineTable = $("#comparison-engine-table");
  if (engineTable) {
    engineTable.textContent = "";
    engineTable.appendChild(comparisonTable(
      ["Engine", "One user", "Four concurrent", "Warm response", "Model / memory", "Decision"],
      data.engines.rows.map((row) => [{ text: row.name, strong: row.name === "Ollama", sub: row.detail }, row.one, row.four, row.first, row.memory, row.decision]),
    ));
    engineTable.appendChild(el("p", { className: "comparison-source-note", text: "Source: results/engine_comparison_2026-12-27.json; same Qwen3.5 4B family, engine-native formats, and separate one-user/four-request measurements." }));
  }

  renderComparisonSummary("comparison-rust-summary", data.rustPort.summary);
  const rustTable = $("#comparison-rust-table");
  if (rustTable) {
    rustTable.textContent = "";
    rustTable.appendChild(comparisonTable(
      ["Dimension", "Result", "Meaning", "Source"],
      data.rustPort.rows.map((row) => [row.name, row.result, row.note, row.source]),
    ));
  }

  renderComparisonSummary("comparison-result-summary", data.results.summary);
  const resultBars = $("#comparison-result-bars");
  if (resultBars) {
    resultBars.textContent = "";
    data.results.bars.forEach((row) => {
      const item = el("div", { className: "comparison-result-row" });
      const top = el("div", { className: "comparison-result-top" });
      top.appendChild(el("strong", { text: row.label }));
      top.appendChild(el("strong", { text: row.display }));
      const track = el("div", { className: "comparison-bar-track" });
      const fill = el("div", { className: `comparison-bar-fill${row.value === 0 ? " is-zero" : ""}` });
      fill.style.width = `${Math.max(row.value === 0 ? 2 : 0, Math.min(100, row.value))}%`;
      track.appendChild(fill);
      item.appendChild(top);
      item.appendChild(track);
      item.appendChild(el("span", { className: "comparison-cell-sub", text: `${row.detail} · ${row.source}` }));
      resultBars.appendChild(item);
    });
  }
  const resultTable = $("#comparison-result-table");
  if (resultTable) {
    resultTable.textContent = "";
    resultTable.appendChild(comparisonTable(
      ["Check", "Result", "Scope", "Source"],
      data.results.rows.map((row) => [{ text: row.name, strong: true }, row.result, row.note, { text: row.source, source: "repository artifact" }]),
    ));
  }

  const builtWith = $("#comparison-built-with");
  if (builtWith) {
    builtWith.textContent = "";
    data.built.with.forEach((item) => {
      const card = el("div", { className: "comparison-built-item" });
      card.appendChild(el("strong", { text: item.name }));
      card.appendChild(el("span", { text: item.detail }));
      builtWith.appendChild(card);
    });
  }
  const decisions = $("#comparison-decisions");
  if (decisions) {
    decisions.textContent = "";
    decisions.appendChild(comparisonTable(
      ["Decision", "Why", "Record"],
      data.built.decisions.map((row) => [{ text: row.decision, strong: true }, row.why, { text: row.record, source: "committed artifact" }]),
    ));
  }
  const roadmap = $("#comparison-roadmap");
  if (roadmap && PROJECT_DATA.roadmap) {
    roadmap.textContent = "";
    [["Complete", PROJECT_DATA.roadmap.completed, "complete"], ["In progress", PROJECT_DATA.roadmap.inProgress, "progress"], ["Deferred", PROJECT_DATA.roadmap.deferred, "deferred"]].forEach(([label, items, status]) => {
      const column = el("div", { className: "comparison-roadmap-column" });
      column.appendChild(el("h4", { text: label }));
      const list = el("ul");
      items.slice(0, 5).forEach((item) => {
        const li = el("li");
        li.appendChild(el("span", { className: `comparison-roadmap-dot ${status}` }));
        li.appendChild(document.createTextNode(item));
        list.appendChild(li);
      });
      column.appendChild(list);
      roadmap.appendChild(column);
    });
  }
}

function initComparisonTabs() {
  const tabs = $$("[data-comparison-tab]");
  const panels = $$(".comparison-panel");
  if (!tabs.length || !panels.length) return;
  tabs.forEach((tab) => {
    tab.id = `comparison-tab-${tab.dataset.comparisonTab}`;
    tab.addEventListener("click", () => {
      const selected = tab.dataset.comparisonTab;
      tabs.forEach((item) => {
        const active = item === tab;
        item.classList.toggle("is-active", active);
        item.setAttribute("aria-selected", String(active));
        item.tabIndex = active ? 0 : -1;
      });
      panels.forEach((panel) => { panel.hidden = panel.id !== `comparison-${selected}`; });
    });
    tab.addEventListener("keydown", (event) => {
      const index = tabs.indexOf(tab);
      const next = event.key === "ArrowRight" ? (index + 1) % tabs.length : event.key === "ArrowLeft" ? (index - 1 + tabs.length) % tabs.length : null;
      if (next === null) return;
      event.preventDefault();
      tabs[next].focus();
      tabs[next].click();
    });
  });
}

/* ---------------------------------------------------------- guardrails */

function renderGuardrails(containerId, items) {
  const container = document.getElementById(containerId);
  if (!container || !Array.isArray(items)) return;
  container.textContent = "";
  for (const item of items) {
    const card = el("div", { className: "card guardrail-card" });
    card.appendChild(el("h3", { text: item.name }));
    card.appendChild(el("p", { text: item.description }));
    if (item.testCount) {
      card.appendChild(el("p", { className: "test-count", text: `${item.testCount} tests` }));
    }
    if (item.source_path) {
      card.appendChild(el("span", { className: "card-source", text: `Source: ${item.source_path}` }));
    }
    container.appendChild(card);
  }
}

/* ------------------------------------------ deep architecture (4.12a) */

function prefersReducedMotion() {
  try {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  } catch {
    return false;
  }
}

let archTipCounter = 0;

function buildFlowStepBox(step) {
  const hasDetail = !!step.detail;
  const hasTooltip = !!step.tooltip;
  const attrs = { "data-status": step.status || "live" };
  if (hasDetail) attrs.type = "button";
  let tooltipId = null;
  if (hasTooltip) {
    tooltipId = `arch-tip-${archTipCounter++}`;
    attrs["aria-describedby"] = tooltipId;
  }
  const box = el(hasDetail ? "button" : "div", {
    className: `flow-step${hasDetail ? " is-clickable" : ""}${hasTooltip ? " has-tip" : ""}`,
    attrs,
  });

  const labelRow = el("span", { className: "flow-step-label" });
  labelRow.appendChild(el("span", {
    className: "arch-status-dot",
    attrs: { "data-status": step.status || "live", "aria-hidden": "true" },
  }));
  labelRow.appendChild(document.createTextNode(step.label));
  box.appendChild(labelRow);

  if (step.sublabel) {
    box.appendChild(el("span", { className: "flow-step-sublabel", text: step.sublabel }));
  }
  if (hasTooltip) {
    box.appendChild(el("span", {
      className: "tip-bubble",
      text: step.tooltip,
      attrs: { role: "tooltip", id: tooltipId },
    }));
  }
  if (hasDetail) {
    box.addEventListener("click", () => showArchDetail(step));
  }
  return box;
}

function renderFlowSteps(steps) {
  const flow = el("div", { className: "flow" });
  steps.forEach((step, i) => {
    if (i > 0) {
      flow.appendChild(el("div", { className: "flow-connector", attrs: { "aria-hidden": "true" } }));
    }
    if (step.branch) {
      const branchWrap = el("div", { className: "flow-branches" });
      for (const branchStep of step.branch) branchWrap.appendChild(buildFlowStepBox(branchStep));
      flow.appendChild(branchWrap);
    } else {
      flow.appendChild(buildFlowStepBox(step));
    }
  });
  return flow;
}

function renderDeepArchTabContent(panel, tab) {
  for (const flow of tab.flows) {
    const block = el("div", { className: "arch-flow-block" });
    block.appendChild(el("h3", { className: "arch-flow-title", text: flow.title }));
    if (flow.note) {
      block.appendChild(el("p", { className: "arch-flow-note", text: flow.note }));
    }
    if (Array.isArray(flow.steps)) {
      block.appendChild(renderFlowSteps(flow.steps));
    }
    if (Array.isArray(flow.multi)) {
      const grid = el("div", { className: "arch-multi-grid" });
      for (const col of flow.multi) {
        const colEl = el("div", { className: "arch-multi-col" });
        colEl.appendChild(el("h4", { text: col.label }));
        colEl.appendChild(renderFlowSteps(col.steps));
        grid.appendChild(colEl);
      }
      block.appendChild(grid);
    }
    panel.appendChild(block);
  }
}

function showArchDetail(step) {
  const panel = $("#arch-detail-panel");
  const title = $("#arch-detail-title");
  const body = $("#arch-detail-body");
  if (!panel || !title || !body || !step.detail) return;

  title.textContent = step.label;
  body.textContent = "";
  const fields = [
    ["purpose", "Purpose"], ["input", "Input"], ["output", "Output"],
    ["implementation", "Implementation"], ["evidence", "Evidence"], ["status", "Current status"],
  ];
  for (const [key, fieldLabel] of fields) {
    const value = step.detail[key];
    if (!value) continue;
    body.appendChild(el("dt", { text: fieldLabel }));
    body.appendChild(el("dd", { text: value }));
  }
  panel.hidden = false;
  panel.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "nearest" });
  $("#arch-detail-close")?.focus();
}

function initDeepArchitecture() {
  const data = PROJECT_DATA.deepArchitecture;
  const tablist = $("#deep-arch-tablist");
  const panelsContainer = $("#deep-arch-tabpanels");
  if (!data || !tablist || !panelsContainer) return;

  function activateTab(id) {
    $$('[role="tab"]', tablist).forEach((b) => {
      const isActive = b.id === `tab-btn-${id}`;
      b.setAttribute("aria-selected", String(isActive));
      b.tabIndex = isActive ? 0 : -1;
    });
    $$('[role="tabpanel"]', panelsContainer).forEach((p) => {
      p.hidden = p.id !== `tab-panel-${id}`;
    });
    // The detail panel is a single shared node below the tabs - switching
    // tabs must close it, otherwise it keeps showing a box's detail from
    // whichever tab was active when it was opened.
    const detailPanel = $("#arch-detail-panel");
    if (detailPanel) detailPanel.hidden = true;
  }

  data.tabs.forEach((tab, i) => {
    const btn = el("button", {
      className: "tab-btn", text: tab.label,
      attrs: {
        role: "tab", id: `tab-btn-${tab.id}`, "aria-controls": `tab-panel-${tab.id}`,
        "aria-selected": i === 0 ? "true" : "false", tabindex: i === 0 ? "0" : "-1", type: "button",
      },
    });
    btn.addEventListener("click", () => activateTab(tab.id));
    tablist.appendChild(btn);

    const panel = el("div", {
      className: "tab-panel",
      attrs: { role: "tabpanel", id: `tab-panel-${tab.id}`, "aria-labelledby": `tab-btn-${tab.id}` },
    });
    if (i !== 0) panel.hidden = true;
    renderDeepArchTabContent(panel, tab);
    panelsContainer.appendChild(panel);
  });

  tablist.addEventListener("keydown", (event) => {
    const tabs = $$('[role="tab"]', tablist);
    const currentIndex = tabs.indexOf(document.activeElement);
    if (currentIndex === -1) return;
    let nextIndex = null;
    if (event.key === "ArrowRight") nextIndex = (currentIndex + 1) % tabs.length;
    else if (event.key === "ArrowLeft") nextIndex = (currentIndex - 1 + tabs.length) % tabs.length;
    else if (event.key === "Home") nextIndex = 0;
    else if (event.key === "End") nextIndex = tabs.length - 1;
    if (nextIndex !== null) {
      event.preventDefault();
      tabs[nextIndex].focus();
      activateTab(tabs[nextIndex].id.replace("tab-btn-", ""));
    }
  });

  const closeBtn = $("#arch-detail-close");
  if (closeBtn) {
    closeBtn.addEventListener("click", () => {
      const panel = $("#arch-detail-panel");
      if (panel) panel.hidden = true;
    });
  }
}

/* ------------------------------------------------------------- router -- */

const VIEW_FOR_PATH = {
  "/": "chat",
  "/comparison": "comparison",
  "/architecture": "architecture",
  "/experiments": "experiments",
  "/data": "data",
  "/evaluation": "evaluation",
  "/roadmap": "roadmap",
};

const TITLE_FOR_VIEW = {
  chat: "Chat",
  comparison: "Comparisons",
  architecture: "Architecture",
  experiments: "Experiments",
  data: "Data",
  evaluation: "Evaluation",
  roadmap: "Roadmap",
};

function routeFromPath(pathname) {
  return VIEW_FOR_PATH[pathname] || "chat";
}

function showView(viewName) {
  $$(".view").forEach((v) => { v.hidden = v.dataset.view !== viewName; });
  $$(".sidebar-nav a[data-view]").forEach((a) => {
    a.classList.toggle("is-active", a.dataset.view === viewName);
  });
  const titleEl = $("#topbar-title");
  if (titleEl) titleEl.textContent = TITLE_FOR_VIEW[viewName] || "";
  document.title = viewName === "chat"
    ? "SEC RAG — Chat"
    : `SEC RAG — ${TITLE_FOR_VIEW[viewName]}`;
}

function initRouter() {
  function navigate(pathname, { push = true } = {}) {
    const view = routeFromPath(pathname);
    if (push && location.pathname !== pathname) {
      history.pushState({ pathname }, "", pathname);
    }
    showView(view);
    closeSidebarDrawer();
  }

  document.addEventListener("click", (event) => {
    const link = event.target.closest("a[data-route]");
    if (!link) return;
    if (event.defaultPrevented || event.button !== 0) return;
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    navigate(link.getAttribute("href"));
  });

  window.addEventListener("popstate", () => {
    showView(routeFromPath(location.pathname));
  });

  showView(routeFromPath(location.pathname));
}

/* -------------------------------------------------------- mobile drawer */

function closeSidebarDrawer() {
  const sidebar = $("#sidebar");
  const backdrop = $("#sidebar-backdrop");
  const openBtn = $("#sidebar-open-btn");
  if (sidebar) sidebar.classList.remove("is-open");
  if (backdrop) backdrop.hidden = true;
  if (openBtn) openBtn.setAttribute("aria-expanded", "false");
}

function openSidebarDrawer() {
  const sidebar = $("#sidebar");
  const backdrop = $("#sidebar-backdrop");
  const openBtn = $("#sidebar-open-btn");
  if (sidebar) sidebar.classList.add("is-open");
  if (backdrop) backdrop.hidden = false;
  if (openBtn) openBtn.setAttribute("aria-expanded", "true");
}

function initSidebarDrawer() {
  const openBtn = $("#sidebar-open-btn");
  const backdrop = $("#sidebar-backdrop");
  if (openBtn) {
    openBtn.addEventListener("click", () => {
      const sidebar = $("#sidebar");
      if (sidebar && sidebar.classList.contains("is-open")) closeSidebarDrawer();
      else openSidebarDrawer();
    });
  }
  if (backdrop) {
    backdrop.addEventListener("click", closeSidebarDrawer);
  }
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") closeSidebarDrawer();
  });
}

async function initWorkbenchDashboards() {
  const coverageRefresh = $("#coverage-refresh");
  const loadCoverage = async () => {
    const note = $("#coverage-note");
    try {
      const data = await fetchJSON("/dashboard/coverage");
      const inventory = data.inventory || {};
      renderMetricStrip("#coverage-metrics", [
        { value: inventory.companies, label: "companies observed" },
        { value: inventory.observed_pairs, label: "company/year pairs" },
        { value: inventory.observed_chunks, label: "indexed chunks" },
        { value: inventory.min_fiscal_year && inventory.max_fiscal_year ? `${inventory.min_fiscal_year}–${inventory.max_fiscal_year}` : "—", label: "fiscal-year span" },
      ]);
      const freshness = data.freshness || {};
      if (note) note.textContent = `${inventory.note || "Coverage is an observed index inventory."} Freshness: ${freshness.state || "unverified"}. Index identity: ${(inventory.index_identity_hash || "unavailable").slice(0, 16)}…`;
    } catch { if (note) note.textContent = "Coverage inventory is unavailable in this deployment."; }
  };
  if (coverageRefresh) coverageRefresh.addEventListener("click", loadCoverage);
  if ($("#coverage-dashboard")) loadCoverage();

  const compareButton = $("#sec-compare-run");
  const compareResult = $("#sec-compare-result");
  if (compareButton) compareButton.addEventListener("click", async () => {
    compareButton.disabled = true;
    if (compareResult) compareResult.textContent = "Looking up exact XBRL tuples…";
    try {
      const ciks = $("#sec-compare-ciks").value.split(",").map((value) => Number(value.trim())).filter(Number.isInteger);
      const years = $("#sec-compare-years").value.split(",").map((value) => Number(value.trim())).filter(Number.isInteger);
      const concept = $("#sec-compare-concept").value.trim();
      const data = await fetchJSON("/dashboard/compare", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ ciks, years, concept }) });
      if (!compareResult) return;
      compareResult.textContent = "";
      compareResult.appendChild(el("p", { className: "dashboard-note", text: data.note || data.error || "" }));
      if (Array.isArray(data.points) && data.points.length > 0) {
        const tableTarget = el("div");
        compareResult.appendChild(tableTarget);
        renderDashboardTable(tableTarget, ["Company", "CIK", "Fiscal year", "Value", "Unit", "Citation"], data.points.map((point) => [point.company, point.cik, point.fiscal_year, point.value, point.unit, point.citation]));
      } else if (data.status === "ok") {
        compareResult.appendChild(el("p", { className: "dashboard-note", text: "No approved exact facts matched those inputs. Nothing was estimated." }));
      }
    } catch { if (compareResult) compareResult.textContent = "The SEC comparison endpoint is unavailable."; }
    finally { compareButton.disabled = false; }
  });

  const lab = $("#evaluation-lab");
  if (lab) {
    try {
      const data = await fetchJSON("/dashboard/evaluation");
      const modelSelect = $("#evaluation-model");
      const engineSelect = $("#evaluation-engine");
      (data.models || []).forEach((model) => modelSelect.appendChild(el("option", { text: model.name, attrs: { value: model.name } })));
      (data.engines || []).forEach((engine) => engineSelect.appendChild(el("option", { text: engine.engine, attrs: { value: engine.engine } })));
      const run = () => {
        const model = (data.models || []).find((item) => item.name === modelSelect.value);
        const engine = (data.engines || []).find((item) => item.engine === engineSelect.value);
        const target = $("#evaluation-result");
        if (!target) return;
        target.textContent = "";
        renderDashboardTable(target, ["Dimension", "Measured result", "Interpretation"], [
          ["Model accuracy", model ? `${model.passed}/${model.total}` : "—", model ? model.decision : "Choose a model"],
          ["Answerable questions", model ? `${model.answerable_passed}/${model.answerable_total}` : "—", "Correctness on questions expected to be answered"],
          ["Safe refusals", model ? `${model.safe_refusals_passed}/${model.safe_refusals_total}` : "—", "Guard behavior on refusal controls"],
          ["Median latency", model ? `${model.median_seconds} s` : "—", "Measured fixed-slice median"],
          ["Engine throughput", engine && engine.single_user ? `${engine.single_user.median_tokens_per_second} tok/s` : "—", engine ? engine.decision : "Choose an engine"],
          ["Four-request throughput", engine && engine.four_concurrent ? `${engine.four_concurrent.aggregate_tokens_per_second} tok/s` : "—", "Aggregate concurrency result"],
        ]);
        target.appendChild(el("p", { className: "dashboard-note", text: data.note || "" }));
      };
      $("#evaluation-run").addEventListener("click", run);
      run();
    } catch {
      const target = $("#evaluation-result");
      if (target) target.textContent = "Evaluation artifacts are unavailable.";
    }
  }

  if ($("#cost-dashboard") || $("#security-dashboard")) {
    try {
      const overview = await fetchJSON("/dashboard/overview");
      const cost = overview.cost || {};
      renderMetricStrip("#cost-metrics", [
        { value: cost.provider, label: "provider" },
        { value: cost.model, label: "model" },
        { value: cost.pricing_configured && cost.estimated_usd_per_query !== null ? `$${Number(cost.estimated_usd_per_query).toFixed(4)}` : "Not priced", label: "estimated/query" },
      ]);
      const costNote = $("#cost-note");
      if (costNote) costNote.textContent = cost.note || "";
      const telemetry = (overview.security || {}).telemetry || {};
      renderMetricStrip("#security-metrics", [
        { value: telemetry.scans ?? "—", label: "retrieval scans" },
        { value: telemetry.blocked_candidates ?? "—", label: "blocked candidates" },
        { value: telemetry.suspicious_candidates ?? "—", label: "suspicious candidates" },
        { value: telemetry.poison_signal_count ?? "—", label: "poison signals" },
      ]);
      const securityNote = $("#security-note");
      if (securityNote) securityNote.textContent = `Mode: ${(overview.security || {}).mode || "unavailable"}. Raw queries and evidence text are intentionally excluded from telemetry.`;
    } catch {
      const note = $("#cost-note");
      if (note) note.textContent = "Runtime dashboard is unavailable.";
    }
  }
}

/* ---------------------------------------------------------------- init */

function renderStaticFooterLinks() {
  if (!PROJECT_DATA.meta || !PROJECT_DATA.meta.github_url) return;
  $$(".view-footer-github-link, #sidebar-github-link").forEach((link) => {
    link.href = PROJECT_DATA.meta.github_url;
    link.hidden = false;
  });
}

function init() {
  initTheme();
  initRouter();
  initSidebarDrawer();
  initChat();
  refreshLiveStatus();
  setInterval(refreshLiveStatus, 30000);

  renderMetricCards("dataset-cards", PROJECT_DATA.datasets);
  renderMetricCards("build-stage-cards", PROJECT_DATA.buildStages);
  renderMetricCards("gap-cards-runtime", PROJECT_DATA.integrationGap && PROJECT_DATA.integrationGap.liveRuntime);
  renderMetricCards("gap-cards-artifact", PROJECT_DATA.integrationGap && PROJECT_DATA.integrationGap.productionArtifact);
  renderMetricCards("evaluation-cards", PROJECT_DATA.evaluation);

  renderExperiments("experiments-container", PROJECT_DATA.experiments);

  initDeepArchitecture();

  renderGuardrails("guardrail-cards", PROJECT_DATA.guardrails);
  renderTimeline("project-timeline", PROJECT_DATA.timeline);

  if (PROJECT_DATA.roadmap) {
    renderRoadmapColumn("roadmap-complete", PROJECT_DATA.roadmap.completed);
    renderRoadmapColumn("roadmap-progress", PROJECT_DATA.roadmap.inProgress);
    renderRoadmapColumn("roadmap-deferred", PROJECT_DATA.roadmap.deferred);
  }

  renderStaticFooterLinks();

  renderComparison();
  initComparisonTabs();
  initWorkbenchDashboards();

  const year = String(new Date().getFullYear());
  $$(".view-footer-year").forEach((n) => { n.textContent = year; });
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
