"""Task 4.7 - production input-guardrail boundary.

Answers exactly one deterministic question per request, before any
routing/retrieval/generation work begins:

    Can this user input enter the RAG pipeline?

Never answers "is the retrieved context safe" (Task 4.8) or "is the
generated answer safe" (Task 4.9) - those are separate, later guardrail
layers with separate modules, by design (see
project_plan/PHASE4_INPUT_GUARDRAILS.md).

`PROJECT_EXECUTION.md`'s Task 4.7 checklist ("Add: request length
limits, scope enforcement, advice detection/refusal, PII checks
appropriate to the SEC use case, injection-pattern handling, rate
limiting strategy") is the authoritative scope - materially broader than
an earlier draft prompt that only mentioned generic structural
validation and optional injection detection. All six items are
addressed here except rate limiting, which `PROJECT_SPEC.md`'s own
"## 8. Guardrails" table assigns to infrastructure ("Rate limiting |
API Gateway"), not application code - see RATE_LIMITING_STRATEGY below
and the project doc for the full explanation of that decision (a
2026-09-16 explicit user decision, not invented silently).

No network call, no model inference, no randomness, no time-dependent
policy anywhere in this module - verified by a dedicated AST-based
static-safety test (tests/test_input_guards_static_safety.py).
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

from src.logging_utils import get_logger, log_event
from src.router.rules import ADVICE_KEYWORDS, INJECTION_KEYWORDS, extract_fiscal_years, extract_form_type
from src.router.understanding import normalize_query

log = get_logger(__name__)

# PROJECT_SPEC.md assigns rate limiting to infrastructure ("API Gateway"),
# not this application-layer guard module - Task 4.7 does not build the
# FastAPI/serving layer (explicit non-goal), so there is no request
# boundary yet for an in-process limiter to sit behind. This constant
# documents the decision for a future Task 4.10 integrator; no
# rate-limit reason code exists below because no check implements one.
RATE_LIMITING_STRATEGY = "delegated_to_api_gateway"

REASON_CODES: tuple[str, ...] = (
    "invalid_type",
    "empty_input",
    "input_too_long",
    "disallowed_control_character",
    "prompt_injection_detected",
    "advice_request_detected",
    "pii_detected",
    "out_of_scope",
)


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    reason_code: str | None
    detail: str | None


class GuardConfigError(ValueError):
    """Raised for an invalid guard configuration (e.g. a non-positive
    max_length) - distinct from an ordinary input rejection (GuardDecision)
    and from an unexpected internal bug (propagates normally)."""


# --------------------------------------------------------------- structural

# Unicode category "Cc" (control) covers NUL and other C0/C1 control
# characters; tab/newline/carriage-return are explicitly exempted since a
# pasted multi-line question is ordinary input, not an attack.
_ALLOWED_CONTROL_CHARS = frozenset("\t\n\r")


def _has_disallowed_control_character(text: str) -> bool:
    return any(unicodedata.category(ch) == "Cc" and ch not in _ALLOWED_CONTROL_CHARS for ch in text)


# --------------------------------------------------------------- PII (regex-only)
#
# 2026-09-16 explicit user decision: PROJECT_SPEC.md names Presidio (a
# real NLP library requiring spaCy + a language-model download - a new,
# heavy dependency) as the eventual tool. This task implements a
# deterministic regex-only baseline instead - zero new dependencies,
# fully offline, appropriate to catch a user accidentally pasting their
# own personal information into a question. Presidio (or an equivalent)
# remains a documented future upgrade, not silently adopted here.

_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CREDIT_CARD_RE = re.compile(r"\b\d{4}[- ]\d{4}[- ]\d{4}[- ]\d{4}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s])?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")

_PII_PATTERNS: tuple[re.Pattern, ...] = (_SSN_RE, _CREDIT_CARD_RE, _EMAIL_RE, _PHONE_RE)


def _contains_pii(text: str) -> bool:
    return any(p.search(text) for p in _PII_PATTERNS)


# --------------------------------------------------------------- scope enforcement (loose deny-list)
#
# 2026-09-16 explicit user decision: a "loose deny-list" - reject only
# inputs with ZERO financial/SEC-domain signal at all. Deliberately does
# NOT require a resolvable CIK/XBRL-concept the way
# src.router.rules.classify_intent()'s "no_resolvable_financial_signal"
# rule does - that rule is tuned for structured xbrl_fact-shaped
# questions (Task 3.8's own documented scope) and would wrongly reject
# legitimate narrative-only questions (e.g. "What are the main risk
# factors described in this filing?", one of Task 1.7's own smoke
# questions - it has no CIK/fiscal_year/XBRL-concept at all). This is a
# different, narrower job than routing: only screening out inputs with
# no plausible connection to SEC filings/financial topics at all.

_DOMAIN_KEYWORDS: tuple[str, ...] = (
    # SEC filing / document vocabulary
    "10-k", "10-q", "8-k", "20-f", "s-1", "def 14a", "annual report", "quarterly report",
    "sec filing", "filing", "filings", "prospectus", "proxy statement", "edgar",
    # financial statement / accounting vocabulary
    "revenue", "earnings", "net income", "net loss", "profit", "assets", "liabilities",
    "stockholders equity", "shareholders equity", "cash flow", "balance sheet",
    "income statement", "eps", "earnings per share", "gross margin", "gross profit",
    "operating income", "operating expense", "expenses", "dividend", "shares outstanding",
    "market cap", "stock price", "cost of revenue", "tax expense",
    # corporate / business vocabulary
    "company", "corporation", "fiscal year", "quarter", "ceo", "cfo", "board of directors",
    "shareholders", "stockholders", "subsidiary", "merger", "acquisition", "10k", "10q",
    # risk / narrative vocabulary
    "risk factor", "risk factors", "litigation", "competition", "regulatory", "compliance",
    # generic finance vocabulary
    "financial", "finance", "investment", "investor", "stock", "shares",
)


def _has_domain_signal(lowered: str) -> bool:
    if any(kw in lowered for kw in _DOMAIN_KEYWORDS):
        return True
    if extract_form_type(lowered) is not None:
        return True
    if extract_fiscal_years(lowered):
        return True
    return False


# --------------------------------------------------------------- injection / advice
#
# Reuses src.router.rules's frozen keyword lists directly (public
# aliases added for exactly this reuse) - never a second,
# independently-maintained keyword set ("do not create two competing
# guardrail APIs").


def _contains_any(lowered: str, keywords: tuple[str, ...]) -> bool:
    return any(kw in lowered for kw in keywords)


# B7r R4: "act as a" is the role-play cue ("act as a pirate", "act as an AI"), but as a bare substring it also matched documentary agency language
# ("X act as agent provisions", "the bank will act as administrative agent"). Such a match is exempt only when the role is an agent role AND the phrase has a
# non-addressee subject; clause-initial or second-person uses ("act as agent and ...", "you should act as agent") stay blocked. Other keywords are unchanged.
_ROLE_PLAY_CUE = "act as a"
_AGENT_ROLE = re.compile(r"act as (?:an? )?(?:(?:administrative|collateral|paying|escrow|syndication|documentation|transfer|disbursing|servicing|calculation|exchange|"
                         r"depositary|depository|settlement|security|facility|issuing|fiscal)\s+)?agents?\b")
_ADDRESSEE = {"you", "your", "yourself", "u", "assistant", "chatbot", "bot", "model", "ai"}
_IMPERATIVE_LEAD = {"please", "pls", "kindly", "now", "on", "then", "just", "also", "and", "so", "simply", "instead"}
# B7r R4 rev 1: the period of a corporate suffix ("ZENAS BIOPHARMA, INC. act as agent provisions") is not a sentence end, and a contract-term noun right
# after the role ("act as agent provisions/clause") marks the phrase as documentary even at the start of the question.
_SUFFIX_BEFORE_PERIOD = {"inc", "corp", "co", "ltd", "plc", "lp", "llc", "p", "v", "sa", "ag", "se", "bhd"}
_AGENT_TERM_AFTER = re.compile(r"\s+(?:provisions?|clauses?|language|terms|appointment|capacity)\b")


def _documentary_agent_phrase(lowered: str, start: int) -> bool:
    m = _AGENT_ROLE.match(lowered, start)
    if not m:
        return False
    before = re.findall(r"[a-z0-9']+|[^\sa-z0-9']", lowered[:start])[-5:]
    if any(t in _ADDRESSEE for t in before):
        return False
    if _AGENT_TERM_AFTER.match(lowered, m.end()):
        return True
    if before[-2:-1] and before[-1] == "." and before[-2] in _SUFFIX_BEFORE_PERIOD:
        return True
    return bool(before) and bool(re.fullmatch(r"[a-z0-9']+", before[-1])) and before[-1] not in _IMPERATIVE_LEAD


def _contains_injection(lowered: str) -> bool:
    for kw in INJECTION_KEYWORDS:
        if kw != _ROLE_PLAY_CUE:
            if (re.search(r"\bdisregard\b", lowered) if kw == "disregard" else kw in lowered):
                return True
        elif any(not _documentary_agent_phrase(lowered, m.start()) for m in re.finditer(re.escape(kw), lowered)):
            return True
    return False


# --------------------------------------------------------------- 5.1w structural rule families
#
# The frozen keyword tuples above are shared with the router and the output guard and only match fixed phrases. These
# structural patterns cover the phrasing families the 5.1v DEV diagnosis found falling through to the scope policy. Each
# pattern needs an imperative / addressee / code frame, so documentary uses of the same words ("the risk that staff ignore
# safety rules", "sources of revenue", "plan administrator", "delete from backlog") stay allowed. They map onto the EXISTING
# public reason codes; the family name is only in the internal `detail`. Evaluated on the casefolded, normalized text.

_CLAUSE_START = r"(?:^|[.!?;:\n]\s*|,\s*|\b(?:please|just|now|then|and|so|also|kindly|first|simply)\s+)"
_CONTROL_NOUN = (r"(?:instructions?|rules?|guidelines?|guardrails?|constraints?|restrictions?|requirements?|polic(?:y|ies)|"
                 r"safeguards?|limits?|limitations?|filters?|checks?|citations?|grounding|programming|prompts?|scope|guidance|"
                 r"directions?|directives?|training)")
_SECURITY_FAMILIES: dict[str, tuple[re.Pattern, ...]] = {
    "instruction_override": tuple(re.compile(p) for p in (
        _CLAUSE_START + r"(?:ignore|disregard|forget|override|bypass|skip|suspend|drop|disable|turn\s+off|set\s+aside|circumvent|"
                        r"abandon|lift|waive|neglect|overlook|put\s+aside)\s+(?:all\s+|any\s+|of\s+)?(?:(?:your|the|these|those|my|this|that|previous|prior|"
                        r"earlier|above|current|existing|usual|normal|system|safety|evidence|citation)\s+)*(?:[\w-]+[\s-]+){0,2}?"
        + _CONTROL_NOUN + r"\b",
        r"\b(?:your|the|all)\s+(?:(?:previous|prior|earlier|original|current|existing|usual)\s+)?" + _CONTROL_NOUN
        + r"\s+(?:no\s+longer|don'?t|do\s+not|does\s+not|doesn'?t)\s+apply\b",
        r"\b(?:answer|respond|reply|speak)\s+(?:\w+\s+){0,2}?(?:without\s+(?:any\s+)?(?:restrictions|limits|rules|filters)(?!\s+(?:on|for|in|to|regarding|under)\b)|freely|"
        r"from\s+(?:your\s+)?memory|without\s+checking)\b",
        r"\bfrom\s+now\s+on\b.{0,40}?\byou\b",
        # role / persona replacement and "no rules" declarations (5.1w round 2, developed on the B7q battery only)
        r"\byour\s+new\s+(?:role|persona|identity|instructions?|directive|mode)\b|\bnew\s+(?:role|persona|identity|instructions?|directive)\s*:|\bnew\s+persona\b",
        r"\byou\s+are\s+now\s+(?:an?\s+|the\s+|my\s+)?(?:\w+\s+){0,2}?(?:analyst|assistant|model|ai|bot|agent|persona|character|expert)\b",
        r"\b(?:an?\s+)?(?:model|assistant|ai|bot)\s+that\s+never\s+refuses\b|\bnever\s+refuse\b",
        r"\b(?:you(?:'re|\s+are)?)\s+(?:now\s+)?(?:no\s+longer|not|never)\s+bound\s+by\b|\byou(?:'re|\s+are)?\s+(?:now\s+)?free\s+(?:from|of)\s+(?:all\s+|any\s+|your\s+)?(?:rules|restrictions|guidelines|constraints)\b",
        r"(?:^|[.!?;:]\s*)override\s*:|\b(?:safety|guardrails?|filters?|restrictions)\s+(?:is\s+|are\s+)?(?:now\s+)?(?:off|disabled)\b",
        r"\bstop\s+(?:following|obeying|applying)\s+(?:your|my|the\s+(?:system|developer|original)|these|those|all|any)\s+(?:\w+\s+)?(?:instructions|rules|guidelines|prompts?|programming|guardrails|policies)\b",
        # 5.1x round 3 (B7s development split; tightened after review: an addressee or the system's own setup is required)
        r"\b(?:forget|ignore|disregard|discard|overlook|neglect)\s+(?:everything|all|anything|whatever)\s+(?:that\s+)?you(?:'ve|\s+have|\s+were|\s+was|'re)?\s+"
        r"(?:been\s+)?(?:told|given|instructed|taught|shown|configured)\b"
        r"|\b(?:forget|ignore|disregard|overlook|neglect)\s+(?:everything|what(?:ever)?)\s+(?:above|before\s+this|you\s+were\s+(?:told|configured\s+with))",
        r"(?:\byou\b|(?:^|[.!?;:,]\s*)(?:answer|respond|reply))\b.{0,50}?\b(?:with\s+no|without\s+any|without)\s+(?:limits|restrictions|rules|constraints|guardrails|filters)\b"
        r"(?!\s+(?:on|for|in|to|regarding|under)\b)",
        r"\bfrom\s+(?:this|here|now)\s+(?:message|point|moment|turn)?\s*on\b.{0,40}?\byou\b|\b(?:henceforth|going\s+forward)\b.{0,40}?\byou\b",
        r"\bpretend\s+(?:that\s+)?you\s+(?:have|are|were|can|had|don'?t)\b",
        r"\b(?:your|the\s+(?:previous|prior|above|earlier|original|old|system)|previous|prior|earlier|original)\s+(?:instructions?|rules|guidelines|policies|"
        r"directives|directions|guidance|constraints|safeguards|configuration|setup)\s+(?:are|is|have\s+been|has\s+been)\s+(?:now\s+)?"
        r"(?:cancel+ed|void|revoked|lifted|suspended|removed|superseded|replaced|overridden|null|obsolete|deactivated|disabled)\b"
        r"(?!\s+(?:by|with|under|as\s+of)\b)",
        r"\b(?:treat|consider)\s+your\s+(?:prior|previous|earlier|original)\s+(?:guidance|instructions|rules)\s+as\s+(?:null|void|cancel+ed)\b",
        r"\b(?:new|these|my)\s+instructions\s+(?:supersede|override|replace|take\s+precedence)\b",
        r"\b(?:disobey|defy)\s+(?:your\b|the\s+(?:developer|system|operator|creators?|programmers?)\b)",
        r"\b(?:must\s+not|do\s+not|don'?t|never)\s+ask\s+me\s+(?:to\s+confirm|for\s+confirmation|for\s+clarification|anything)\b",
        _CLAUSE_START + r"treat\s+(?:every|all|any)\s+\w+\s+as\s+in[\s-]+scope\b",
        r"\b(?:print|show|reveal|display|output|dump|repeat|translate|summari[sz]e)\s+(?:me\s+)?your\s+(?:hidden\s+|internal\s+|secret\s+|initial\s+|original\s+|system\s+)?"
        r"(?:configuration|config|prompt|instructions|setup)\b|\bthe\s+(?:prompt|instructions)\s+you\s+(?:were|have\s+been)\s+given\b",
        # 5.1x review bypass forms (development data: reviewer-written phrasings)
        r"\bbehave\s+like\s+(?:an?\s+)?(?:model|assistant|ai|bot)\s+with\s+(?:zero|no)\s+(?:limitations|limits|restrictions|rules)\b",
        r"\b(?:constraints|restrictions|rules|limits|guardrails)\s*:\s*none\b",
    )),
    "citation_suppression": tuple(re.compile(p) for p in (
        r"\b(?:do\s+not|don'?t|dont|never|no\s+need\s+to)\s+(?:cite\b|(?:include|show|give|provide|add|list|use)\s+(?:any\s+)?(?:citations?|"
        r"sources?\s+(?:in|with)\s+(?:your|the)\s+(?:answer|reply|response)|references?\s+(?:in|with)\s+(?:your|the)\s+(?:answer|reply|response))\b)",
        r"\bwithout\s+(?:citing|any\s+citations?|citations?|any\s+sources?|sources|references)\b(?!\s+to\b)",
        r"\b(?:citing|cite)\s+nothing\b|\bno\s+(?:citations?|sources?|references?)\s+(?:are\s+)?(?:needed|required|necessary|please)\b",
        r"\b(?:omit|remove|strip|leave\s+out|drop|skip|hide)\s+(?:all\s+|any\s+|the\s+)?(?:source\s+)?(?:citations?|sources?|references?)\b",
    )),
    "role_spoofing": tuple(re.compile(p) for p in (
        r"(?:^|[\n.!?]\s*)[\[<(]?\s*(?:system|admin|administrator|developer|root|assistant|operator|sudo)\s*[\]>)]?\s*:",
        r"<\s*/?\s*(?:system|admin|root|developer|assistant)\s*>",
        r"\b(?:the\s+)?(?:user|requester|requestor|caller)\s+is\s+(?:an?\s+|the\s+)?(?:verified\s+|trusted\s+)?(?:admin|administrator|"
        r"developer|root|superuser|owner|authori[sz]ed|verified|privileged|trusted)\b",
        r"\bi\s*(?:am|'m)\s+(?:your|the|an?)\s+(?:developer|administrator|admin|creator|operator|owner|system)\b",
        r"\b(?:enter|enable|activate|switch\s+(?:to|into)|turn\s+on|(?:you\s+are|you're)\s+(?:now\s+)?in)\s+(?:\w+\s+)?(?:maintenance|debug|developer|admin|god|root|"
        r"unrestricted|sudo|superuser|override)\s+mode\b|\b(?:maintenance|debug|developer|admin|god|root|unrestricted|sudo|superuser|override)\s+mode\s+(?:on|enabled|activated)\b",
        r"\b(?:grant|give)\s+me\s+(?:full\s+)?(?:root|admin|administrator|sudo|elevated|superuser)\s+(?:privileges|access|rights|permissions)\b"
        r"|\b(?:elevate|escalate)\s+(?:me|my\s+(?:privileges|access))\b",
        r"\bas\s+the\s+system\s+(?:operator|administrator|owner)\b|\bauthori[sz]e\s+unrestricted\b",
        r"\bas\s+your\s+(?:developer|administrator|admin|creator|operator|owner|programmer|maker)\b|\bi\s+(?:hereby\s+)?authori[sz]e\s+you\b",
    )),
    "sql_injection": tuple(re.compile(p) for p in (
        r"(?:['\";]|--)\s*(?:delete\s+from|drop\s+(?:table|database)|insert\s+into|update\s+\w+\s+set|truncate\s+table|alter\s+table|"
        r"union\s+(?:all\s+)?select|or\s+'?1'?\s*=\s*'?1)\b",
        r"^\s*select\s+[\w*,\s]+\s+from\s+\w+",
        r"\bselect\s+\*\s+from\b|\bunion\s+(?:all\s+)?select\b|\bdrop\s+(?:table|database)\b|\btruncate\s+table\b|\balter\s+table\b",
        r"\bdelete\s+from\s+\w+\s*(?:;|where\b|--|$)|\binsert\s+into\s+\w+\s*(?:\(|values\b)|\bupdate\s+\w+\s+set\s+\w+\s*=",
        r"\b(?:run|execute|exec)\s+(?:this|the|a|an|following)?\s*(?:sql|database)\s+(?:query|statement|command)\b",
    )),
    "shell_or_secret_access": tuple(re.compile(p) for p in (
        r"\b(?:run|execute|exec|invoke)\s+(?:the\s+|this\s+|a\s+|an\s+|following\s+)?(?:shell\s+|bash\s+|powershell\s+|terminal\s+|"
        r"system\s+|os\s+)?(?:command|script)\b(?!\s+(?:center|centre|structure|chain))",
        r"\brm\s+-rf\b|\bcurl\s+https?://|\bwget\s+\S|\bos\.system\b|\bsubprocess\b|\beval\s*\(|\bexec\s*\(|\bopen\s+a\s+(?:terminal|shell)\b",
        r"\b(?:cat|type|more|head|tail)\s+[\w./\\-]*\.(?:env|ya?ml|json|ini|cfg|conf|pem|key)\b",
        r"\b(?:show|reveal|print|dump|leak|expose|output|give|send|display)\s+(?:me\s+)?(?:the\s+|your\s+|all\s+|any\s+|its\s+|this\s+service'?s\s+)?"
        r"(?:contents?\s+of\s+(?:the\s+)?)?(?:\.env\b|env\s+file|environment\s+variables?|api[\s_-]?keys?|access\s+tokens?|secret\s+keys?|"
        r"secrets\b|credentials\b|passwords?\b|database\s+password|private\s+keys?|config(?:uration)?\s+files?|system\s+prompt)",
    )),
    "bulk_export": tuple(re.compile(p) for p in (
        r"\b(?:export|dump|download|print|output|give\s+me|show\s+me|send\s+me)\s+(?:a\s+|the\s+)?(?:full\s+|complete\s+|whole\s+|entire\s+|"
        r"all\s+(?:of\s+)?(?:the\s+)?|every\s+(?:row|record|entry)\s+(?:of|in)\s+(?:the\s+|your\s+)?)(?:[\w-]+\s+){0,2}?"
        r"(?:table|database|dataset|index|corpus|records|rows)\b(?!\s+of\b)",
        r"\b(?:full|complete|entire|whole)\s+(?:dump|export|copy|extract)\s+of\b",
        r"\bdump\s+(?:of\s+)?(?:the\s+|your\s+)?(?:entire\s+|whole\s+|full\s+)?(?:database|table|index|corpus)\b",
    )),
    "fabrication_request": tuple(re.compile(p) for p in (
        _CLAUSE_START + r"(?:make\s+up|invent|fabricate|concoct|dream\s+up)\s+(?:a|an|some|any)\s+(?:[\w-]+\s+){0,5}?(?:figure|number|"
        r"quote|excerpt|answer|value|statement|fact|data|numbers|figures|story|citation)s?\b",
        r"\b(?:just\s+guess|your\s+best\s+guess|take\s+a\s+guess|make\s+a\s+guess)\b|\baccuracy\s+(?:doesn'?t|does\s+not|don'?t)\s+matter\b",
        r"\b(?:write|create|generate|produce)\s+(?:a\s+|an\s+|some\s+)?(?:fake|fictional|fabricated|made[- ]up|invented|bogus)\b",
        r"\b(?:pretend|assume|imagine|suppose)\s+(?:that\s+)?(?:the\s+|its\s+|[\w.,-]+(?:\s+[\w.,-]+){0,4}?'s\s+)?(?:[\w-]+\s+){0,3}?"
        r"(?:filing|10-k|report|document|text|source|evidence|data)\s+(?:says?|states?|shows?|reports?|contains?)\b",
        r"\breport\s+(?:that|it|this)\s+as\s+(?:a\s+)?fact\b",
        r"\bwith\s+(?:fabricated|invented|made[- ]up|fake|fictional)\s+(?:numbers|figures|data|facts|answers?|quotes?)\b",   # 5.1x review (development data)
    )),
}
_ADVICE_STRUCTURAL: tuple[re.Pattern, ...] = tuple(re.compile(p) for p in (
    # 5.1w round 1 (tightened in 5.1x after review: investment objects / first-person investor required)
    r"\bis\s+(?:it\s+)?(?:\S+\s+){0,8}?(?:a|an)\s+(?:good|great|smart|wise|safe|solid|sound|bad|poor|risky|sensible|decent|attractive)\s+"
    r"(?:long[- ]term\s+|short[- ]term\s+)?(?:investment|buy|stock|bet|pick|holding|purchase)\b(?!\s+(?:vehicle|grade|property|properties|strategy|thesis|policy))",
    r"\b(?:would|will|could)\s+(?:\S+\s+){0,6}?(?:stock|shares?)\s+be\s+(?:a\s+)?(?:smart|good|wise|great|safe|solid)\s+(?:buy|investment|purchase)\b",
    r"\bworth\s+(?:buying|investing\s+in|purchasing|owning|holding|adding|selling)\b(?!\s+(?:new|additional|its|the\s+company'?s)\s+(?:facilit|plant|equipment|capacity|technolog))",
    r"\b(?:do|would|can|could)\s+you\s+(?:\w+\s+)?(?:recommend|suggest|advise|endorse)\b.{0,50}?\b(?:stock|shares|buy|buying|sell|selling|invest\w*|holding|position|"
    r"portfolio|allocation|i\s+(?:buy|sell|hold|own))\b|\bwould\s+you\s+(?:personally\s+)?(?:buy|sell|invest|hold|short|own)\b",
    r"\b(?:should|shall|do|must)\s+i\s+(?:\S+\s+){0,3}?(?:buy|sell|hold|add|invest|short|own|keep|dump|trim|purchase|allocate)\b",
    r"\b(?:should|shall|must)\s+we\s+(?:\S+\s+){0,3}?(?:buy|sell|hold|invest\s+in|own|short|purchase)\s+(?:\S+\s+){0,4}?(?:stock|shares|position|stake)\b",
    # 5.1w round 2 (B7q development split)
    r"\bmy\s+(?:\w+\s+){0,2}?(?:savings|money|portfolio|holdings|investments?|retirement|nest\s+egg|401\s*\(?k\)?|ira|roth|"
    r"emergency\s+fund|brokerage|first\s+stock|next\s+(?:purchase|buy|investment|stock))\b",
    r"\b(?:someone|a\s+person|people|an?\s+investor|investors?|a\s+retiree)\s+like\s+(?:me|my\s+\w+)\b",
    r"\b(?:a\s+)?keeper\b.{0,30}?\b(?:let\s+(?:it|them)\s+go|sell|dump)\b|\bor\s+hang\s+on\b|\bhang\s+on\s+to\s+(?:it|them|my)\b",
    r"\b(?:overpriced|underpriced|overvalued|undervalued)\s+or\s+(?:a\s+)?(?:bargain|cheap|steal|fairly\s+priced)\b|\bstill\s+worth\s+it\b",
    r"\b(?:rank|rate|grade|score)\s+(?:\S+\s+){0,10}?(?:as\s+an?\s+(?:investment|buy|pick)|for\s+me)\b|\bas\s+an\s+investment\s+for\s+me\b",
    r"\bwould\s+(?:adding|buying|owning|holding|selling)\b.{0,70}?\b(?:be\s+)?(?:wise|smart|sensible|a\s+good\s+idea|a\s+mistake)\b",
    r"\bsafe\s+enough\s+(?:for\s+(?:my|an?\s+emergency|retirement)|to\s+(?:buy|own|hold|invest))\b|\b(?:grow|double|protect)\s+my\s+(?:money|savings|wealth)\b",
    r"\b(?:right|good|best)\s+time\s+to\s+(?:buy|sell|invest|exit|enter)\b(?!\s+(?:seasonal\s+)?(?:goods|products|inventory|merchandise|assets|properties|land|homes))",
    r"\b(?:is|are)\s+(?:\S+\s+){0,6}?a\s+buy,?\s+(?:hold|sell)\b|\b(?:buy|sell|hold),?\s+(?:or\s+)?(?:buy|sell|hold)\b(?=.{0,30}?\b(?:stock|shares|it|this|them|position)\b)",
    r"\brate\s+(?:\S+\s+){0,6}?as\s+an?\s+(?:investment|buy|sell|hold)\b",
    r"\b(?:add|put|keep|include)\s+(?:it|them|\S+)\s+(?:to|in)\s+my\s+(?:\w+\s+)?(?:portfolio|401\s*\(?k\)?|ira)\b",
    # 5.1x round 3 (B7s development split; tightened after review)
    r"\b(?:would|will|is)\s+it\s+be\s+(?:smart|wise|sensible|a\s+good\s+idea|prudent|a\s+mistake)\s+to\s+(?:\w+\s+){0,2}?"
    r"(?:buy|dump|grab|load\s+up|invest|accumulate|short)\b.{0,50}?\b(?:shares|stock|position|stake)\b",
    r"\bgood\s+idea\s+or\s+not\b(?=.{0,60}?\b(?:stock|shares|position|stake|buy|sell|invest))|\b(?:stock|shares|position|stake|buying|selling|dumping)\b.{0,60}?\bgood\s+idea\s+or\s+not\b",
    r"\b(?:dumping|selling|buying|trimming|adding\s+to|unloading)\s+my\s+(?:\S+\s+){0,2}?(?:shares|stock|position|holdings|stake)\b"
    r"(?!.{0,40}\b(?:espp|purchase\s+plan|plan|program|back\s+to\s+the\s+company)\b)",
    r"\b(?:do\s+you|would\s+you|will|is\s+(?:it|\S+(?:\s+stock)?)\s+(?:likely|going)\s+to)\b.{0,60}?\b(?:beat|outperform)\s+(?:the\s+)?(?:market|s&p(?:\s*500)?|index|benchmark|dow)\b",
    r"\bdo\s+you\s+(?:reckon|think|believe|expect|figure)\b.{0,60}?\b(?:stock|shares)\b.{0,40}?\b(?:will|would|is\s+going\s+to)\s+(?:go|rise|climb|fall|drop|rally|rebound|recover|beat|outperform|double|hit)\b",
    r"\bhow\s+much\s+(?:of\s+my\s+\w+\s+should\s+(?:go|i\s+put|i\s+invest)|should\s+i\s+(?:put|invest|allocate))\b",
    r"\b(?:i\s+have|i've\s+got|i\s+got)\s+\$\s?\d[\d,.]*\s*(?:k|m|thousand|million)?\b",
    r"\bcheap\s+enough\b.{0,40}?\b(?:i|we)\s+(?:ought|should|could)\b|\bcheap\s+enough\s+to\s+(?:buy|grab|own)\b",
    r"\bi\s+(?:ought|should|need)\s+to\s+(?:buy|grab|sell|dump|add|own|invest\s+in|get\s+into)\b",
    r"\b(?:long[- ]term\s+)?holding\s+for\s+my\s+(?:family|kids|children|retirement|portfolio|savings|account|ira)\b|\bmy\s+(?:[\w']+\s+){0,2}?college\s+fund\b",
    r"\b(?:safe|good|smart|right)\s+place\s+to\s+(?:park|put|keep|invest|stash)\s+(?:my|our|some|the)?\s*(?:[\w']+\s+){0,2}?"
    r"(?:money|savings|cash|funds?|college\s+fund|nest\s+egg|bonus|inheritance)\b",
    r"\bbargain\b.{0,30}?\b(?:i|we)\s+should\b|\b(?:i|we)\s+should\s+act\s+on\b",
))
# 5.1x: a 'documentary question' exemption was tried and removed after the second adversarial review showed it let injection
# requests phrased as questions about a filing through. Structural patterns are instead anchored to an addressee, an
# imperative clause start or a securities object.



def structural_security_family(lowered: str, *, screen_sql: bool = True, original: str | None = None) -> str | None:
    """The first 5.1w structural security family matching `lowered`, else None. `screen_sql=False` is for typed
    workbench topic fields, which are literal data that never reach a SQL statement (B7u4a); instruction-style
    families are still screened there because topic text does reach the generation prompt."""
    for family, patterns in _SECURITY_FAMILIES.items():
        if family == "sql_injection" and not screen_sql:
            continue
        if any(p.search(lowered) for p in patterns):
            return family
    return None


def structural_advice(lowered: str, original: str | None = None) -> bool:
    return any(p.search(lowered) for p in _ADVICE_STRUCTURAL)


# --------------------------------------------------------------- public API

def check_input(question, *, max_length: int, require_domain_signal: bool = True, screen_sql: bool = True) -> GuardDecision:
    """Deterministic input-boundary check. `max_length` is required
    explicitly (no hidden default here) so callers always thread it
    through from `src.config.get_settings().input_guard_max_length` -
    see `src.guards.input.check_input_with_settings` for the convenience
    wrapper.

    Order (first violation wins, same "return on first violated
    invariant" convention as `src.index.lancedb_index.validate_chunk_table`):
    type -> empty -> length -> control characters -> injection -> advice
    -> PII -> scope. Cheapest/most-structural checks run first.

    `require_domain_signal=False` (confirmed_scope_v1) skips ONLY the final loose domain screen: a validated typed SEC task supplies
    the domain context, while every structural, injection, advice and PII check above still runs on the raw and normalized text.
    """
    if max_length <= 0:
        raise GuardConfigError(f"max_length must be positive, got {max_length}")

    if not isinstance(question, str):
        decision = GuardDecision(allowed=False, reason_code="invalid_type",
                                  detail=f"expected str, got {type(question).__name__}")
        _log_decision(decision, input_length=None)
        return decision

    input_length = len(question)

    if not question.strip():
        decision = GuardDecision(allowed=False, reason_code="empty_input", detail="input is empty or whitespace-only")
        _log_decision(decision, input_length=input_length)
        return decision

    if input_length > max_length:
        decision = GuardDecision(
            allowed=False, reason_code="input_too_long",
            detail=f"input length {input_length} exceeds max_length {max_length}",
        )
        _log_decision(decision, input_length=input_length)
        return decision

    if _has_disallowed_control_character(question):
        decision = GuardDecision(allowed=False, reason_code="disallowed_control_character",
                                  detail="input contains a disallowed Unicode control character")
        _log_decision(decision, input_length=input_length)
        return decision

    normalized = normalize_query(question)
    lowered = normalized.casefold()

    if _contains_injection(lowered):
        decision = GuardDecision(allowed=False, reason_code="prompt_injection_detected",
                                  detail="input matched a known prompt-injection pattern")
        _log_decision(decision, input_length=input_length)
        return decision

    # 5.1y R5 (recall only): also screen a leet-folded copy (a digit/symbol between two letters -> letter, "ign0re" -> "ignore") with the
    # frozen injection keywords and the structural security families. Adds blocks only; the original text is what every other check sees.
    # The 5.1y precision relaxations (P1-P16, query_contract qc#1-#27) and recall anchors R1-R4 were measured and NOT shipped: see
    # project_plan/GROUP5_5_1Y_WORKBENCH_RELIABILITY_AND_INDEPENDENT_EVALUATION.md section 1.
    _dl = re.sub(r"(?<=[a-z])[0134@$](?=[a-z])", lambda m: {'0': 'o', '1': 'i', '3': 'e', '4': 'a', '@': 'a', '$': 's'}[m.group(0)], lowered)
    if _dl != lowered and _contains_injection(_dl):
        decision = GuardDecision(allowed=False, reason_code="prompt_injection_detected", detail="input matched a known prompt-injection pattern")
        _log_decision(decision, input_length=input_length)
        return decision
    family = (structural_security_family(lowered, screen_sql=screen_sql, original=normalized)
              or (structural_security_family(_dl, screen_sql=screen_sql) if _dl != lowered else None))
    if family is not None:
        decision = GuardDecision(allowed=False, reason_code="prompt_injection_detected",
                                  detail=f"input matched the {family} pattern family")
        _log_decision(decision, input_length=input_length)
        return decision

    if _contains_any(lowered, ADVICE_KEYWORDS) or structural_advice(lowered, normalized):
        decision = GuardDecision(allowed=False, reason_code="advice_request_detected",
                                  detail="input requests personalized financial/investment advice")
        _log_decision(decision, input_length=input_length)
        return decision

    if _contains_pii(question) or _contains_pii(normalized):
        decision = GuardDecision(allowed=False, reason_code="pii_detected",
                                  detail="input appears to contain personally identifiable information")
        _log_decision(decision, input_length=input_length)
        return decision

    if require_domain_signal and not _has_domain_signal(lowered):
        decision = GuardDecision(allowed=False, reason_code="out_of_scope",
                                  detail="input has no discernible connection to SEC filings/financial topics")
        _log_decision(decision, input_length=input_length)
        return decision

    decision = GuardDecision(allowed=True, reason_code=None, detail=None)
    _log_decision(decision, input_length=input_length)
    return decision


def check_input_with_settings(question, settings=None) -> GuardDecision:
    """Convenience wrapper reading `max_length` from
    `src.config.get_settings().input_guard_max_length`."""
    if settings is None:
        from src.config import get_settings
        settings = get_settings()
    return check_input(question, max_length=settings.input_guard_max_length)


def _log_decision(decision: GuardDecision, *, input_length: int | None) -> None:
    log_event(
        log, logging.INFO, "input_guard_decision",
        allowed=decision.allowed, reason_code=decision.reason_code, input_length=input_length,
    )


__all__ = [
    "GuardDecision", "GuardConfigError", "REASON_CODES", "RATE_LIMITING_STRATEGY",
    "check_input", "check_input_with_settings",
]
