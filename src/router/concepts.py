"""Group 3 Task 4.B4 - deterministic XBRL concept phrase matching.

Maps a user phrase to an ALREADY-registered tag (`configs/eval_tags.yaml`);
it never adds a tag, changes a unit/period definition or touches a lookup.
Every phrase is derived mechanically from the registry label, so the audit
table (`ConceptResolver.phrase_table()`) is the complete synonym list:

  * (target tags only: EPS basic/diluted, revenue from contracts) the label itself, and the label without a trailing parenthetical
    ("... customers (ASC 606)" -> "... customers");
  * qualifier-inverted labels ("Earnings per share, basic") are treated as a
    HEAD ("earnings per share" / "eps" / "earnings per common share") plus a
    QUALIFIER word taken from the registry ("basic", "diluted");
  * singular/plural of the words in ALTERNATES only.

Deliberately NOT matched: bare "EPS", bare "earnings per share" (no
qualifier), "revenue", "net sales", "contract revenue"; "<concept> per share"
(a per-share ratio is not the unqualified concept). A question naming both
basic and diluted, or two concepts that partially overlap, is `ambiguous`
and carries both tags - never a silent winner.

Pure functions, no I/O. NOT imported by src/api, src/generation or
src/retrieval: the live structured route still uses the frozen
`src.router.rules.resolve_xbrl_concept`.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

CONCEPT_MATCHING_VERSION = "group3-concepts-v1"

# Head phrase -> accepted spellings of the same head. The abbreviation is only
# ever used together with a qualifier word.
HEAD_VARIANTS: dict[str, tuple[str, ...]] = {
    "earnings per share": ("earnings per share", "eps", "earnings per common share"),
}
ALTERNATES: dict[str, tuple[str, ...]] = {
    "revenue": ("revenue", "revenues"),
    "contracts": ("contracts", "contract"),
    "customers": ("customers", "customer"),
}
# Variants (parenthetical-free label, qualifier heads, singular/plural) are generated
# ONLY for these tags - the three audited gaps. Every other tag keeps its exact label.
TARGET_TAGS: frozenset[str] = frozenset({
    "EarningsPerShareBasic", "EarningsPerShareDiluted", "RevenueFromContractWithCustomerExcludingAssessedTax",
})
_CONNECTORS = frozenset({"and", "or", "nor", "either", "both", "versus", "vs", "the", "a", "an"})
_PER_SHARE_AFTER = (("per", "share"), ("per", "common", "share"), ("per", "diluted", "share"), ("per", "basic", "share"))
_NON_ALNUM = re.compile(r"[\W_]+")
_PARENTHETICAL = re.compile(r"\s*\([^)]*\)")
_MAX_QUALIFIER_WALK = 6


def _tokens(text: str) -> list[str]:
    return _NON_ALNUM.sub(" ", unicodedata.normalize("NFKC", text).casefold()).split()


@dataclass(frozen=True)
class ConceptResolution:
    status: str                      # "resolved" | "ambiguous" | "unknown"
    tags: tuple[str, ...] = ()       # in order of appearance
    reasons: tuple[str, ...] = ()    # rule ids that fired
    ambiguities: tuple[str, ...] = ()


def _expand(tokens: list[str]) -> list[list[str]]:
    variants = [[]]
    for tok in tokens:
        options = ALTERNATES.get(tok, (tok,))
        variants = [v + [o] for v in variants for o in options]
    return variants


class ConceptResolver:
    def __init__(self, registry, *, target_tags: frozenset[str] = TARGET_TAGS):
        self._phrases: dict[str, set[tuple[str, ...]]] = {}     # tag -> token tuples (plain phrases)
        self._heads: dict[tuple[str, ...], dict[str, str]] = {}  # head tokens -> {qualifier: tag}
        for tag, spec in registry.tags.items():
            if not getattr(spec, "enabled", True) or not spec.label:
                continue
            if tag not in target_tags:
                toks = _tokens(spec.label)
                if toks:
                    self._phrases.setdefault(tag, set()).add(tuple(toks))
                continue
            base = _PARENTHETICAL.sub("", spec.label).strip()
            parts = [p.strip() for p in base.split(",")]
            if len(parts) == 2 and len(_tokens(parts[1])) == 1 and _tokens(parts[0]):
                head, qualifier = " ".join(_tokens(parts[0])), _tokens(parts[1])[0]
                for variant in HEAD_VARIANTS.get(head, (head,)):
                    self._heads.setdefault(tuple(variant.split()), {})[qualifier] = tag
                continue
            for form in {spec.label, base}:
                toks = _tokens(form)
                if toks:
                    for v in _expand(toks):
                        self._phrases.setdefault(tag, set()).add(tuple(v))
        # a bare head of one word ("eps") is only valid together with a qualifier (handled in resolve)

    # ---------------------------------------------------------------- audit

    def phrase_table(self) -> dict[str, tuple[str, ...]]:
        """Every phrase that can resolve to each tag (qualified heads included)."""
        table: dict[str, set[str]] = {t: {" ".join(p) for p in ps} for t, ps in self._phrases.items()}
        for head, by_qualifier in self._heads.items():
            for qualifier, tag in by_qualifier.items():
                table.setdefault(tag, set()).update({f"{qualifier} {' '.join(head)}", f"{' '.join(head)} {qualifier}"})
        return {t: tuple(sorted(v)) for t, v in sorted(table.items())}

    # ---------------------------------------------------------------- resolve

    def resolve(self, text: str) -> ConceptResolution:
        toks = _tokens(text)
        found: list[tuple[int, int, str, str]] = []  # (start, end, tag, reason)
        reasons: list[str] = []
        ambiguities: list[str] = []

        # 1. plain phrases
        cands = []
        for tag, phrases in self._phrases.items():
            for ph in phrases:
                n = len(ph)
                for i in range(len(toks) - n + 1):
                    if tuple(toks[i:i + n]) == ph:
                        cands.append((i, i + n, tag))
        chosen: list[tuple[int, int, str]] = []
        for s, e, tag in sorted(cands, key=lambda c: (-(c[1] - c[0]), c[0], c[2])):
            clash = [c for c in chosen if not (e <= c[0] or s >= c[1])]
            if not clash:
                chosen.append((s, e, tag))
            elif any(c[2] != tag and not (c[0] <= s and e <= c[1]) for c in clash):
                ambiguities.append("partial_overlap")
                chosen.append((s, e, tag))      # keep both: the pair is reported as ambiguous
        for s, e, tag in chosen:
            tail = tuple(toks[e:e + 3])
            if any(tail[:len(p)] == p for p in _PER_SHARE_AFTER):
                ambiguities.append("per_share_collision")
                continue
            found.append((s, e, tag, "registry_label_phrase"))

        # 2. qualified heads (basic/diluted EPS)
        for head, by_qualifier in self._heads.items():
            n = len(head)
            for i in range(len(toks) - n + 1):
                if tuple(toks[i:i + n]) != head:
                    continue
                qualifiers = set()
                j = i - 1                                  # walk left over qualifiers/connectors
                while j >= 0 and i - j <= _MAX_QUALIFIER_WALK and (toks[j] in by_qualifier or toks[j] in _CONNECTORS):
                    if toks[j] in by_qualifier:
                        qualifiers.add(toks[j])
                    j -= 1
                k = i + n                                  # inverted form: "eps basic [and diluted]"
                while k < len(toks) and k - (i + n) < _MAX_QUALIFIER_WALK and (toks[k] in by_qualifier or toks[k] in _CONNECTORS):
                    if toks[k] in by_qualifier:
                        qualifiers.add(toks[k])
                    k += 1
                if not qualifiers:
                    ambiguities.append("unqualified_eps")
                    continue
                for q in sorted(qualifiers):
                    found.append((i, i + n, by_qualifier[q], "qualified_head"))

        found.sort(key=lambda f: (f[0], f[2]))
        tags: list[str] = []
        for _s, _e, tag, reason in found:
            if tag not in tags:
                tags.append(tag)
            if reason not in reasons:
                reasons.append(reason)
        amb = tuple(dict.fromkeys(ambiguities))
        if len(tags) >= 2:
            return ConceptResolution("ambiguous", tuple(tags), tuple(reasons), amb + ("multiple_concepts",))
        if len(tags) == 1:
            return ConceptResolution("resolved", tuple(tags), tuple(reasons), amb)
        return ConceptResolution("unknown", (), tuple(reasons), amb)


def rules_with_concept_matching(decision, resolution: ConceptResolution, *, window: tuple[int, int]):
    """R2 (offline, no ML): the frozen rules' verdict, except that a
    `no_known_concept_matched` outcome becomes `xbrl_fact` when this resolver
    yields EXACTLY ONE concept (status `resolved`) and every fiscal year is
    in the supported window. Any other rule outcome is returned untouched.
    Returns (intent, concept)."""
    if (decision.matched_rule == "no_known_concept_matched" and resolution.status == "resolved"
            and len(resolution.tags) == 1 and all(window[0] <= y <= window[1] for y in decision.fiscal_years)):
        return "xbrl_fact", resolution.tags[0]
    return decision.intent, decision.concept


__all__ = ["CONCEPT_MATCHING_VERSION", "HEAD_VARIANTS", "ALTERNATES", "TARGET_TAGS", "ConceptResolution", "ConceptResolver",
           "rules_with_concept_matching"]
