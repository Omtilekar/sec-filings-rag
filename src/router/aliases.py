"""Group 3 Task 4.B5 - safe, collision-aware company alias resolution (OFFLINE).

Pure and side-effect free: no DB, network, model or file I/O at import or
construction (callers pass the official (name, cik) pairs and a registry dict
they loaded). Nothing under src/api, src/generation or src/retrieval imports
this module; Gate B / `ScopePolicy` / `QueryUnderstandingExtractor` are
unchanged. A future integration task (B6) must call `resolve_mentions` and map
its status onto the existing scope refusals - never prefer an alias over an
exact registrant name.

Safety model
------------
* Only entries in the registry's `approved` list (verified, reviewed,
  checksum-covered) can produce a CIK. `pending`/`rejected` are never loaded.
* Normalization is deliberately minimal: NFKC, casefold, every run of
  non-alphanumerics -> one space. No suffix stripping, stemming, fuzzy match.
* Matching is whole-token n-gram lookup; longest span wins; ties and partial
  overlaps are reported as ambiguity, never broken by order.
* Registry vs. official data is cross-checked at construction and FAILS CLOSED:
  an alias that equals ANY official name, or occurs as a whole-token sequence
  inside the name of a DIFFERENT CIK, or whose (cik, canonical_name) is not in
  the official data, raises `AliasRegistryError` (no silent drop).
* Outcomes are explicit: none | resolved | multiple | ambiguous | conflicting.
  `safe_cik` is non-None only for `resolved`.
* `index_membership` is always "unverified": a known registrant may lack a
  (cik, fiscal_year) in the dense index; nothing here widens a search.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

REGISTRY_FORMAT = "group3-company-aliases"
REGISTRY_VERSION = 1
ALLOWED_ALIAS_TYPES = frozenset({"verified_short_name", "legal_name_variant"})
MIN_ALIAS_KEY_CHARS = 4
MAX_QUERY_CHARS = 100_000
MAX_NAME_TOKENS = 24

_NON_ALNUM = re.compile(r"[\W_]+")
_CIK_RE = re.compile(r"\bcik\s*(?:no\.?|number|#|:)?\s*0*(\d{1,10})(?!\d)")
_BAD_CIK_RE = re.compile(r"\bcik\s*(?:no\.?|number|#|:)?\s*\d{11,}")


class AliasRegistryError(ValueError):
    """Registry or registry/official-data inconsistency. Always fatal."""


def normalize_key(text: str) -> str:
    return _NON_ALNUM.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def compute_checksum(approved: list) -> str:
    return hashlib.sha256(json.dumps(approved, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ApprovedAlias:
    alias: str
    key: str
    cik: int
    canonical_name: str
    alias_type: str
    provenance: Mapping
    review: Mapping

    def __hash__(self):  # Mapping fields are not hashable
        return hash((self.key, self.cik))


@dataclass(frozen=True)
class AliasRegistry:
    version: int
    checksum: str
    entries: tuple[ApprovedAlias, ...]


def load_registry(doc: Mapping) -> AliasRegistry:
    """Validates structure, checksum and internal uniqueness; raises
    AliasRegistryError on anything unexpected. Reads only `approved`."""
    if not isinstance(doc, Mapping):
        raise AliasRegistryError("registry must be a mapping")
    if doc.get("format") != REGISTRY_FORMAT:
        raise AliasRegistryError("registry format mismatch")
    if doc.get("version") != REGISTRY_VERSION:
        raise AliasRegistryError(f"unsupported registry version {doc.get('version')!r}")
    approved = doc.get("approved")
    if not isinstance(approved, list):
        raise AliasRegistryError("registry 'approved' must be a list")
    if compute_checksum(approved) != doc.get("checksum"):
        raise AliasRegistryError("registry checksum mismatch")
    entries, seen = [], {}
    for raw in approved:
        if not isinstance(raw, Mapping):
            raise AliasRegistryError("registry entry must be a mapping")
        for field in ("alias", "key", "cik", "canonical_name", "alias_type", "provenance", "review"):
            if field not in raw:
                raise AliasRegistryError(f"registry entry missing {field!r}")
        alias, key, cik = raw["alias"], raw["key"], raw["cik"]
        if not isinstance(alias, str) or not isinstance(raw["canonical_name"], str):
            raise AliasRegistryError("alias and canonical_name must be strings")
        if isinstance(cik, bool) or not isinstance(cik, int) or cik <= 0:
            raise AliasRegistryError("cik must be a positive int")
        if key != normalize_key(alias):
            raise AliasRegistryError(f"key does not match normalized alias for {alias!r}")
        if len(key) < MIN_ALIAS_KEY_CHARS or len(key.split()) > MAX_NAME_TOKENS:
            raise AliasRegistryError(f"alias {alias!r} too short/long to be safe")
        if raw["alias_type"] not in ALLOWED_ALIAS_TYPES:
            raise AliasRegistryError(f"alias_type {raw['alias_type']!r} not allowed")
        prov, review = raw["provenance"], raw["review"]
        if not isinstance(prov, Mapping) or not all(prov.get(k) for k in ("source_kind", "artifact", "table", "lookup")):
            raise AliasRegistryError(f"incomplete provenance for {alias!r}")
        if not isinstance(review, Mapping) or review.get("status") != "approved":
            raise AliasRegistryError(f"entry {alias!r} is not approved")
        if key in seen:
            raise AliasRegistryError(f"duplicate normalized alias {key!r} (ciks {seen[key]} and {cik})")
        seen[key] = cik
        entries.append(ApprovedAlias(alias, key, cik, raw["canonical_name"], raw["alias_type"], dict(prov), dict(review)))
    return AliasRegistry(REGISTRY_VERSION, doc["checksum"], tuple(sorted(entries, key=lambda e: e.key)))


@dataclass(frozen=True)
class Mention:
    kind: str                  # official_name | approved_alias | cik_number
    surface: str               # normalized matched key (or the digits for cik_number)
    ciks: tuple[int, ...]      # >1 means the name itself is ambiguous
    alias_type: str | None = None


@dataclass(frozen=True)
class AliasResolution:
    status: str                         # none | resolved | multiple | ambiguous | conflicting
    ciks: tuple[int, ...] = ()          # unambiguous CIKs, in order of appearance (empty when ambiguous/conflicting)
    candidates: tuple[int, ...] = ()    # CIKs involved in an ambiguity/conflict
    mentions: tuple[Mention, ...] = ()
    ambiguities: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    index_membership: str = "unverified"

    @property
    def safe_cik(self) -> int | None:
        return self.ciks[0] if self.status == "resolved" else None


class CompanyAliasResolver:
    def __init__(self, official_pairs: Iterable[tuple[str, int]], registry: AliasRegistry | None):
        by_key: dict[str, set[int]] = defaultdict(set)
        names_by_cik: dict[int, set[str]] = defaultdict(set)
        for name, cik in official_pairs:
            key = normalize_key(name)
            if key:
                by_key[key].add(int(cik))
                names_by_cik[int(cik)].add(name)
        self._official = {k: tuple(sorted(v)) for k, v in by_key.items()}
        self._known_ciks = frozenset(names_by_cik)
        self._aliases: dict[str, ApprovedAlias] = {}
        if registry is not None:
            for entry in registry.entries:
                self._validate_against_official(entry, by_key, names_by_cik)
                self._aliases[entry.key] = entry
        self._max_tokens = max([len(k.split()) for k in list(self._official) + list(self._aliases)] or [1])

    @staticmethod
    def _validate_against_official(entry, by_key, names_by_cik):
        if entry.canonical_name not in names_by_cik.get(entry.cik, ()):
            raise AliasRegistryError(f"canonical_name_not_found: {entry.alias!r} -> ({entry.cik}, {entry.canonical_name!r})")
        if entry.key in by_key:
            raise AliasRegistryError(f"alias_collides_with_official_name: {entry.alias!r}")
        padded = f" {entry.key} "
        for key, ciks in by_key.items():
            if padded in f" {key} " and ciks - {entry.cik}:
                raise AliasRegistryError(f"alias_contained_in_other_registrant: {entry.alias!r} in {key!r} (ciks {sorted(ciks)})")

    def resolve_mentions(self, text: str) -> AliasResolution:
        if not isinstance(text, str):
            raise TypeError(f"text must be a str, got {type(text).__name__}")
        ambiguities: list[str] = []
        if len(text) > MAX_QUERY_CHARS:
            text = text[:MAX_QUERY_CHARS]
            ambiguities.append("input_truncated")
        folded = unicodedata.normalize("NFKC", text).casefold()
        tokens = _NON_ALNUM.sub(" ", folded).split()

        cands = []
        top = min(self._max_tokens, len(tokens))
        for n in range(1, top + 1):
            for i in range(len(tokens) - n + 1):
                key = " ".join(tokens[i:i + n])
                if key in self._official:
                    cands.append((i, i + n, key, "official_name", self._official[key], None))
                elif key in self._aliases:
                    a = self._aliases[key]
                    cands.append((i, i + n, key, "approved_alias", (a.cik,), a.alias_type))
        chosen = []
        for c in sorted(cands, key=lambda c: (-(c[1] - c[0]), c[0], c[2])):
            clash = [x for x in chosen if not (c[1] <= x[0] or c[0] >= x[1])]
            if not clash:
                chosen.append(c)
            elif not any(x[0] <= c[0] and c[1] <= x[1] for x in clash):
                ambiguities.append("overlapping_company_mentions")
                chosen.append(c)  # keep: the partially overlapping pair makes the result ambiguous
        chosen.sort(key=lambda c: (c[0], c[2]))

        mentions = [Mention(kind, key, ciks, atype) for _s, _e, key, kind, ciks, atype in chosen]
        name_ciks: list[int] = []
        candidates: list[int] = []
        for m in mentions:
            if len(m.ciks) > 1:
                ambiguities.append("ambiguous_company_name")
                candidates.extend(c for c in m.ciks if c not in candidates)
            elif m.ciks[0] not in name_ciks:
                name_ciks.append(m.ciks[0])

        num_ciks: list[int] = []
        for m in _CIK_RE.finditer(folded):
            cik = int(m.group(1))
            if cik in self._known_ciks:
                if cik not in num_ciks:
                    num_ciks.append(cik)
                    mentions.append(Mention("cik_number", str(cik), (cik,)))
            else:
                ambiguities.append("unknown_cik")
        if _BAD_CIK_RE.search(folded):
            ambiguities.append("malformed_cik")

        amb = tuple(dict.fromkeys(ambiguities))
        all_ciks = name_ciks + [c for c in num_ciks if c not in name_ciks]
        if name_ciks and num_ciks and set(name_ciks) != set(num_ciks):
            involved = tuple(dict.fromkeys(all_ciks + candidates))
            return AliasResolution("conflicting", (), involved, tuple(mentions), amb, ("numeric_cik_disagrees_with_name",))
        if amb:
            involved = tuple(dict.fromkeys(candidates + all_ciks))
            return AliasResolution("ambiguous", (), involved, tuple(mentions), amb, ("ambiguous_company_scope",))
        if len(all_ciks) >= 2:
            return AliasResolution("multiple", tuple(all_ciks), (), tuple(mentions), amb, ("multiple_distinct_companies",))
        if len(all_ciks) == 1:
            return AliasResolution("resolved", tuple(all_ciks), (), tuple(mentions), amb, ("single_company",))
        return AliasResolution("none", (), (), tuple(mentions), amb, ("no_company_mention",))


__all__ = [
    "REGISTRY_FORMAT", "REGISTRY_VERSION", "ALLOWED_ALIAS_TYPES", "AliasRegistryError", "ApprovedAlias",
    "AliasRegistry", "Mention", "AliasResolution", "CompanyAliasResolver", "normalize_key", "compute_checksum",
    "load_registry",
]
