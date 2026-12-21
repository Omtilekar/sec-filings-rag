"""B7u4 - read-only catalogue search and coverage display for the opt-in `workbench_v1` mode.

A search result is a CANDIDATE LIST for a human to click: it is not an identity, not an execution authority and never auto-selected. The authoritative
validator (`ContractEngine`) is unchanged and still decides what can run. Pure and side-effect free apart from reading its two files once.

Safety model
------------
* Searchable: official registrant names only (alias types `official_name` / `former_legal_name`, SEC-submissions provenance). The legacy `verified_short_name` /
  `legal_name_variant` entries (no independent reviewer) and every quarantined seed are never returned or promoted.
* Matching: NFKC/casefold whole-token containment (`aliases.normalize_key`); no fuzzy match, suffix stripping, common-word selection or first-match.
  A CIK whose name is shared with other CIKs lists ALL of them and a warning.
* Coverage is three-valued (present | absent | unverified) and SEPARATE per source: dense indexed chunks (CIK and CIK x FY), XBRL submissions and XBRL facts
  (CIK level). Exact (CIK, FY, tag) fact eligibility is only checked when a task runs. Dense coverage fails closed to `unverified` unless the inventory is
  complete, its pair hash verifies, and its index identity AND table version equal the RUNNING index's (supplied by `identity_probe`).
* Nothing here says a filing exists, evidence is sufficient or a question is answerable.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from collections import defaultdict
from pathlib import Path


MAX_RESULTS = 20
MAX_QUERY_CHARS = 100
MIN_QUERY_CHARS = 2
MAX_OTHER_NAMES = 3
MAX_SHARED_LISTED = 5
SEARCHABLE_TYPES = frozenset({"official_name", "former_legal_name"})
NARRATIVE_WINDOW = (1993, 2020)
CATALOGUE_FORMAT = "group3-entity-catalogue"
INVENTORY_FORMAT = "group3-dense-coverage-inventory"
LABEL = "official registrant name from SEC XBRL submissions (not independently reviewed)"
DENSE_NOTE = "Counts indexed chunks in the dense index only. It does not show that a filing exists, that evidence is sufficient or that a question can be answered."


# Deliberately NOT imported from src.router.*: the live API must not reach the alias/catalogue build machinery (static guards pin that). These two are exact local copies;
# tests/test_b7u4_workbench_contract.py asserts they stay identical to `aliases.normalize_key` and `catalogue.COMMON_WORDS`.
_NON_ALNUM = re.compile(r"[\W_]+")
COMMON_WORDS = frozenset({
    "apple", "target", "visa", "gap", "oracle", "amazon", "tesla", "chevron", "nike", "adobe", "meta", "intel",
    "ford", "square", "box", "block", "match", "best", "general", "national", "american", "united", "first",
    "capital", "global", "energy", "health", "delta", "alpha", "summit", "pioneer", "frontier", "sun", "sunrise",
})


def normalize_key(text: str) -> str:
    return _NON_ALNUM.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def _catalogue_checksum(doc) -> str:
    cov = {str(c): [v.get("dense"), v.get("xbrl_submissions"), v.get("xbrl_facts")] for c, v in sorted(doc["coverage"].items(), key=lambda kv: int(kv[0]))}
    return hashlib.sha256(json.dumps([doc["aliases"], cov], sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _pairs_checksum(pairs) -> str:
    return hashlib.sha256(json.dumps(pairs, separators=(",", ":")).encode("utf-8")).hexdigest()


class WorkbenchCatalogue:
    def __init__(self, *, ok: bool, problems: list, catalogue_checksum: str | None = None, snapshot_date: str | None = None):
        self.ok, self.problems = ok, list(problems)
        self.catalogue_checksum, self.snapshot_date = catalogue_checksum, snapshot_date
        self._keys: dict[str, set] = {}
        self._tokens: dict[str, set] = defaultdict(set)
        self._names: dict[int, list] = {}
        self._risk: dict[int, bool] = {}
        self._xbrl: dict[int, tuple] = {}
        self._dense: dict[int, dict] = {}
        self._inventory_header: dict = {}
        self._inventory_reasons: list = ["inventory not loaded"]
        self._known_ciks = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_documents(cls, catalogue_doc, inventory_doc=None, *, identity_probe=None, known_ciks=None) -> "WorkbenchCatalogue":
        problems: list[str] = []
        try:
            if catalogue_doc.get("format") != CATALOGUE_FORMAT:
                problems.append("catalogue format mismatch")
            elif _catalogue_checksum(catalogue_doc) != catalogue_doc.get("checksum"):
                problems.append("catalogue checksum mismatch")
        except (AttributeError, KeyError, TypeError, ValueError):
            problems.append("catalogue unreadable")
        if problems:
            wb = cls(ok=False, problems=problems)
            wb._set_inventory(None, identity_probe)
            return wb
        wb = cls(ok=True, problems=[], catalogue_checksum=catalogue_doc["checksum"], snapshot_date=catalogue_doc.get("snapshot_date"))
        wb._known_ciks = frozenset(int(c) for c in known_ciks) if known_ciks is not None else None
        for a in catalogue_doc["aliases"]:
            if a.get("status") == "quarantined" or a.get("alias_type") not in SEARCHABLE_TYPES or not a.get("ciks"):
                continue
            key = a["key"]
            ciks = tuple(sorted(int(c) for c in a["ciks"]))
            wb._keys[key] = set(ciks)
            for tok in key.split():
                wb._tokens[tok].add(key)
            lookup_cik = int((a.get("provenance", {}).get("lookup") or {}).get("cik", ciks[0]))
            rng = a.get("observed_fy_range")
            wb._names.setdefault(lookup_cik, []).append({"name": a["literal"], "key": key, "type": a["alias_type"], "observed_fy_range": rng, "ciks": ciks})
            wb._risk[lookup_cik] = wb._risk.get(lookup_cik, False) or bool(a.get("common_word_risk"))
        for c, v in catalogue_doc["coverage"].items():
            wb._xbrl[int(c)] = (v.get("xbrl_submissions", "unverified"), v.get("xbrl_facts", "unverified"))
        wb._set_inventory(inventory_doc, identity_probe)
        return wb

    @classmethod
    def load(cls, catalogue_path, inventory_path, **kw) -> "WorkbenchCatalogue":
        try:
            cdoc = json.loads(Path(catalogue_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls(ok=False, problems=["catalogue file unreadable"])
        try:
            idoc = json.loads(Path(inventory_path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            idoc = None
        return cls.from_documents(cdoc, idoc, **kw)

    def _set_inventory(self, doc, probe) -> None:
        """Validates the dense inventory; any doubt -> every dense state is `unverified` (never a stale `absent`)."""
        reasons: list[str] = []
        self._dense = {}
        header = {}
        if not isinstance(doc, dict):
            reasons.append("dense inventory missing or unreadable")
        else:
            header = {k: doc.get(k) for k in ("index_identity_hash", "table_version", "table_fingerprint_sha256", "row_count_manifest", "rows_scanned", "pairs_sha256")}
            if doc.get("format") != INVENTORY_FORMAT:
                reasons.append("inventory format mismatch")
            if doc.get("complete") is not True:
                reasons.append("inventory is not a complete enumeration")
            pairs = doc.get("pairs")
            try:
                if not isinstance(pairs, list) or _pairs_checksum(pairs) != doc.get("pairs_sha256"):
                    reasons.append("inventory pair hash mismatch")
            except (TypeError, ValueError):
                reasons.append("inventory pair hash mismatch")
            running = None
            if probe is not None:
                try:
                    running = probe()
                except Exception:  # noqa: BLE001 - any probe failure is simply "cannot verify"
                    running = None
            if not isinstance(running, dict) or not running.get("index_identity_hash") or running.get("table_version") is None:
                reasons.append("running index identity/version unavailable")
            else:
                if running["index_identity_hash"] != doc.get("index_identity_hash"):
                    reasons.append("index identity differs from the running index")
                if running["table_version"] != doc.get("table_version"):
                    reasons.append("table version differs from the running index")
                if "row_count" in running:       # the real probe always reports it (None when unreadable); fake probes that omit the key skip this check
                    expected = doc.get("row_count_manifest")
                    if running["row_count"] is None:
                        reasons.append("running index row count unavailable")
                    elif expected is None:
                        reasons.append("inventory has no row count to compare with the running index")
                    elif running["row_count"] != expected:
                        reasons.append("row count differs from the running index")
            if not reasons:
                for c, y, k in pairs:
                    self._dense.setdefault(int(c), {})[int(y)] = int(k)
        self._inventory_header, self._inventory_reasons = header, reasons

    @property
    def inventory_fresh(self) -> bool:
        return not self._inventory_reasons

    def identity(self) -> dict:
        return {"catalogue_ok": self.ok, "catalogue_problems": list(self.problems), "catalogue_checksum": self.catalogue_checksum, "snapshot_date": self.snapshot_date,
                "inventory": {"fresh": self.inventory_fresh, "reasons": list(self._inventory_reasons), **{k: v for k, v in self._inventory_header.items() if k != "pairs_sha256"}}}

    # ------------------------------------------------------------------ coverage
    def coverage(self, cik: int, fy: int | None = None) -> dict:
        cik = int(cik)
        fresh = self.inventory_fresh
        years = self._dense.get(cik, {}) if fresh else {}
        dense = {"basis": DENSE_NOTE, "inventory_fresh": fresh}
        if not fresh:
            dense.update(cik_state="unverified", fy_state="unverified" if fy is not None else None, reasons=list(self._inventory_reasons), indexed_chunks=None, fiscal_years=None)
        else:
            dense.update(cik_state="present" if years else "absent", indexed_chunks=sum(years.values()) if years else 0, fiscal_years=sorted(years)[:40], reasons=[])
            if fy is None:
                dense["fy_state"] = None
            elif fy in years:
                dense["fy_state"] = "present"
            else:
                dense["fy_state"] = "absent"
                if not (NARRATIVE_WINDOW[0] <= fy <= NARRATIVE_WINDOW[1]):
                    dense["note"] = f"fiscal year {fy} is outside the indexed window {NARRATIVE_WINDOW[0]}-{NARRATIVE_WINDOW[1]}"
            dense["fy_indexed_chunks"] = years.get(fy) if fy is not None else None
        sub, facts = self._xbrl.get(cik, ("absent", "absent")) if self.ok else ("unverified", "unverified")
        basis = "CIK-level, from the catalogue's XBRL snapshot; says nothing about a fiscal year or tag"
        return {"cik": cik, "fiscal_year": fy, "dense": dense, "xbrl_submissions": {"state": sub, "basis": basis}, "xbrl_facts": {"state": facts, "basis": basis},
                "exact_fact_eligibility": "checked only when the task is run", "catalogue_checksum": self.catalogue_checksum}

    # ------------------------------------------------------------------ search
    def _candidate(self, cik: int, rank: int) -> dict:
        names = self._names.get(cik, [])
        current = sorted((n for n in names if n["type"] == "official_name"), key=lambda n: n["name"])
        display = (current or sorted(names, key=lambda n: (-(n["observed_fy_range"] or [0, 0])[1], n["name"])))[0]
        others = [n for n in sorted(names, key=lambda n: (-(n["observed_fy_range"] or [0, 0])[1], n["name"])) if n["name"] != display["name"]][:MAX_OTHER_NAMES]
        shared = sorted({c for n in names for c in n["ciks"]} - {cik})
        return {
            "cik": cik, "name": display["name"], "identified": True, "match_rank": rank,
            "other_names": [{"name": n["name"], "type": n["type"], "observed_fy_range": n["observed_fy_range"]} for n in others],
            "provenance": {"label": LABEL, "snapshot_date": self.snapshot_date, "observed_fy_range": display["observed_fy_range"], "reviewed": False},
            "shared_name": bool(shared), "shared_with": shared[:MAX_SHARED_LISTED], "shared_with_total": len(shared), "common_word_risk": self._risk.get(cik, False),
            "accepted_by_validator": (cik in self._known_ciks) if self._known_ciks is not None else None,
            "coverage": self.coverage(cik),
        }

    def search(self, q) -> dict:
        base = {"query": q if isinstance(q, str) else "", "candidates": [], "truncated": False, "notices": [], "catalogue": self.identity(),
                "authority": "Candidates are suggestions only. Choose one yourself; the scoped task validator decides what can run."}
        if not self.ok:
            base["notices"].append("catalogue unavailable; enter a CIK number manually (it is validated when you preview)")
            return base
        if not isinstance(q, str) or len(q.strip()) < MIN_QUERY_CHARS:
            base["notices"].append(f"type at least {MIN_QUERY_CHARS} characters")
            return base
        if len(q) > MAX_QUERY_CHARS:
            base["notices"].append(f"query longer than {MAX_QUERY_CHARS} characters was not searched")
            return base
        text = q.strip()
        if text.isdigit() and len(text) <= 10:
            cik = int(text)
            if cik in self._names:
                base["candidates"] = [self._candidate(cik, 0)]
            elif cik > 0:
                cov = self.coverage(cik)
                if cov["dense"]["cik_state"] == "present":
                    base["candidates"] = [{"cik": cik, "name": None, "identified": False, "match_rank": 0, "provenance": None, "shared_name": False, "shared_with": [],
                                           "common_word_risk": False, "accepted_by_validator": (cik in self._known_ciks) if self._known_ciks is not None else None, "coverage": cov}]
                    base["notices"].append(f"CIK {cik} has indexed chunks, but no registrant name is identified in the catalogue (indexed metadata only; registrant identity not verified by this catalogue; "
                                           "not currently executable here). No name is shown or guessed")
                else:
                    base["notices"].append(f"CIK {cik} is not in the catalogue (dense coverage: {cov['dense']['cik_state']}); it can still be entered manually and is validated at preview")
            return base
        key = normalize_key(text)
        toks = key.split()
        if not toks:
            base["notices"].append("no searchable characters")
            return base
        if key in COMMON_WORDS:
            base["notices"].append(f"“{key}” is also an ordinary word and may match unrelated registrants; check the name and CIK before choosing")
        sets = [self._tokens.get(t) for t in toks]
        if any(s is None for s in sets):
            return base
        cand = set.intersection(*sorted(sets, key=len))
        needle = f" {key} "
        best: dict[int, int] = {}
        for k in cand:
            hay = f" {k} "
            if needle not in hay:
                continue
            rank = 0 if k == key else 1 if k.startswith(key + " ") else 2
            for c in self._keys[k]:
                if rank < best.get(c, 9):
                    best[c] = rank
        ordered = sorted(best.items(), key=lambda kv: (kv[1], self._display_name(kv[0]), kv[0]))
        base["truncated"] = len(ordered) > MAX_RESULTS
        base["candidates"] = [self._candidate(c, r) for c, r in ordered[:MAX_RESULTS]]
        if base["truncated"]:
            base["notices"].append(f"showing the first {MAX_RESULTS} of {len(ordered)} matches; refine the name")
        return base

    def _display_name(self, cik: int) -> str:
        names = self._names.get(cik, [])
        cur = sorted((n["name"] for n in names if n["type"] == "official_name"))
        return (cur or sorted(n["name"] for n in names) or [""])[0]


class LazyWorkbenchCatalogue:
    """Loads the files once, on first use, under a lock (never per keystroke), and keeps the result for the process lifetime."""

    def __init__(self, loader):
        self._loader, self._value, self._lock = loader, None, threading.Lock()

    def resolve(self) -> WorkbenchCatalogue:
        if self._value is None:
            with self._lock:
                if self._value is None:
                    try:
                        self._value = self._loader()
                    except Exception:  # noqa: BLE001 - a broken catalogue disables search, never the executor
                        self._value = WorkbenchCatalogue(ok=False, problems=["catalogue failed to load"])
                        self._value._set_inventory(None, None)
        return self._value


__all__ = ["WorkbenchCatalogue", "LazyWorkbenchCatalogue", "MAX_RESULTS", "MAX_QUERY_CHARS", "SEARCHABLE_TYPES"]
