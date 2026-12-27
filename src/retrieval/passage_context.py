"""What a passage's own text leaves out: the heading it stands under, and the unit its section declares.

A filing is cut into passages, so "Sales in 2011 increased $275.8 million" loses "Flow Control Division Segment Results" from two
passages earlier, and "$530,000 of available borrowings" loses "(DOLLARS IN THOUSANDS)" from the top of the section.
`with_context` puts those lines, copied from the same filing, in front of the passage. Pure functions: no I/O, no model.
"""
from __future__ import annotations

import dataclasses
import re

PASSAGE_CONTEXT_VERSION = "passage_context_v2"
_UNIT_LABEL = "Unit stated for this section: "
_ITEM = re.compile(r"^## Item \w+", re.M)
# Only a unit declared for a whole section: right after the title of Item 7 or of the notes. "(in thousands)" over one table is not.
_UNIT = re.compile(r"(?:\bitem\s+7\b[^()]{0,40}management.{0,3}s\s+discussion[^()]{0,120}?operations|\bnotes\s+to\s+(?:the\s+)?(?:consolidated\s+)?financial\s+statements"
                   r"(?:\s+(?:for\s+the\s+(?:fiscal\s+)?years?\s+ended\s+)?(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},\s+\d{4}"
                   r"(?:\s*(?:,|and|\d{4}))*)?)"
                   r"[\s.:-]*\(([^()]{0,60}\bin\s+(?:thousands|millions)\b[^()]{0,120})\)", re.I)
_SMALL = frozenset("a an and as at by for from in of on or the to with vs".split())
_HEADING_REACH = 8  # passages; further down, the text has probably moved on
_NOT_A_HEADING = re.compile(r"^(?:#|at\s|as\s+of\s)|table\s+of\s+contents|^(?:part|item)\b|\b(?:inc|corp|corporation|company|ltd|llc|continued)\b\.?|[$%|]|\d{3}", re.I)


def _is_heading(line: str) -> bool:
    words = re.findall(r"[A-Za-z][\w'’&/-]*", line)
    return (2 <= len(words) <= 12 and len(line) <= 90 and line[-1] not in ".,;:-_" and words[-1].casefold() not in _SMALL and not _NOT_A_HEADING.search(line)
            and all(w[0].isupper() or w.casefold() in _SMALL for w in words))


def _notes(passages) -> dict[int, tuple[str | None, str | None]]:
    """id(passage) -> (heading, unit) in force where the passage begins. `passages`: one whole filing in document order."""
    notes, heading, seen, unit, previous = {}, None, 0, None, None
    for p in passages:
        if previous is not None and p.ordinal != previous + 1:
            heading = unit = None  # a gap: what applied before it may no longer apply
        previous = p.ordinal
        notes[id(p)] = (heading if heading and p.ordinal - seen <= _HEADING_REACH else None, unit)
        section_starts = [m.start() for m in _ITEM.finditer(p.text)]
        if section_starts:
            heading = unit = None
        last = p.text[section_starts[-1]:] if section_starts else p.text
        for match in _UNIT.finditer(last):
            unit = " ".join(match.group(1).split())
        for line in last.split("\n"):
            if (line := line.strip()) and _is_heading(line):
                heading, seen = line, p.ordinal
    return notes


def with_context(selected: list, filing: list) -> list:
    """`selected` passages with their heading and unit in front; `filing` holds every passage of the same filing."""
    by_document: dict[str, list] = {}
    for p in filing:
        by_document.setdefault(p.document_id, []).append(p)
    notes = {k: v for ps in by_document.values() for k, v in _notes(sorted(ps, key=lambda p: p.ordinal)).items()}
    out = []
    for p in selected:
        heading, unit = notes.get(id(p), (None, None))
        lines = ([f"Heading above this passage: {heading}"] if heading else []) + \
                ([_UNIT_LABEL + unit] if unit else [])
        out.append(dataclasses.replace(p, text="\n".join([*lines, p.text])) if lines else p)
    return out


_AMOUNT = re.compile(r"\$\s?(\d[\d,]*(?:\.\d+)?)(?![\d,]*\d)(?!\s*(?:hundred|thousand|million|billion|trillion|per\b|a\s+share|/))", re.I)


def _in_words(value: float) -> str:
    for size, word in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if value >= size:
            return f"${value / size:,.3f}".rstrip("0").rstrip(".") + f" {word}"
    return f"${value:,.0f}"


def unit_note(answer: str, cited: list) -> str:
    """A sentence saying what a bare amount in the answer stands for, when it is copied from a passage whose section declares its
    dollars in thousands or millions; "" when there is nothing to add. The model repeats such amounts as printed."""
    meaning: dict[str, dict[str, str]] = {}  # "thousands" / "millions" -> amount as printed -> in words
    for p in cited:
        first = p.text.split("\n", 2)[:2]
        unit = next((line[len(_UNIT_LABEL):] for line in first if line.startswith(_UNIT_LABEL)), None)
        if unit is None or not re.search(r"dollar|amount|\$|^in\s", unit, re.I):
            continue
        word = "thousands" if re.search(r"\bthousands\b", unit, re.I) else "millions"
        for amount in (m.group(1) for m in _AMOUNT.finditer(answer) if "." not in m.group(1) and m.group(1) != "1,000"  # the face value of one note
                       and re.search(rf"\$\s?{re.escape(m.group(1))}(?![\d,.]*\d)(?!\s*(?:thousand|million|billion))", p.text)):
            meaning.setdefault(word, {})[amount] = _in_words(float(amount.replace(",", "")) * (1e3 if word == "thousands" else 1e6))
    if len(meaning) != 1:
        return ""  # nothing to add, or two sections that count differently
    (word, amounts), = meaning.items()
    shown = ", ".join(f"${amount} stands for {words}" for amount, words in amounts.items())
    return f"Note: the filing states amounts in this section in {word}, so {shown}."


__all__ = ["PASSAGE_CONTEXT_VERSION", "unit_note", "with_context"]
