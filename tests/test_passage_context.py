"""Headings and section units put in front of a passage (src.retrieval.passage_context)."""
from dataclasses import dataclass

from src.retrieval.passage_context import unit_note, with_context


@dataclass(frozen=True)
class P:
    ordinal: int
    text: str
    document_id: str = "1_2019.htm"


FILING = [
    P(0, "## Item 7\n\nITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION AND RESULTS OF OPERATIONS\n(Dollars in thousands, except per share data)\nWe grew."),
    P(1, "Pump Division Results\nSales rose. The segment sells pumps."),
    P(2, "Sales in 2019 increased $5,000, or 4%."),
    P(3, "Cost of sales (in millions)\n## Item 8\n\nITEM 8. FINANCIAL STATEMENTS"),
    P(4, "Borrowings were $700."),
]


def _text(ordinal, filing=FILING):
    return with_context([filing[ordinal]], filing)[0].text


def test_heading_and_unit_carry_into_later_passages():
    assert _text(2) == ("Heading above this passage: Pump Division Results\nUnit stated for this section: Dollars in thousands, except per share data\n"
                        "Sales in 2019 increased $5,000, or 4%.")


def test_nothing_is_added_where_the_passage_states_it_or_after_the_section_ends():
    assert _text(0) == FILING[0].text
    assert _text(4) == FILING[4].text  # Item 8 has begun; "(in millions)" belonged to one line


def test_a_gap_or_a_long_distance_ends_what_applied():
    filing = [FILING[0], FILING[1], P(5, "Sales were $9.")]
    assert _text(2, filing) == "Sales were $9."
    filing = [P(0, "Pump Division Results\nSales rose."), *(P(i, "More text here.") for i in range(1, 12))]
    assert "Pump Division" in _text(8, filing) and "Pump Division" not in _text(9, filing)


def test_filings_are_not_mixed():
    other = P(3, "Sales were $9.", "2_2019.htm")
    assert with_context([other], [*FILING[:3], other])[0].text == other.text


def test_broken_or_ordinary_lines_are_not_headings():
    for line in ("At December", "Incorporated by", "Table of Contents", "We sell pumps to farms", "Acme Holdings, Inc.", "Total 1,234 5,678"):
        filing = [P(0, line + "\nText."), P(1, "Next.")]
        assert _text(1, filing) == "Next.", line


def _cited(text, unit="DOLLARS IN THOUSANDS, EXCEPT PER SHARE DATA"):
    return [P(1, f"Heading above this passage: Debt\nUnit stated for this section: {unit}\n{text}")]


def test_an_amount_copied_from_a_section_in_thousands_is_explained():
    note = unit_note("It could borrow $530,000 more [x].", _cited("had approximately $530,000 of available borrowings"))
    assert note == "Note: the filing states amounts in this section in thousands, so $530,000 stands for $530 million."
    assert unit_note("It owed $1,965.", _cited("owed $1,965 in", "In millions")).endswith("$1,965 stands for $1.965 billion.")


def test_every_cited_passage_is_covered_and_mixed_units_are_not_guessed():
    first, second = _cited("had $530,000 available")[0], _cited("borrowings of $1,140,000")[0]
    answer = "It had $530,000 available of $1,140,000."
    assert unit_note(answer, [first, second]).endswith("so $530,000 stands for $530 million, $1,140,000 stands for $1.14 billion.")
    assert unit_note(answer, [first, _cited("borrowings of $1,140,000", "In millions")[0]]) == ""


def test_no_note_when_the_amount_needs_none():
    assert not unit_note("It could borrow $530 million.", _cited("$530,000 of borrowings"))         # already converted
    assert not unit_note("It sold $12 million.", _cited("sold $12 million"))                          # the passage gives the unit
    assert not unit_note("Fees were $900.", _cited("borrowings of $530,000"))                         # not from this passage
    assert not unit_note("It paid $1.25 per share.", _cited("paid $1.25 per share"))
    assert not unit_note("It could borrow $530,000.", [P(1, "had $530,000 of available borrowings")])  # no unit declared
    assert not unit_note("It issued $5.", _cited("issued $5 of", "Shares in thousands"))


def test_a_unit_after_the_date_of_the_notes_and_the_face_value_of_one_note():
    filing = [P(0, "TARN, INC.\nNOTES TO CONSOLIDATED FINANCIAL STATEMENTS\nDECEMBER 31, 1999 (dollars in thousands, except share and per note data)\nText"), P(1, "The notes total $142,000.")]
    shown = with_context([filing[1]], filing)
    assert "\nUnit stated for this section: dollars in thousands, except" in shown[0].text
    assert unit_note("They total $142,000.", shown).endswith("$142,000 stands for $142 million.")
    assert not unit_note("Each has a face value of $1,000.", _cited("a principal amount of $1,000"))
