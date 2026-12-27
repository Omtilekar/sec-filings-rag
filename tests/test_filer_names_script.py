"""Name extraction rules of scripts/build_filer_names.py, on made-up filings."""
from collections import Counter

import pytest

from scripts.build_filer_names import (abbreviated_name, addressee_name, auditor_name, brand_name, choose, clean, defined_name, header_name, item_1_name,
                                       new_name, referred_name, statement_name, subject_name)


@pytest.mark.parametrize("text,name", [
    ('ITEM 1. BUSINESS\nMapleton Learning Systems, Inc. ("the Company" or "Mapleton") provides tutoring.', "Mapleton Learning Systems, Inc."),
    ('ITEM 1. BUSINESS\nGENERAL\nThe Ostrander Corporation (the "Registrant") was formed in 1920.', "Ostrander Corporation"),
    ('Item 1. Business.\n(a) General development of business. Tarn Gas, L.P. (the "Partnership") owns pipes.', "Tarn Gas, L.P."),
    ('ITEM 1. BUSINESS\nGeneral Lantern Corporation (the "Company") makes lamps.', "General Lantern Corporation"),
    ('ITEM 1. BUSINESS\nOn May 3, 1999, Tarn Corp. (the "Company") was sold.', None),
    ("ITEM 1. BUSINESS\nWe make lamps.", None),
])
def test_item_1(text, name):
    assert item_1_name(text) == name


def test_auditor():
    assert auditor_name("We have audited the accompanying consolidated balance sheets of Tarn Mills, Inc. and subsidiaries as of May 1") == "Tarn Mills, Inc."
    assert auditor_name("We have audited the balance sheets of the companies listed") is None


def test_other_places():
    assert abbreviated_name('ITEM 1. BUSINESS\nTarn Realty Limited Partnership-V ("TRLP-V") was formed in 1983. TRLP-V owns. TRLP-V rents. TRLP-V sells.') == "Tarn Realty Limited Partnership-V"
    assert abbreviated_name('ITEM 1. BUSINESS\nTarn Bank Corp. ("TBC") lent money.') is None  # the abbreviation is not the filing's own subject
    assert subject_name("ITEM 1. BUSINESS\nOstrander Mills, Inc. was incorporated in Ohio.") == "Ostrander Mills, Inc."
    assert statement_name("OSTRANDER MILLS, INC. AND SUBSIDIARIES\nCONSOLIDATED BALANCE SHEETS\nAssets") == "OSTRANDER MILLS, INC."
    assert new_name("In 1999 the Company changed its name to Tarn Networks, Inc. and moved.") == "Tarn Networks, Inc."
    assert brand_name("Item 1. Business\nTarnex is a leading provider of lamps." + " Tarnex sells lamps." * 6) == "Tarnex"
    assert brand_name("Item 1. Business\nTarnex is a leading provider of lamps.") is None


@pytest.mark.parametrize("name", ["Limited Partnership", "Operating Partnership", "General Partner", "Nature of Business Tarn Corp.", "On May 3, 1999, Tarn Corp."])
def test_not_names(name):
    assert clean(name) is None


def test_choice():
    assert choose({"item_1": Counter({"tarn": 1, "tarn mills": 1}), "auditor": Counter({"tarn mills": 1})}) == ["tarn mills"]
    assert choose({"item_1": Counter({"tarn": 1}), "auditor": Counter({"other": 1})}) == ["tarn"]
    assert choose({"renamed": Counter({"tarn": 1})}) == []                                  # not reliable alone
    assert choose({"brand": Counter({"tarnex": 5}), "subject": Counter({"tarn": 1})}) == ["tarn"]
    assert choose({"brand": Counter({"tarnex": 1})}) == [] and choose({"brand": Counter({"tarnex": 2})}) == ["tarnex"]


def test_names_around_the_statements():
    page = "TARN MILLS, INC. AND SUBSIDIARIES\nsome text\n"
    assert header_name(page * 3) == "TARN MILLS, INC."
    assert header_name(page * 2) is None                                        # not a running header
    assert header_name(page * 4 + "OSTRANDER CORP.\nmore text\n" * 3) is None   # two names, no clear one
    assert addressee_name("To the Board of Directors and Stockholders of Tarn Mills, Inc.: We have audited") == "Tarn Mills, Inc."
    assert addressee_name("To the extent that sales fall, we will close stores.") is None
    assert referred_name('The terms "Company," "we" and "us" refer to Tarn Mills Corp. and its subsidiaries.') == "Tarn Mills Corp."
    assert defined_name('It was bought by Tarn Mills, Inc., a Delaware corporation (the "Company").') == "Tarn Mills, Inc."


@pytest.mark.parametrize("name,expected", [
    ("Directors, Tarn Mills Corporation", "Tarn Mills Corporation"),
    ("NOTES TO CONSOLIDATED FINANCIAL STATEMENTS--CONTINUED TARN MILLS, INC.", "TARN MILLS, INC."),
    ("PART II TARN MILLS, INC.", "TARN MILLS, INC."),
    ("General Partners of Tarn Realty Fund", "Tarn Realty Fund"),
    ("A39 TARN Incorporated", "TARN Incorporated"),
    ("Consolidated Tarn, Inc.", "Consolidated Tarn, Inc."),   # the first word is part of the name
    ("Item 1. BUSINESS Tarn Mills, Inc.", None),
    ("Agreement of Limited Partnership of the Partnership", None),
])
def test_headings_are_not_part_of_the_name(name, expected):
    assert clean(name) == expected


def test_choice_drops_a_heading_that_ran_into_the_name():
    assert choose({"item_1": Counter({"general tarn mills": 2}), "header": Counter({"tarn mills": 1})}) == ["tarn mills"]
    assert choose({"item_1": Counter({"general tarn mills": 2})}) == ["general tarn mills"]
