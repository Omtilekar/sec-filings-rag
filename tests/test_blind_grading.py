"""The blind test's grading rules, on made-up answers."""
import pytest

from scripts.run_blind_test import passes


def got(answer=None, status="answered"):
    return {"status": status, "answer": answer}


@pytest.mark.parametrize("question, result, ok", [
    ({"kind": "text", "accept": ["industrial", "construction"]}, got("Industrial and Construction."), True),
    ({"kind": "text", "accept": ["industrial", "construction"]}, got("Industrial only."), False),
    ({"kind": "text", "accept": ["industrial"]}, got(status="refused"), False),
    ({"kind": "figure", "value": 5871594000}, got("$5,871,594,000 [1]"), True),
    ({"kind": "figure", "value": 5871594000}, got("about $5.87 billion"), True),
    ({"kind": "figure", "value": 5871594000}, got("$5,127,427,000"), False),
    ({"kind": "figure", "value": 103270000}, got("a loss of ($103.3 million)"), True),
    ({"kind": "ratio", "value": 1.8084}, got("1.81 times"), True),
    ({"kind": "ratio", "value": 1.8084}, got("1.9 times"), False),
    ({"kind": "no_answer"}, got(status="refused"), True),
    ({"kind": "no_answer"}, got(status="error"), False),
    ({"kind": "no_answer"}, got("The passages do not mention any hotels."), True),
    ({"kind": "no_answer"}, got("Kirby operated 12 hotels."), False),
])
def test_grading(question, result, ok):
    assert passes(question, result) is ok
