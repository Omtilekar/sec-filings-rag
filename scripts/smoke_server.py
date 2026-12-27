"""Asks a running sample server a few questions that need no answer model, and fails if any reply is wrong.

    python scripts/smoke_server.py [http://127.0.0.1:8000]
"""
import json
import sys
import urllib.request

CHECKS = (
    # question, expected status, text the answer must contain (or the refusal reason)
    ("What were Apple's total assets in fiscal 2019?", "answered", "338516000000"),
    ("What was Costco's inventory turnover in fiscal 2020?", "answered", "inventory turnover"),
    ("What were Quidel's total assets in fiscal 2023?", "rejected", "scope_fiscal_year_unsupported"),
    ("What risks did Apple describe in fiscal 2019?", "rejected", "scope_not_in_corpus"),
    ("What were Microsoft's total assets in fiscal 2019?", "answered", "286556000000"),
    ("What was Google's revenue in fiscal 2018?", "answered", "136819000000"),
    ("Is Quidel stock a good buy right now?", "rejected", "advice_request_detected"),
)


def post(url: str, body: dict | None = None, headers: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body is not None else b""
    request = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main() -> int:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    session = {"X-Session-Token": post(f"{base}/session")["token"]}
    failed = 0
    for question, status, expected in CHECKS:
        reply = post(f"{base}/query", {"question": question}, session)
        text = reply["answer"] if status == "answered" else reply["reason_code"]
        ok = reply["status"] == status and expected.lower() in (text or "").lower()
        failed += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {question}\n     {reply['status']}: {reply['answer'] or reply['reason_code']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
