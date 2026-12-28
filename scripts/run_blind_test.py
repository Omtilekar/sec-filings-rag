"""Run a fixed question set once through the full pipeline and grade it with rules fixed beforehand.

    python scripts/run_blind_test.py run   eval_datasets/blind_questions_v2.jsonl out.jsonl
    python scripts/run_blind_test.py grade eval_datasets/blind_questions_v2.jsonl out.jsonl

`run` uses the demo's settings and needs the full data, the index and Ollama. It can be stopped and restarted: finished
questions are never asked twice. `grade` needs only the two files. Grading:
- text: answered, and every `accept` pattern is in the answer;
- figure and ratio: answered, and a number in the answer is within 0.5% of `value`;
- no_answer: refused, or the reply says that it cannot tell.
Everything that does not pass is meant to be read by a person, not counted as wrong unseen.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALE = {"trillion": 1e12, "billion": 1e9, "million": 1e6, "thousand": 1e3}
NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(trillion|billion|million|thousand)?", re.I)
DECLINE = re.compile(r"\b(?:cannot|can't|can not|could not|unable to|do(?:es)? not (?:contain|mention|include|provide|state|specify|say|report|disclose|describe|identify)"
                     r"|did not|no (?:information|mention|evidence|indication|record)|not (?:mentioned|provided|available|stated|specified|disclosed|contain))", re.I)


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def numbers(text: str) -> list[float]:
    return [float(n.replace(",", "")) * SCALE.get(s.lower(), 1) for n, s in NUMBER.findall(text)]


def passes(question: dict, result: dict) -> bool:
    answered, answer = result["status"] == "answered", result["answer"] or ""
    if question["kind"] == "no_answer":
        return not answered and result["status"] != "error" or bool(DECLINE.search(answer))
    if not answered:
        return False
    if question["kind"] == "text":
        return all(re.search(p, answer, re.I) for p in question["accept"])
    return any(abs(n - question["value"]) <= 0.005 * question["value"] for n in numbers(answer))


def run(questions: list[dict], out: Path) -> None:
    sys.path.insert(0, str(ROOT))
    from scripts.demo import SETTINGS
    os.environ.update(SETTINGS, SAMPLE_DATA="false")
    from scripts.run_guard_ablation import COVERAGE_INVENTORY
    from src.api.dependencies import build_production_dependencies
    from src.api.scope import load_coverage_pairs
    from src.api.service import handle_query
    from src.config import load_settings
    from src.generation.provider import GenerationError

    done = {r["question_id"] for r in read(str(out))} if out.exists() else set()
    settings = load_settings()
    deps = build_production_dependencies(settings)
    try:
        if deps.scope_policy.coverage_pairs is None:
            deps.scope_policy.coverage_pairs = load_coverage_pairs(
                COVERAGE_INVENTORY, index_identity_hash=deps.dense_runtime.get("dense_index_identity_hash"))
        with out.open("a", encoding="utf-8", newline="\n") as f:
            for q in questions:
                if q["question_id"] in done:
                    continue
                start = time.perf_counter()
                row = {"question_id": q["question_id"], "status": "error", "reason_code": None, "answer": None, "citations": []}
                try:
                    r = handle_query(q["question_text"], max_length=settings.input_guard_max_length, generator=deps.generator,
                                     gazetteer=deps.gazetteer, registry=deps.registry, xbrl_index=deps.xbrl_index,
                                     scope_policy=deps.scope_policy, concept_resolver=deps.concept_resolver,
                                     ratio_calculator=deps.ratio_calculator, analytics=deps.analytics)
                    row.update(status=r.status, reason_code=r.reason_code, answer=r.answer, citations=list(r.citations or []))
                except GenerationError as exc:
                    row["reason_code"] = f"GenerationError: {exc}"
                row["seconds"] = round(time.perf_counter() - start, 1)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    finally:
        deps.close()


def grade(questions: list[dict], results: list[dict]) -> None:
    by_id = {r["question_id"]: r for r in results}
    total, passed = Counter(), Counter()
    for q in questions:
        r = by_id.get(q["question_id"])
        total[q["kind"]] += 1
        if r and passes(q, r):
            passed[q["kind"]] += 1
        else:
            print(f"{q['question_id']} {q['question_text']}\n   expected: {q['reference_answer']}\n   got: "
                  + (f"[{r['status']} {r['reason_code'] or ''}] {r['answer'] or ''}" if r else "not run"))
    for kind in total:
        print(f"{kind}: {passed[kind]} of {total[kind]}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 4 or sys.argv[1] not in ("run", "grade"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "run":
        run(read(sys.argv[2]), Path(sys.argv[3]))
    else:
        grade(read(sys.argv[2]), read(sys.argv[3]))
