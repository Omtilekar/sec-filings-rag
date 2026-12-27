"""Differentially compare the Python guard with the compiled Rust probe."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.guards.input import check_input


def main() -> int:
    root = Path(__file__).resolve().parent
    fixture = json.loads((root / "fixtures" / "guard_cases.json").read_text(encoding="utf-8"))
    binary = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "target" / "debug" / "guard-probe.exe"
    payload = "".join(json.dumps(row) + "\n" for row in fixture).encode()
    process = subprocess.run([str(binary)], input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    rust_rows = [json.loads(line) for line in process.stdout.decode().splitlines()]
    python_rows = [{"allowed": result.allowed, "reason_code": result.reason_code} for row in fixture for result in [check_input(row["question"], max_length=2000)]]
    if rust_rows != python_rows:
        for index, (python_row, rust_row) in enumerate(zip(python_rows, rust_rows, strict=False)):
            if python_row != rust_row:
                print(f"mismatch {index}: python={python_row} rust={rust_row}", file=sys.stderr)
        return 1
    print(f"guard parity: {len(fixture)} cases passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
