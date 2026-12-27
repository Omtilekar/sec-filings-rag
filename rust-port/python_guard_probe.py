"""JSON-lines equivalent of the Rust guard probe for fair process-level timing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.guards.input import check_input


for line in sys.stdin:
    row = json.loads(line)
    result = check_input(row["question"], max_length=2_000)
    print(json.dumps({"allowed": result.allowed, "reason_code": result.reason_code}, separators=(",", ":")), flush=True)
