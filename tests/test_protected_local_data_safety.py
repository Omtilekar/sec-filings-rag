"""Routine split checks must not read the protected TEST payload or its parent."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.local_data
@pytest.mark.skipif(not (ROOT / 'results/phase_2_4_dev.json').is_file(), reason='local DEV artifacts unavailable')
def test_local_split_checks_do_not_open_protected_content():
    code = r"""
import os, sys
from pathlib import Path
root = Path.cwd()
blocked = {(root / p).resolve() for p in (
    'artifacts/eval/phase_2_4_test.json', 'results/phase_2_3_evaluation_dataset.json')}
def audit(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        if Path(os.fsdecode(args[0])).resolve() in blocked:
            raise PermissionError('protected evaluation data opened')
sys.addaudithook(audit)
import pytest
raise SystemExit(pytest.main(['-q', '-p', 'no:cacheprovider',
    'tests/test_dev_test_split.py::test_real_split_artifacts',
    'tests/test_evaluation_dataset.py::test_real_dataset_schema_and_provenance']))
"""
    result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '2 passed' in result.stdout
