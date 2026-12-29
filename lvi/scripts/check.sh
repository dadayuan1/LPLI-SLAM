#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
for script in scripts/*.sh; do bash -n "$script"; done
python3 -B scripts/check_sources.py
python3 -B scripts/notices.py
python3 -B tests/dependency_integrity.py
python3 -B tests/test_rights.py
python3 -B tests/test_replay_frame.py
python3 -B tests/test_depth_wire.py
python3 -B tests/test_compare.py
python3 -B tests/test_defaults.py
python3 -B tests/loop_contract.py
python3 -B tests/test_stability.py
python3 -B - <<'PY'
import ast
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
for p in Path('.').rglob('*.py'):
    ast.parse(p.read_text(),filename=str(p))
print("Checked Python and shell syntax")
with TemporaryDirectory() as build:
    exe = Path(build)/'fusion_wait'
    subprocess.run([os.environ.get('CXX') or 'c++', '-std=c++17', '-Isrc/fast_lio/src',
                    'tests/fusion_wait.cpp', '-o', exe], check=True)
    subprocess.run([exe], check=True)
PY
