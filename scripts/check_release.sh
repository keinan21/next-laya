#!/usr/bin/env bash
# Next-Laya CPU release check (no GPU, no network, no HF token).
# Runs unit tests (if tests/ exists), in-script selftests, pure-CPU JEV helper
# tests, and the release checksum ledger verification.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"

echo "==> [1/5] unittest suite (tests/)"
if [ -d tests ]; then
  "$PYTHON" -m unittest discover -s tests -v
else
  echo "SKIP: tests/ directory not present yet (expected before final tests lane lands)"
fi

echo "==> [2/5] laya_decisionbank_donor.py selftest (pure CPU)"
"$PYTHON" scripts/laya_decisionbank_donor.py selftest

echo "==> [3/5] fresh_compare.py metrics-selftest (pure CPU)"
"$PYTHON" scripts/fresh_compare.py metrics-selftest

echo "==> [4/5] JEV pure-CPU unit tests"
if [ -f scripts/test_jev_kaggle_two_gpu.py ]; then
  (cd scripts && "$PYTHON" -m unittest test_jev_kaggle_two_gpu -v)
else
  echo "SKIP: scripts/test_jev_kaggle_two_gpu.py missing"
fi
if [ -f scripts/test_jev_next_laya_engine.py ]; then
  if "$PYTHON" -c "import decision_index" >/dev/null 2>&1; then
    (cd scripts && "$PYTHON" -m unittest test_jev_next_laya_engine -v)
  else
    echo "SKIP: scripts/test_jev_next_laya_engine.py requires Decision Index kit 0.3 (decision_index) not installed"
  fi
else
  echo "SKIP: scripts/test_jev_next_laya_engine.py missing"
fi

echo "==> [5/5] release manifest verification"
if [ ! -f MANIFEST.sha256 ]; then
  echo "FAIL: MANIFEST.sha256 not found; generate it with: python3 scripts/build_manifest_sha256.py --root ." >&2
  exit 1
fi
"$PYTHON" scripts/build_manifest_sha256.py --root . --check

echo "check_release: PASS"
