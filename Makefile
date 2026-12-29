PYTHON ?= python3

.PHONY: test manifest check-manifest check

test:
	@if [ -d tests ]; then $(PYTHON) -m unittest discover -s tests -v; else echo "tests/ not present; skipping unittest suite"; fi
	$(PYTHON) scripts/laya_decisionbank_donor.py selftest
	$(PYTHON) scripts/fresh_compare.py metrics-selftest

manifest:
	$(PYTHON) scripts/build_manifest_sha256.py --root . --out MANIFEST.sha256 --json MANIFEST.json

check-manifest:
	$(PYTHON) scripts/build_manifest_sha256.py --root . --check

check:
	bash scripts/check_release.sh
