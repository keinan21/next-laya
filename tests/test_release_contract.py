"""Release-contract tests: manifests, stats outputs, docs, and HF card invariants."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path: Path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class AuditManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit_path = ROOT / "data" / "manifests" / "audit.json"
        cls.audit = read_json(cls.audit_path)

    def test_schema_counts_and_file_entries(self):
        audit = self.audit
        self.assertEqual(audit["schema"], "next-laya-manifest-audit/1")
        self.assertEqual(
            audit["counts"],
            {
                "manifest_files": 66,
                "rows_total": 29284,
                "labeled_total": 29194,
                "unlabeled_total": 90,
            },
        )
        files = audit["files"]
        self.assertIsInstance(files, dict)
        self.assertEqual(len(files), 66)
        total_rows = total_labeled = total_unlabeled = 0
        for name, entry in files.items():
            with self.subTest(file=name):
                self.assertTrue(name.endswith(".jsonl"))
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertIsInstance(entry["bytes"], int)
                self.assertGreater(entry["bytes"], 0)
                for key in ("dataset", "split", "task"):
                    self.assertTrue(entry.get(key))
                self.assertIsInstance(entry["rows"], int)
                self.assertIsInstance(entry["labeled"], int)
                self.assertIsInstance(entry["unlabeled"], int)
                self.assertEqual(entry["rows"], entry["labeled"] + entry["unlabeled"])
            total_rows += entry["rows"]
            total_labeled += entry["labeled"]
            total_unlabeled += entry["unlabeled"]
        self.assertEqual(total_rows, 29284)
        self.assertEqual(total_labeled, 29194)
        self.assertEqual(total_unlabeled, 90)

    def test_pinned_provenance_revisions_and_licenses(self):
        prov = self.audit["provenance"]
        expected = {
            "decisiongator": ("ad0e4142c3757bdba0e97eaeb151d90b905ddd80", "cc0-1.0"),
            "tamarillo_routing": ("b19e6f4491ba9ecb04ff37bf66b74fe11a162332", "apache-2.0"),
            "tamarillo_refusal": ("3fc9860067002db91f5365f37d2b99876a7cf78b", "apache-2.0"),
            "chris0035": ("8ae6eacf87707cfefc62ee9b42893d31bea6d857", "cc-by-4.0"),
            "delvix": (
                "686a5d58ca86ee4354fc1a09ec3d59f4be5bbca2",
                "other (Delvix Research Non-Commercial v1.0 + DRL 1.1)",
            ),
            "liveqa": ("28349f827703d2230854ae703912b52d6e38d7ae", "cc0-1.0"),
        }
        for name, (revision, license_name) in expected.items():
            with self.subTest(dataset=name):
                entry = prov[name]
                self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$")
                self.assertEqual(entry["revision"], revision)
                self.assertEqual(entry["license"], license_name)
        for name, entry in prov.items():
            with self.subTest(all_revision=name):
                self.assertRegex(entry["revision"], r"^[0-9a-f]{40}$")

    def test_local_manifest_files_match_audit_when_present(self):
        base = ROOT / "data" / "manifests"
        jsonl = sorted(base.glob("*.jsonl"))
        if not jsonl:
            self.skipTest(
                "data/manifests/*.jsonl not present (gitignored; rebuild via "
                "scripts/build_manifests.py from pinned raw files)"
            )
        files = self.audit["files"]
        self.assertEqual(len(jsonl), 66)
        for name, entry in files.items():
            path = base / name
            with self.subTest(file=name):
                self.assertTrue(path.is_file(), f"missing local manifest {name}")
                data = path.read_bytes()
                self.assertEqual(len(data), entry["bytes"])
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])


class FreshCompareV3ContractTests(unittest.TestCase):
    BASE = ROOT / "results-summary" / "v3-fresh-compare"

    def test_manifest(self):
        manifest = read_json(self.BASE / "manifest.json")
        self.assertEqual(
            set(manifest),
            {"kernel", "kernel_version", "dataset", "protocol", "arms", "run_ft", "note", "audit"},
        )
        self.assertIs(manifest["run_ft"], False)
        self.assertEqual(
            list(manifest["arms"]),
            ["arm2-transfer", "laya-zs", "julia-zs", "bekko-zs"],
        )
        self.assertEqual(
            manifest["arms"]["laya-zs"],
            "convaiinnovations/laya-multilingual@d271d5625fc09acfb6e28398584275fdbec9134f",
        )
        self.assertEqual(
            manifest["arms"]["julia-zs"],
            "SupersonicLabs/Julia-1@9c4e0c5870f7841fb74a23033eab723b3fea7bd7",
        )
        self.assertEqual(
            manifest["arms"]["bekko-zs"],
            "hotchpotch/bekko-system-one-v0-68m@ab7685f23e5edbc1acb12ced4f2c4e12591efa69",
        )
        self.assertEqual(manifest["kernel"], "muhammadyusufsintara/next-laya-fresh-compare-zs")
        self.assertEqual(manifest["kernel_version"], 2)
        self.assertIsInstance(manifest["audit"], str)
        self.assertTrue(manifest["audit"])

    def test_summary_schema_counts_and_methods(self):
        summary = read_json(self.BASE / "stats" / "summary.json")
        self.assertEqual(
            set(summary),
            {
                "generated_by", "provenance", "data_validation", "methods",
                "model_summary", "model_runtime", "baseline_results",
                "global_multiple_testing", "caveats",
            },
        )
        dv = summary["data_validation"]
        self.assertEqual(dv["expected_rows"], 29284)
        self.assertEqual(dv["expected_labeled"], 29194)
        self.assertEqual(dv["expected_cells"], 66)
        self.assertEqual(dv["expected_datasets"], 6)
        self.assertEqual(
            sorted(dv["models"]),
            ["arm2-transfer", "bekko-zs", "julia-zs", "laya-zs"],
        )
        self.assertEqual(len(dv["observed"]), 4)
        for model, obs in dv["observed"].items():
            with self.subTest(model=model):
                self.assertEqual(obs["rows"], 29284)
                self.assertEqual(obs["labeled"], 29194)
                self.assertEqual(obs["cells"], 66)
        self.assertEqual(len(summary["model_summary"]), 28)
        self.assertEqual(
            sorted({row["model"] for row in summary["model_summary"]}),
            ["arm2-transfer", "bekko-zs", "julia-zs", "laya-zs"],
        )
        self.assertEqual(len({row["scope"] for row in summary["model_summary"]}), 7)
        self.assertEqual(
            sorted(summary["baseline_results"]),
            ["bekko-zs", "julia-zs", "laya-zs"],
        )
        self.assertEqual(summary["global_multiple_testing"]["n_tests"], 198)
        for key in ("cell_test", "paired_ci", "multiple_testing", "cluster_bootstrap_ci", "pareto"):
            self.assertIn(key, summary["methods"])

    def test_csv_row_counts(self):
        base = self.BASE
        arm2 = csv_rows(base / "zs-arm2-transfer-metrics.csv")
        self.assertEqual(len(arm2), 132)
        self.assertEqual(sum(1 for r in arm2 if r["mode"] == "transfer"), 66)
        self.assertEqual(sum(1 for r in arm2 if r["mode"] == "transfer-secondary"), 66)
        for name in ("zs-laya-zs-metrics.csv", "zs-julia-zs-metrics.csv", "zs-bekko-zs-metrics.csv"):
            rows = csv_rows(base / name)
            self.assertEqual(len(rows), 66, name)
            self.assertEqual({r["mode"] for r in rows}, {"zs"})

        cell_tests = csv_rows(base / "stats" / "cell_tests.csv")
        self.assertEqual(len(cell_tests), 198)
        self.assertEqual({r["baseline"] for r in cell_tests}, {"laya-zs", "julia-zs", "bekko-zs"})
        for baseline in ("laya-zs", "julia-zs", "bekko-zs"):
            self.assertEqual(sum(1 for r in cell_tests if r["baseline"] == baseline), 66)
        self.assertEqual(len(csv_rows(base / "stats" / "model_summary.csv")), 28)
        self.assertEqual(len(csv_rows(base / "stats" / "robustness" / "calibration_cells.csv")), 264)

        for rel in (
            "stats/robustness/cluster_tests.csv",
            "stats/robustness/truncation_complete_case.csv",
            "stats/robustness/truncation_crosstab.csv",
        ):
            path = base / rel
            with self.subTest(csv=rel):
                self.assertTrue(path.is_file())
                self.assertEqual(len(csv_rows(path)), 198)


class FreshFtV4ContractTests(unittest.TestCase):
    BASE = ROOT / "results-summary" / "v4-fresh-ft"

    def test_summary_contract(self):
        summary = read_json(self.BASE / "stats" / "summary.json")
        self.assertEqual(
            set(summary),
            {
                "generated_by", "provenance", "data_validation", "methods",
                "primary_results", "secondary_descriptive", "adaptation_descriptive",
                "run_status", "optional_robustness", "caveats",
            },
        )
        dv = summary["data_validation"]
        self.assertEqual(dv["expected_runs"], 12)
        self.assertEqual(dv["expected_eval_rows_total_all_models"], 10612)
        self.assertEqual(dv["expected_rows_per_model_total"], 2653)
        self.assertEqual(dv["expected_metric_cells_per_model"], 9)
        self.assertEqual(dv["expected_metric_cell_rows_total_all_models"], 36)
        self.assertEqual(dv["expected_primary_tests_when_complete"], 27)
        self.assertEqual(dv["expected_families_locked"], 9)
        self.assertEqual(dv["valid_complete_runs"], 12)
        self.assertEqual(dv["invalid_complete_runs"], 0)
        self.assertEqual(len(dv["valid_complete_run_ids"]), 12)
        self.assertEqual(dv["validation_errors"], [])
        primary = summary["primary_results"]
        self.assertEqual(primary["n_tests_expected_when_all_complete"], 27)
        self.assertEqual(primary["n_tests_available"], 27)
        self.assertEqual(primary["n_families_locked"], 9)
        self.assertEqual(primary["family_size_locked"], {"decisiongator": 4, "routing": 2, "refusal": 3})
        self.assertEqual(len(summary["run_status"]), 12)
        for row in summary["run_status"]:
            with self.subTest(run=row.get("run_id")):
                self.assertEqual(row["status"], "complete")
                self.assertIs(row["valid_output"], True)
        for key in ("cell_test", "paired_ci", "multiple_testing", "pooling", "primary_endpoint"):
            self.assertIn(key, summary["methods"])

    def test_csv_row_counts(self):
        stats = self.BASE / "stats"
        self.assertEqual(len(csv_rows(stats / "cell_tests.csv")), 27)
        self.assertEqual(len(csv_rows(stats / "model_summary.csv")), 36)
        self.assertEqual(len(csv_rows(stats / "run_status.csv")), 12)
        self.assertEqual(len(csv_rows(stats / "adaptation_descriptive.csv")), 9)
        cell_tests = csv_rows(stats / "cell_tests.csv")
        self.assertEqual(
            {r["dataset"] for r in cell_tests},
            {"decisiongator", "tamarillo_routing", "tamarillo_refusal"},
        )
        self.assertEqual({r["baseline"] for r in cell_tests}, {"laya", "julia", "bekko"})


class Phase2LayaDonorContractTests(unittest.TestCase):
    BASE = ROOT / "results-summary" / "v4-laya-donor-decisionbank"

    def test_primary_endpoint_json_and_csv(self):
        summary = read_json(self.BASE / "stats" / "analysis-summary.json")
        pe = summary["primary_endpoint"]
        self.assertEqual(pe["n"], 21399)
        self.assertEqual(pe["b_a_only"], 1260)
        self.assertEqual(pe["c_b_only"], 2072)
        self.assertAlmostEqual(pe["delta_pp"], -3.794569839712136, places=12)
        self.assertAlmostEqual(pe["p_exact"], 2.84912546524011e-45, places=57)
        self.assertAlmostEqual(pe["acc_a"], 0.7646151689331278, places=12)
        self.assertAlmostEqual(pe["acc_b"], 0.8025608673302491, places=12)
        self.assertIs(summary["claim_gate"]["claim_allowed"], True)
        self.assertEqual(summary["claim_gate"]["a2_manifest_status"], "COMPLETE")

        rows = csv_rows(self.BASE / "stats" / "primary_endpoint.csv")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(int(row["n"]), 21399)
        self.assertEqual(int(row["b_a_only"]), 1260)
        self.assertEqual(int(row["c_b_only"]), 2072)
        self.assertAlmostEqual(float(row["delta_pp"]), -3.794569839712136, places=12)
        self.assertAlmostEqual(float(row["p_exact"]), 2.84912546524011e-45, places=57)

    def test_provenance_manifest_hashes_match_files(self):
        summary = read_json(self.BASE / "stats" / "analysis-summary.json")
        fs = summary["provenance"]["files_sha256"]
        expected = {
            "a2_manifest": "908bc721ce3f008a577d8430b3cdfbe07583481b2ef441cc2dce2df28ce35b3c",
            "a1_manifest": "03c76745555000ad1c70de28280c42cfc59be326fad5481b4c2dd811dd9b0533",
        }
        for key, want in expected.items():
            with self.subTest(key=key):
                self.assertEqual(fs[key], want)
        self.assertEqual(sha256_file(self.BASE / "a2-ft" / "manifest.json"), expected["a2_manifest"])
        self.assertEqual(sha256_file(self.BASE / "a1-zs" / "manifest.json"), expected["a1_manifest"])

    def test_docs06_section14_claimed_hashes(self):
        docs06 = (ROOT / "docs" / "06-sota-hardening-protocol.md").read_text(encoding="utf-8")
        start = docs06.index("## 14.")
        end = docs06.index("## 15.")
        seg14 = docs06[start:end]
        expected = {
            "scripts/recompute_laya_decisionbank_eval.py": (
                None, "de4a011d113b9fa554441e6867d2515f1dff8abf846d0cda6c8a7c6d11d0fdf7"
            ),
            "scripts/laya_decisionbank_donor.py": (
                None, "694f266f73f10af49ef14858f3e3b7c5d8d2e94ae38fa4d5974ce64e95382349"
            ),
            "a1-zs-summary.md": (
                "results-summary/v4-laya-donor-decisionbank",
                "9f114075538e1f486b503f53d8e7fd1fcfa63e749c97c3dcb7897d7337afd0a8",
            ),
            "a1-zs-summary.json": (
                "results-summary/v4-laya-donor-decisionbank",
                "9eca38a660a80ffbd50b510bcb9ae35d5d663c2f4eebed05201895ec257a63fd",
            ),
            "a1-zs/manifest.json": (
                "results-summary/v4-laya-donor-decisionbank",
                "03c76745555000ad1c70de28280c42cfc59be326fad5481b4c2dd811dd9b0533",
            ),
            "a2-ft/manifest.json": (
                "results-summary/v4-laya-donor-decisionbank",
                "908bc721ce3f008a577d8430b3cdfbe07583481b2ef441cc2dce2df28ce35b3c",
            ),
            "stats/summary.md": (
                "results-summary/v4-laya-donor-decisionbank",
                "9d3e25ee0939acef565c62e48d83c9aa5efe528e5f86db2d482ac294495cf264",
            ),
            "stats/analysis-summary.json": (
                "results-summary/v4-laya-donor-decisionbank",
                "99807ff28ed1cb64f7db40e507c5976f5f42c6b2aba5e5f1558b74bb9063c1eb",
            ),
            "stats/primary_endpoint.csv": (
                "results-summary/v4-laya-donor-decisionbank",
                "bc33a6a7c7f1da6b8b15aba4ac00187b90e47a11aa22ad8e96678782be108520",
            ),
            "stats/secondary_slices.csv": (
                "results-summary/v4-laya-donor-decisionbank",
                "bdc3aebbb701d563c9ab88b8109ec50dd8895de48356ef94cc11f02ae52bb2a9",
            ),
            "stats/cluster_sensitivity.csv": (
                "results-summary/v4-laya-donor-decisionbank",
                "5c5bcc730998eb73217700279784ae11d0ddc916d51def8745f19c59d5c71f67",
            ),
            "stats/truncation_sensitivity.csv": (
                "results-summary/v4-laya-donor-decisionbank",
                "8751748ab8da6b2d3a61d78e9d846c959c723e611ff9291b1b8ebf41f845db46",
            ),
            "stats/dev_replication.csv": (
                "results-summary/v4-laya-donor-decisionbank",
                "a4d40a59177f4da9bad9ffa96098f4b1d1e9ecca9c78bf46bc5c56c350f5e57e",
            ),
            "stats/a1_descriptive.csv": (
                "results-summary/v4-laya-donor-decisionbank",
                "64d184b42f61f28e096a6cf45ac9a4b3959d784f4a9252dc1b607c2ab1417aa0",
            ),
        }
        for rel, (base, want) in expected.items():
            with self.subTest(file=rel):
                self.assertIn(want, seg14)
                path = (ROOT / base / rel) if base else (ROOT / rel)
                self.assertEqual(sha256_file(path), want, rel)

    def test_docs06_prefix_hashes_and_frozen_amd_chain(self):
        raw = (ROOT / "docs" / "06-sota-hardening-protocol.md").read_bytes()
        text = raw.decode("utf-8")
        # Byte offsets matter here: the document contains multi-byte UTF-8 chars.
        idx14 = raw.index(b"## 14.")
        idx15 = raw.index(b"## 15.")
        self.assertEqual(raw[idx14 - 2:idx14], b"\n\n")
        self.assertEqual(raw[idx15 - 2:idx15], b"\n\n")
        prefix14 = hashlib.sha256(raw[:idx14 - 2]).hexdigest()
        prefix15 = hashlib.sha256(raw[:idx15 - 2]).hexdigest()
        idx14 = text.index("## 14.")
        idx15 = text.index("## 15.")
        self.assertEqual(prefix14, "7e82fd35d3e5d654084544de3e32e69959f4cb09225cbd8159e23a6da81635e2")
        self.assertEqual(prefix15, "4169fe58c3511ddab10c0286e2e79c88d98e3a53d4b4215fd6fbf0017849f57e")
        seg14 = text[idx14:idx15]
        seg15 = text[idx15:]
        self.assertIn(prefix14, seg14)
        self.assertIn(prefix15, seg15)
        self.assertIn("## 15. Amendemen pasca-Phase 2", seg15)
        self.assertIn("NOTICE.md` ditambahkan (bukan lisensi; tidak ada `LICENSE`", seg15)
        # Frozen §7 body must still retain the original private wording.
        sec7 = text[text.index("## 7. Rilis bobot dan lisensi"):text.index("## 8. Artefak dan reproduksi")]
        self.assertIn("repo **privat**", sec7)
        self.assertIn("Catatan pasca-audit (2026-12-28)", sec7)
        self.assertIn("Risiko lisensi tetap ada", sec7)

    def test_docs07_and_jev_artifact_hashes(self):
        docs07 = (ROOT / "docs" / "07-phase2-results.md").read_text(encoding="utf-8")
        for needle in (
            "Laya-FT/A2 signifikan lebih akurat",
            "0.8026",
            "0.7646",
            "−3,79 pp",
            "−3,7946 pp",
            "21.399",
            "unavailable_no_arm2_dev_per_row",
            "−5,9153 pp",
            "docs/06` §14",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, docs07)
        self.assertEqual(
            sha256_file(ROOT / "docs" / "07-phase2-results.md"),
            "23f13a256b4ff41c22a0adc4f53f7477b2448b3f73378b00ddb8f898c3c7267c",
        )
        # JEV builder / notebook / adapter / helper hashes claimed in docs/07.
        claims = {
            "scripts/build_jev_kaggle_notebook.py": "7d6532f4ae8af724156fcb1f34c10a135990f955c744af9c5b2c16f83e70785a",
            "notebooks/08-jev-decision-index-kaggle.ipynb": "697563200983e081780b3f010c184a89b1c4a3974a011c6d82cb377cf51bf098",
            "scripts/jev_next_laya_engine.py": "f5efc6aa6a473362c15266dd67174a5eed9ee2ba17794daf0a57fa60a4548237",
        }
        for rel, want in claims.items():
            with self.subTest(file=rel):
                self.assertIn(want, docs07)
                self.assertEqual(sha256_file(ROOT / rel), want)
        # docs/07 quotes the helper hash in full at line 623; the quoted value
        # must be the actual 64-hex digest (not a truncated/mistyped one).
        helper_actual = sha256_file(ROOT / "scripts" / "jev_kaggle_two_gpu.py")
        match = re.search(r"helper `([0-9a-f]+)`;", docs07)
        self.assertIsNotNone(match, "docs/07 full helper hash quote missing")
        self.assertEqual(len(match.group(1)), 64, "docs/07 helper hash is not 64 hex chars")
        self.assertEqual(match.group(1), helper_actual, "docs/07 helper hash mismatch")


class HuggingFaceCardContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / "huggingface" / "README.md"
        cls.text = cls.path.read_text(encoding="utf-8")

    def test_yaml_license_metadata(self):
        head = self.text.split("---", 2)[1]
        self.assertIn("license: other", head)
        self.assertIn("license_name: decisionbank-mixed-research-only", head)
        self.assertIn(
            "license_link: https://huggingface.co/datasets/jgeuter/DecisionBank", head
        )

    def test_required_contract_strings(self):
        required = (
            "Do not use this data commercially",
            "not cleared for commercial use or redistribution",
            "no license clearance is implied",
            "publicly at the user's direction",
            "NOTICE.md",
            "docs/06-sota-hardening-protocol.md",
            "85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f",
            "143,719,641",
            "Laya donor",
            "-3.79 pp",
            "-3.7946 pp",
            "Laya-FT/A2 is significantly more accurate than arm2-FT",
            "unavailable_no_arm2_dev_per_row",
            "NexteraBERTv2-base",
            "MIT",
            "Apache-2.0",
            "287,471,824 bytes",
            "pending clearance",
        )
        for needle in required:
            with self.subTest(needle=needle):
                self.assertIn(needle, self.text)

    def test_no_stale_or_contradictory_claims(self):
        forbidden = (
            "+18.35",
            "0.5811",
            "arm2-FT is more accurate",
            "arm 2 is more accurate",
            "No Laya donor baseline",
            "Laya donor baseline is pending",
            "commercial use is permitted",
            "is cleared for commercial use",
            "license granted",
        )
        for needle in forbidden:
            with self.subTest(needle=needle):
                self.assertNotIn(needle, self.text)

    def test_notice_exists_and_root_license_absent(self):
        notice = ROOT / "NOTICE.md"
        self.assertTrue(notice.is_file())
        self.assertGreater(len(notice.read_text(encoding="utf-8").strip()), 0)
        self.assertFalse((ROOT / "LICENSE").exists())
        self.assertFalse((ROOT / "LICENSE.md").exists())

    def test_requirements_pins(self):
        kaggle = (ROOT / "requirements-kaggle.txt").read_text(encoding="utf-8")
        for pin in (
            "laya==0.7.0",
            "transformers==5.20.2",
            "tokenizers==0.23.3",
            "safetensors==0.8.0",
            "huggingface_hub==1.33.0",
            "pyarrow==23.0.1",
            "pandas==2.3.3",
            "numpy==2.1.3",
        ):
            with self.subTest(pin=pin):
                self.assertIn(pin, kaggle)
        analysis = (ROOT / "requirements-analysis.txt").read_text(encoding="utf-8")
        for pin in ("numpy==2.3.5", "pandas==2.3.3", "scipy==1.16.3", "matplotlib==3.11.2"):
            with self.subTest(pin=pin):
                self.assertIn(pin, analysis)


class PlainTimingParetoContractTests(unittest.TestCase):
    def test_plain_timing_pareto_assets_exist(self):
        for stem in ("plain_inference_time", "plain_pareto_time_accuracy"):
            for ext in ("png", "pdf"):
                path = ROOT / "docs" / "figures" / f"{stem}.{ext}"
                with self.subTest(file=str(path.relative_to(ROOT))):
                    self.assertTrue(path.is_file())
                    self.assertGreater(path.stat().st_size, 0)

    def test_readme_and_hf_reference_new_charts(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        hf = (ROOT / "huggingface" / "README.md").read_text(encoding="utf-8")
        for rel in (
            "docs/figures/plain_inference_time.png",
            "docs/figures/plain_pareto_time_accuracy.png",
        ):
            with self.subTest(file=rel):
                self.assertIn(rel, readme)
                self.assertIn(rel, hf)

    def test_v3_overall_timing_params_accuracy_match_text(self):
        rows = csv_rows(
            ROOT / "results-summary" / "v3-fresh-compare" / "stats" / "model_summary.csv"
        )
        overall = {r["model"]: r for r in rows if r["scope"] == "overall"}
        self.assertEqual(
            sorted(overall),
            ["arm2-transfer", "bekko-zs", "julia-zs", "laya-zs"],
        )
        expected = {
            "arm2-transfer": (196.7, 143.72, 0.5028773),
            "laya-zs": (203.8, 321.9, 0.41440022),
            "julia-zs": (338.7, 144.29, 0.43426732),
            "bekko-zs": (418.4, 68.0, 0.46084812),
        }
        for model, (seconds, params, acc) in expected.items():
            with self.subTest(model=model):
                row = overall[model]
                self.assertEqual(int(row["n_rows"]), 29194)
                self.assertEqual(int(row["n_cells"]), 66)
                self.assertAlmostEqual(
                    float(row["eval_seconds_max_rank"]), seconds, places=6
                )
                self.assertAlmostEqual(float(row["params_m"]), params, places=6)
                self.assertAlmostEqual(float(row["micro_accuracy"]), acc, places=7)


class ReleaseManifestCheckTests(unittest.TestCase):
    def test_manifest_check_if_generated(self):
        manifest = ROOT / "MANIFEST.sha256"
        if not manifest.exists():
            self.skipTest(
                "MANIFEST.sha256 not generated yet (documented conditional: "
                "manager generates ledger after tests lane; final gate requires active)"
            )
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts" / "build_manifest_sha256.py"),
                "--root",
                str(ROOT),
                "--check",
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)

        entries = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            _digest, rel = line.split("  ", 1)
            entries.append(rel)
        raw_suffixes = (
            ".jsonl", ".jsonl.gz", ".tar.gz", ".tar.gz.sha256", ".tgz", ".zip"
        )
        raw_entries = [
            rel for rel in entries
            if rel.startswith("results-summary/") and rel.endswith(raw_suffixes)
        ]
        self.assertEqual(raw_entries, [], "raw artifacts leaked into ledger")
        known_raw = (
            "results-summary/v4-laya-donor-decisionbank/a1-zs/pred_rows_dev.jsonl.gz",
            "results-summary/v4-laya-donor-decisionbank/a1-zs/pred_rows_test.jsonl.gz",
            "results-summary/v4-laya-donor-decisionbank/a2-ft/pred_rows_dev.jsonl.gz",
            "results-summary/v4-laya-donor-decisionbank/a2-ft/pred_rows_test.jsonl.gz",
            "results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/a1-zs/pred_rows_dev.jsonl.gz",
            "results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/a1-zs/pred_rows_test.jsonl.gz",
            "results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/a2-ft/pred_rows_dev.jsonl.gz",
            "results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/a2-ft/pred_rows_test.jsonl.gz",
            "results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/full/results.jsonl.gz",
            "results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/sample20/results.jsonl",
            "results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/smoke/results.jsonl",
            "results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/smoke/smoke.jsonl",
            "results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return.tar.gz",
            "results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return.tar.gz.sha256",
            "results-summary/v4-fresh-ft/v3/next-laya-fresh-ft-results.zip",
        )
        for rel in known_raw:
            with self.subTest(excluded=rel):
                self.assertNotIn(rel, entries)
        self.assertIn(".gitignore", entries)


if __name__ == "__main__":
    unittest.main()
