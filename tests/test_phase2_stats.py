"""CPU-only tests for the Phase 2 statistics scripts and Laya donor selftest."""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import laya_decisionbank_donor as donor  # noqa: E402
import recompute_laya_decisionbank_eval as recompute  # noqa: E402
import stat_phase2_fresh_ft as p2  # noqa: E402


class LayaDonorSelftestSubprocessTests(unittest.TestCase):
    def test_donor_selftest_passes(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "laya_decisionbank_donor.py"), "selftest"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("selftest PASS", proc.stdout)
        self.assertIn("SKIP alignment_ref_pass", proc.stdout)

    def test_fresh_compare_metrics_selftest_passes(self):
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "fresh_compare.py"), "metrics-selftest"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("metrics-selftest PASS", proc.stdout)


class DonorHelperTests(unittest.TestCase):
    def test_binomial_two_sided_fallback_and_constants(self):
        self.assertEqual(donor.STAT_SEED, 20261228)
        self.assertEqual(donor.N_BOOT, 4000)
        self.assertEqual(donor.N_PERM, 20000)
        self.assertEqual(donor._binom_two_sided_p(0, 0), 1.0)
        self.assertEqual(donor._binom_two_sided_p(1, 0), 1.0)
        self.assertEqual(donor._binom_two_sided_p(2, 0), 0.5)
        self.assertEqual(donor._binom_two_sided_p(0, 2), 0.5)
        self.assertEqual(donor._binom_two_sided_p(1, 3), 0.625)
        self.assertEqual(donor._binom_two_sided_p(3, 1), 0.625)
        self.assertAlmostEqual(donor.exact_mcnemar_p(10, 0), 2.0 / 1024.0, places=15)
        for b in range(6):
            for c in range(6):
                self.assertEqual(donor.exact_mcnemar_p(b, c), donor.exact_mcnemar_p(c, b))

    def test_paired_mcnemar_schema_and_ci(self):
        ok_a = [1, 1, 0, 0, 1, 0, 1, 0, 1, 1]
        ok_b = [1, 0, 0, 1, 0, 0, 1, 1, 1, 0]
        out = donor.paired_mcnemar(ok_a, ok_b, do_ci=True)
        for key in (
            "n", "acc_a", "acc_b", "delta_pp", "b_a_only", "c_b_only",
            "p_exact", "ci_low_pp", "ci_high_pp",
        ):
            self.assertIn(key, out)
        self.assertEqual(out["n"], 10)
        self.assertEqual(out["b_a_only"], 3)
        self.assertEqual(out["c_b_only"], 2)
        self.assertAlmostEqual(out["acc_a"], 0.6, places=15)
        self.assertAlmostEqual(out["acc_b"], 0.5, places=15)
        self.assertAlmostEqual(out["delta_pp"], 10.0, places=15)
        self.assertAlmostEqual(out["p_exact"], 1.0, places=15)
        self.assertLessEqual(out["ci_low_pp"], out["ci_high_pp"])

        no_ci = donor.paired_mcnemar(ok_a, ok_b, do_ci=False)
        self.assertIsNone(no_ci["ci_low_pp"])
        self.assertIsNone(no_ci["ci_high_pp"])
        # Same seed default inside paired_mcnemar -> identical CI across calls.
        again = donor.paired_mcnemar(ok_a, ok_b, do_ci=True)
        self.assertEqual(out["ci_low_pp"], again["ci_low_pp"])
        self.assertEqual(out["ci_high_pp"], again["ci_high_pp"])

    def test_cluster_sensitivity_schema_paths(self):
        keys = ["a", "a", "b", "b", "c", "c"]
        ok_a = [1, 0, 1, 0, 1, 0]
        ok_b = [0, 0, 1, 1, 0, 0]
        out = donor.cluster_sensitivity(ok_a, ok_b, keys, slice_index=0, baseline_index=0)
        expected_keys = {
            "n", "n_clusters", "n_nonzero_clusters", "delta_pp",
            "ci_low_pp", "ci_high_pp", "p_perm", "p_method",
            "cluster_size_histogram", "max_cluster_size",
        }
        self.assertTrue(expected_keys.issubset(out))
        self.assertEqual(out["n"], 6)
        self.assertEqual(out["n_clusters"], 3)
        self.assertEqual(out["n_nonzero_clusters"], 3)
        self.assertEqual(out["p_method"], "exact_enum_2k")
        self.assertEqual(out["cluster_size_histogram"], {"2": 3})
        self.assertEqual(out["max_cluster_size"], 2)
        # Exact enumeration: p must be a multiple of 1/2**3.
        self.assertAlmostEqual(out["p_perm"] * 8.0, round(out["p_perm"] * 8.0), places=12)

        k_eq_n = donor.cluster_sensitivity(
            [1, 0, 1], [0, 0, 1], ["x", "y", "z"], slice_index=0, baseline_index=0
        )
        self.assertEqual(k_eq_n["p_method"], "exact_mcnemar_k_eq_n")
        equal_swap = donor.cluster_sensitivity(
            [1, 1, 0, 0], [0, 0, 1, 1], ["p", "q", "r", "s"], slice_index=0, baseline_index=0
        )
        self.assertEqual(equal_swap["delta_pp"], 0.0)
        self.assertEqual(equal_swap["p_perm"], 1.0)

    def test_validate_rank_proofs_accepts_and_rejects(self):
        def ranks(**overrides):
            base = [
                {
                    "rank": 0, "local_rank": 0, "device_index": 0,
                    "world_size": 2, "device_count": 2,
                    "device_name": "Tesla T4", "peak_allocated_mb": 123.0,
                    "counts": {"test": 5},
                },
                {
                    "rank": 1, "local_rank": 1, "device_index": 1,
                    "world_size": 2, "device_count": 2,
                    "device_name": "Tesla T4", "peak_allocated_mb": 123.0,
                    "counts": {"test": 5},
                },
            ]
            for i, patch in overrides.items():
                base[int(i)].update(patch)
            return base

        self.assertTrue(donor.validate_rank_proofs(ranks(), {"test": 10}))
        # require_tesla=False allows a different device name.
        non_tesla = ranks(**{"0": {"device_name": "NVIDIA A100"}, "1": {"device_name": "NVIDIA A100"}})
        with self.assertRaises(RuntimeError):
            donor.validate_rank_proofs(non_tesla, {"test": 10}, require_tesla=True)
        self.assertTrue(donor.validate_rank_proofs(non_tesla, {"test": 10}, require_tesla=False))

        bad_cases = [
            (ranks(**{"0": {"world_size": 1}}), "world_size/device_count"),
            (ranks(**{"0": {"device_index": 1, "local_rank": 0}}), "device_index"),
            (ranks(**{"0": {"peak_allocated_mb": 0.0}}), "peak_allocated_mb"),
            (ranks(**{"0": {"counts": {"test": 4}, "rank": 0}}), "counts invalid"),
            (ranks(**{"0": {"device_name": ""}}), "device_name"),
            (ranks()[:1], "exactly 2 ranks"),
        ]
        for payload, needle in bad_cases:
            with self.assertRaises(RuntimeError) as ctx:
                donor.validate_rank_proofs(payload, {"test": 10})
            self.assertIn(needle, str(ctx.exception))

    def test_parse_bool_sha256_json_and_ece15(self):
        for v in (True, "true", "TRUE", "1", 1):
            self.assertIs(donor.parse_bool(v), True if v in (True, "true", "TRUE", "1", 1) else False)
        self.assertIs(donor.parse_bool(False), False)
        self.assertIs(donor.parse_bool("false"), False)
        self.assertIs(donor.parse_bool("0"), False)
        with self.assertRaises(RuntimeError):
            donor.parse_bool("maybe")

        obj = {"b": 1, "a": [1, 2], "unicode": "é"}
        expected = hashlib.sha256(
            json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        self.assertEqual(donor.sha256_json(obj), expected)
        self.assertEqual(len(donor.sha256_json(obj)), 64)

        self.assertAlmostEqual(donor.ece15([0.9, 0.9], [1, 0]), 0.4, places=15)
        self.assertAlmostEqual(donor.ece15([0.1, 0.1], [1, 1]), 0.9, places=15)
        self.assertIsNone(donor.ece15([], []))


class Phase2FreshFtHelperTests(unittest.TestCase):
    def test_constants_match_release_contract(self):
        self.assertEqual(p2.SEED, 20261228)
        self.assertEqual(p2.N_BOOT, 4000)
        self.assertEqual(p2.EXPECTED_TOTAL_EVAL_ROWS, 10612)
        self.assertEqual(p2.EXPECTED_ROWS_PER_MODEL, 2653)
        self.assertEqual(p2.EXPECTED_METRIC_CELLS_PER_MODEL, 9)
        self.assertEqual(p2.EXPECTED_METRIC_CELL_ROWS_ALL, 36)
        self.assertEqual(p2.EXPECTED_PRIMARY_TESTS, 27)
        self.assertEqual(p2.EXPECTED_FAMILIES, 9)
        self.assertEqual(p2.DATASET_ORDER, ("decisiongator", "routing", "refusal"))
        self.assertEqual(p2.MODELS, ("arm2", "laya", "julia", "bekko"))
        self.assertEqual(p2.BASELINES, ("laya", "julia", "bekko"))
        self.assertEqual(p2.EXPECTED_EVAL_ROWS, {"decisiongator": 946, "routing": 748, "refusal": 959})
        self.assertEqual(p2.EXPECTED_CELLS, {"decisiongator": 4, "routing": 2, "refusal": 3})
        self.assertEqual(sum(p2.EXPECTED_EVAL_ROWS.values()), p2.EXPECTED_ROWS_PER_MODEL)
        self.assertEqual(sum(p2.EXPECTED_CELLS.values()), p2.EXPECTED_METRIC_CELLS_PER_MODEL)
        self.assertEqual(4 * p2.EXPECTED_ROWS_PER_MODEL, p2.EXPECTED_TOTAL_EVAL_ROWS)
        self.assertEqual(3 * p2.EXPECTED_FAMILIES, p2.EXPECTED_PRIMARY_TESTS)
        # recompute script imports cleanly (no main side effects).
        self.assertTrue(hasattr(recompute, "sha256_file"))

    def test_formatting_helpers(self):
        self.assertEqual(p2.fmt_float(None), "")
        self.assertEqual(p2.fmt_float(1.23456789), "1.234568")
        self.assertEqual(p2.fmt_float(1.2, 2), "1.20")
        self.assertEqual(p2.fmt_float(0), "0.000000")
        self.assertEqual(p2.fmt_p(None), "")
        self.assertEqual(p2.fmt_p(0.05), repr(0.05))
        self.assertEqual(p2.fmt_p(0.0), "0.0")
        self.assertEqual(p2.csv_cell(None), "")
        self.assertEqual(p2.csv_cell(True), "True")
        self.assertEqual(p2.csv_cell(False), "False")
        self.assertEqual(p2.csv_cell(3), 3)
        self.assertEqual(p2.csv_cell("x"), "x")

    def test_is_number_and_targets_equal(self):
        self.assertTrue(p2._is_number(1))
        self.assertTrue(p2._is_number(1.5))
        self.assertFalse(p2._is_number(True))
        self.assertFalse(p2._is_number(False))
        self.assertFalse(p2._is_number("1"))
        self.assertFalse(p2._is_number(None))

        self.assertTrue(p2._targets_equal([1, 0], [1.0, 0.0]))
        self.assertTrue(p2._targets_equal([0.5], [0.5 + 1e-13]))
        self.assertFalse(p2._targets_equal([0.5], [0.5 + 1e-9]))
        self.assertFalse(p2._targets_equal([1, 0], [1, 1]))
        self.assertFalse(p2._targets_equal([1], [1, 0]))
        self.assertFalse(p2._targets_equal([True], [1]))
        self.assertFalse(p2._targets_equal("not-a-list", [1]))
        self.assertFalse(p2._targets_equal([1], "not-a-list"))

    def test_write_csv_deterministic_and_sha256_file(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            csv_path = td / "out" / "sample.csv"
            fields = ["name", "acc", "flag"]
            rows = [
                {"name": "a", "acc": 0.123456789, "flag": True},
                {"name": "b", "acc": None, "flag": False},
            ]
            formatters = {"acc": lambda v: p2.fmt_float(v, 4)}
            p2.write_csv_deterministic(csv_path, fields, rows, formatters)
            raw = csv_path.read_bytes()
            self.assertNotIn(b"\r", raw)
            self.assertEqual(
                raw,
                b"name,acc,flag\na,0.1235,True\nb,,False\n",
            )
            first = raw
            p2.write_csv_deterministic(csv_path, fields, rows, formatters)
            self.assertEqual(csv_path.read_bytes(), first)
            parsed = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
            self.assertEqual(len(parsed), 2)

            sample = td / "sample.bin"
            sample.write_bytes(b"abc")
            expected = hashlib.sha256(b"abc").hexdigest()
            self.assertEqual(p2.sha256_file(sample), expected)
            self.assertEqual(
                expected,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            )

    def test_build_correctness(self):
        cell = ("decisiongator", "test", "yes_no")
        locked_ds = {
            "cells": [cell],
            "cell_rows": {
                cell: [
                    {"uid": "u1", "label_index": 0},
                    {"uid": "u2", "label_index": 0},
                    {"uid": "u3", "label_index": 1},
                    {"uid": "u4", "label_index": 0},
                    {"uid": "u5", "label_index": 0},
                    {"uid": "u6", "label_index": 1},
                ],
            },
        }
        preds = {
            "u1": {"probs": [0.7, 0.3]},                  # argmax 0 == label -> 1
            "u2": {"probs": [0.2, 0.8]},                  # argmax 1 != label -> 0
            # u3 absent -> None
            "u4": {"probs": [0.9, 0.1], "skipped": True},
            "u5": {"probs": [0.9, 0.1], "error": "boom"},
            "u6": {"probs": [0.5, 0.5]},                  # tie -> argmax first index 0 != 1 -> 0
        }
        out = p2.build_correctness(locked_ds, preds)
        self.assertEqual(set(out), {cell})
        self.assertEqual(
            out[cell],
            {"u1": 1, "u2": 0, "u3": None, "u4": None, "u5": None, "u6": 0},
        )

    def test_load_locked_manifests_tiny_fixture(self):
        fname = "decisiongator__test__yes_no.jsonl"
        rows = [
            {
                "uid": "u1", "dataset": "decisiongator", "split": "test", "task": "yes_no",
                "label_index": 0, "target": [1.0, 0.0],
                "options": [{"id": "A"}, {"id": "B"}], "question": {"type": "yes_no"},
            },
            {
                "uid": "u2", "dataset": "decisiongator", "split": "test", "task": "yes_no",
                "label_index": 1, "target": [0.0, 1.0],
                "options": [{"id": "A"}, {"id": "B"}], "question": {"type": "yes_no"},
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / fname).write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
            with mock.patch.object(p2, "DATASET_ORDER", ("decisiongator",)), \
                 mock.patch.object(p2, "FT_SETS_EVAL", {"decisiongator": [fname]}), \
                 mock.patch.object(p2, "LOCKED_FILE_ROWS", {fname: 2}), \
                 mock.patch.object(p2, "EXPECTED_EVAL_ROWS", {"decisiongator": 2}), \
                 mock.patch.object(p2, "EXPECTED_CELLS", {"decisiongator": 1}):
                locked = p2.load_locked_manifests(td)
                ds = locked["decisiongator"]
                self.assertEqual(ds["dataset"], "decisiongator")
                self.assertEqual(ds["cells"], [("decisiongator", "test", "yes_no")])
                self.assertEqual(ds["uids"], {"u1", "u2"})
                self.assertEqual(ds["file_rows"], {fname: 2})
                meta = ds["uid_meta"]["u1"]
                self.assertEqual(meta["label_index"], 0)
                self.assertEqual(meta["target"], [1.0, 0.0])
                self.assertEqual(meta["qtype"], "yes_no")
                self.assertEqual(meta["k"], 2)
                self.assertEqual(ds["uid_meta"]["u2"]["label_index"], 1)

    def test_load_locked_manifests_fatal_on_bad_rows(self):
        fname = "decisiongator__test__yes_no.jsonl"
        base_row = {
            "uid": "u1", "dataset": "decisiongator", "split": "test", "task": "yes_no",
            "label_index": 0, "target": [1.0, 0.0],
            "options": [{"id": "A"}, {"id": "B"}], "question": {"type": "yes_no"},
        }

        def run_with(rows, expected_rows=2):
            with tempfile.TemporaryDirectory() as td:
                (Path(td) / fname).write_text(
                    "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
                )
                with mock.patch.object(p2, "DATASET_ORDER", ("decisiongator",)), \
                     mock.patch.object(p2, "FT_SETS_EVAL", {"decisiongator": [fname]}), \
                     mock.patch.object(p2, "LOCKED_FILE_ROWS", {fname: expected_rows}), \
                     mock.patch.object(p2, "EXPECTED_EVAL_ROWS", {"decisiongator": expected_rows}), \
                     mock.patch.object(p2, "EXPECTED_CELLS", {"decisiongator": 1}):
                    buf = io.StringIO()
                    with contextlib.redirect_stderr(buf):
                        with self.assertRaises(SystemExit) as ctx:
                            p2.load_locked_manifests(td)
                    self.assertEqual(ctx.exception.code, 2)
                    self.assertIn("FATAL:", buf.getvalue())

        duplicate = [base_row, dict(base_row)]
        run_with(duplicate)
        unlabeled = [dict(base_row, label_index=None)]
        run_with(unlabeled)
        bad_target = [dict(base_row, target=[1.0])]
        run_with(bad_target)
        wrong_count = [base_row]
        run_with(wrong_count, expected_rows=2)

    def test_resolve_input_manifest_found_and_fatal(self):
        with tempfile.TemporaryDirectory() as td:
            manifest = Path(td) / "manifest.json"
            manifest.write_text("{}", encoding="utf-8")
            args = SimpleNamespace(pred_dir=td, zip=None)
            pred_dir, mpath, extracted, tmp_dir = p2.resolve_input_manifest(args)
            self.assertEqual(pred_dir, Path(td))
            self.assertEqual(mpath, manifest)
            self.assertIs(extracted, False)
            self.assertIsNone(tmp_dir)

            missing_args = SimpleNamespace(pred_dir=str(Path(td) / "nope"), zip=None)
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    p2.resolve_input_manifest(missing_args)
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("FATAL:", buf.getvalue())
            self.assertIn("RUN_FT manifest.json not found", buf.getvalue())

            missing_zip = SimpleNamespace(pred_dir=None, zip=str(Path(td) / "missing.zip"))
            buf = io.StringIO()
            with contextlib.redirect_stderr(buf):
                with self.assertRaises(SystemExit) as ctx:
                    p2.resolve_input_manifest(missing_zip)
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn("FATAL:", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
