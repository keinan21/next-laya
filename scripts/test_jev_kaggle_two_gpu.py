#!/usr/bin/env python3
"""Pure-python tests for scripts/jev_kaggle_two_gpu.py (no torch/laya/GPU)."""

from __future__ import annotations

import ast
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import jev_kaggle_two_gpu as kg


def write_jsonl(path, rows, gz=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if gz else open
    with opener(path, "wt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def rows_for_ids(ids, prefix="state"):
    return [
        {
            "_evaluation": {"run_id": rid, "catalog_id": i},
            "state": f"{prefix}-{i}",
            "questions": {},
        }
        for i, rid in enumerate(ids)
    ]


def make_fixture(tmp_root, expected_ids, rank_ids=None, extra=None):
    """Create rank results + matching proofs; returns (out_dir, proof_dir, rows_path)."""
    root = Path(tmp_root)
    out_dir = root / "run"
    proof_dir = root / "proofs"
    rows_path = root / "rows.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    proof_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows_path, rows_for_ids(expected_ids))
    if rank_ids is None:
        rank_ids = {
            0: expected_ids[0::2],
            1: expected_ids[1::2],
        }
    for rank in (0, 1):
        rank_dir = out_dir / f"rank{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        result_rows = [
            {
                "run_id": rid,
                "status": "ok",
                "response": {"model": "next-laya", "answers": {}, "usage": {}},
            }
            for rid in rank_ids[rank]
        ]
        if extra and rank in extra:
            extra(rank, result_rows)
        results_path = rank_dir / "results.jsonl"
        write_jsonl(results_path, result_rows, gz=False)
        counts = {}
        for row in result_rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        proof = kg.build_proof(
            rank=rank,
            local_rank=rank,
            world_size=2,
            device_count=2,
            device_index=rank,
            device_name="Tesla T4",
            torch_version="2.11.0+cu130",
            cuda_version="13.0",
            counts=counts,
            rows=len(result_rows),
            peak_allocated_mb=123.0,
            peak_reserved_mb=234.0,
            seconds=1.5,
            results_sha256=kg.sha256_file(results_path),
            engine_options={"checkpoint": "/tmp/model", "device": f"cuda:{rank}"},
            kit_commit="a" * 40,
            results_file=results_path,
        )
        kg.atomic_write_json(proof_dir / f"proof_rank{rank}.json", proof)
    return out_dir, proof_dir, rows_path


class HelperPureTests(unittest.TestCase):
    def test_module_imports_are_lazy(self):
        source = Path(kg.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        top = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                top.extend(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                top.append(node.module.split(".")[0])
        for forbidden in ("torch", "laya", "transformers", "decision_index"):
            self.assertNotIn(forbidden, top)

    def test_rank_env_and_validation(self):
        env = kg.read_rank_env({"RANK": "1", "LOCAL_RANK": "1", "WORLD_SIZE": "2"})
        self.assertEqual(env, {"rank": 1, "local_rank": 1, "world_size": 2})
        with self.assertRaises(RuntimeError):
            kg.read_rank_env({})
        with self.assertRaises(RuntimeError):
            kg.read_rank_env({"RANK": "x", "LOCAL_RANK": "0", "WORLD_SIZE": "2"})
        kg.validate_rank_env(
            rank=0, local_rank=0, world_size=2, cuda_available=True, device_count=2
        )
        bad_cases = [
            dict(rank=0, local_rank=0, world_size=1, cuda_available=True, device_count=2),
            dict(rank=0, local_rank=0, world_size=2, cuda_available=False, device_count=2),
            dict(rank=0, local_rank=0, world_size=2, cuda_available=True, device_count=1),
            dict(rank=2, local_rank=0, world_size=2, cuda_available=True, device_count=2),
            dict(rank=0, local_rank=2, world_size=2, cuda_available=True, device_count=2),
        ]
        for case in bad_cases:
            with self.subTest(case=case), self.assertRaises(RuntimeError):
                kg.validate_rank_env(**case)

    def test_rank_engine_options_injects_and_rejects_mismatch(self):
        base = {"checkpoint": "/m", "revision": "abc"}
        self.assertEqual(
            kg.rank_engine_options(base, 1),
            {"checkpoint": "/m", "revision": "abc", "device": "cuda:1"},
        )
        self.assertEqual(kg.rank_engine_options({"device": "cuda:1"}, 1)["device"], "cuda:1")
        with self.assertRaises(ValueError):
            kg.rank_engine_options({"device": "cuda:0"}, 1)
        with self.assertRaises(ValueError):
            kg.rank_engine_options({"device": "cpu"}, 0)
        with self.assertRaises(ValueError):
            kg.rank_engine_options({}, 2)
        with self.assertRaises(ValueError):
            kg.parse_engine_options_json("[]")
        with self.assertRaises(ValueError):
            kg.parse_engine_options_json("{not json")
        self.assertEqual(kg.parse_engine_options_json('{"a": 1}'), {"a": 1})
        self.assertEqual(
            kg.sanitize_engine_options({"checkpoint": "/m", "hf_token": "secret"}),
            {"checkpoint": "/m", "hf_token": "<redacted>"},
        )

    def test_shard_keep_stride_filter_and_global_limit(self):
        rows = [{"run_id": f"r{i}", "n": i} for i in range(6)]
        keep0 = kg.make_shard_keep(0)
        keep1 = kg.make_shard_keep(1)
        got0 = [r["run_id"] for r in rows if keep0(r)]
        got1 = [r["run_id"] for r in rows if keep1(r)]
        self.assertEqual(got0, ["r0", "r2", "r4"])
        self.assertEqual(got1, ["r1", "r3", "r5"])
        # Limit applies to the global kept order, not per rank.
        keep0 = kg.make_shard_keep(0, limit=5)
        keep1 = kg.make_shard_keep(1, limit=5)
        got0 = [r["run_id"] for r in rows if keep0(r)]
        got1 = [r["run_id"] for r in rows if keep1(r)]
        self.assertEqual(got0, ["r0", "r2", "r4"])
        self.assertEqual(got1, ["r1", "r3"])
        # in_edition is applied before the global kept index.
        eligible = {"r0", "r2", "r3", "r4"}
        keep0 = kg.make_shard_keep(0, in_edition=lambda e: e["run_id"] in eligible)
        keep1 = kg.make_shard_keep(1, in_edition=lambda e: e["run_id"] in eligible)
        kept0 = [r["run_id"] for r in rows if keep0(r)]
        kept1 = [r["run_id"] for r in rows if keep1(r)]
        self.assertEqual(kept0, ["r0", "r3"])
        self.assertEqual(kept1, ["r2", "r4"])
        with self.assertRaises(ValueError):
            kg.make_shard_keep(0, limit=-1)
        with self.assertRaises(ValueError):
            kg.make_shard_keep(2)

    def test_expected_run_ids_plain_gzip_limit_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            write_jsonl(path, rows_for_ids(["a", "b", "c", "d"]))
            self.assertEqual(kg.expected_run_ids(path), ["a", "b", "c", "d"])
            self.assertEqual(kg.expected_run_ids(path, limit=3), ["a", "b", "c"])
            gz = Path(tmp) / "rows.jsonl.gz"
            write_jsonl(gz, rows_for_ids(["x", "y", "z"]), gz=True)
            self.assertEqual(kg.expected_run_ids(gz, limit=2), ["x", "y"])
            eligible = lambda e: e["run_id"] != "b"  # noqa: E731
            self.assertEqual(
                kg.expected_run_ids(path, in_edition=eligible, limit=2), ["a", "c"]
            )
            dup = Path(tmp) / "dup.jsonl"
            write_jsonl(dup, rows_for_ids(["a", "a"]))
            with self.assertRaises(ValueError):
                kg.expected_run_ids(dup)
            with self.assertRaises(ValueError):
                kg.expected_run_ids(path, limit=-1)

    def test_merge_success_order_counts_and_idempotent(self):
        ids = [f"r{i}" for i in range(6)]
        with tempfile.TemporaryDirectory() as tmp:
            out, proofs, rows_path = make_fixture(tmp, ids)
            doc = kg.merge_rank_outputs(out, proofs, kg.expected_run_ids(rows_path))
            self.assertIs(doc["verified"], True)
            self.assertEqual(doc["merged_rows"], 6)
            self.assertEqual(doc["expected_rows"], 6)
            self.assertEqual(doc["counts"], {"ok": 6})
            self.assertEqual(doc["device_indices"], [0, 1])
            self.assertEqual(doc["expected_counts"], {"total_rows": 6, "rank0_rows": 3, "rank1_rows": 3})
            merged = [
                json.loads(line)
                for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([r["run_id"] for r in merged], ids)
            self.assertEqual(kg.sha256_file(out / "results.jsonl"), doc["merged_sha256"])
            saved = json.loads((out / "eval-ranks.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["merged_sha256"], doc["merged_sha256"])
            self.assertEqual(len(saved["proofs"]), 2)
            # Idempotent second merge: identical merged bytes/hash.
            doc2 = kg.merge_rank_outputs(out, proofs, kg.expected_run_ids(rows_path))
            self.assertEqual(doc2["merged_sha256"], doc["merged_sha256"])
            self.assertEqual(kg.sha256_file(out / "results.jsonl"), doc["merged_sha256"])

    def test_merge_failures_are_loud(self):
        ids = [f"r{i}" for i in range(4)]

        def assert_merge_fails(mutator, needle=None):
            with tempfile.TemporaryDirectory() as tmp:
                out, proofs, rows = make_fixture(tmp, ids)
                expected = kg.expected_run_ids(rows)
                mutator(Path(tmp), out, proofs, expected)
                with self.assertRaises((RuntimeError, ValueError)) as ctx:
                    kg.merge_rank_outputs(out, proofs, expected)
                if needle:
                    self.assertIn(needle, str(ctx.exception))

        assert_merge_fails(
            lambda root, out, proofs, expected: (proofs / "proof_rank1.json").unlink(),
            "missing rank proof",
        )

        def wrong_world(root, out, proofs, expected):
            p = json.loads((proofs / "proof_rank0.json").read_text())
            p["world_size"] = 1
            kg.atomic_write_json(proofs / "proof_rank0.json", p)

        assert_merge_fails(wrong_world, "world_size")

        def same_device(root, out, proofs, expected):
            for rank in (0, 1):
                p = json.loads((proofs / f"proof_rank{rank}.json").read_text())
                p["device_index"] = 0
                kg.atomic_write_json(proofs / f"proof_rank{rank}.json", p)

        assert_merge_fails(same_device, "distinct devices")

        def zero_rank1(root, out, proofs, expected):
            results = out / "rank1" / "results.jsonl"
            write_jsonl(results, [])
            p = json.loads((proofs / "proof_rank1.json").read_text())
            p["rows"] = 0
            p["counts"] = {}
            p["results_sha256"] = kg.sha256_file(results)
            kg.atomic_write_json(proofs / "proof_rank1.json", p)
            p0 = json.loads((proofs / "proof_rank0.json").read_text())
            p0["rows"] = 2
            p0["counts"] = {"ok": 2}
            kg.atomic_write_json(proofs / "proof_rank0.json", p0)

        assert_merge_fails(zero_rank1, "zero rows")

        def wrong_rank_item(root, out, proofs, expected):
            results = out / "rank1" / "results.jsonl"
            rows = [json.loads(l) for l in results.read_text().splitlines()]
            rows[0]["run_id"] = "r0"  # rank0's item appears in rank1
            write_jsonl(results, rows)
            p = json.loads((proofs / "proof_rank1.json").read_text())
            p["results_sha256"] = kg.sha256_file(results)
            kg.atomic_write_json(proofs / "proof_rank1.json", p)

        assert_merge_fails(wrong_rank_item, "belongs to rank")

        def sha_mismatch(root, out, proofs, expected):
            p = json.loads((proofs / "proof_rank0.json").read_text())
            p["results_sha256"] = "0" * 64
            kg.atomic_write_json(proofs / "proof_rank0.json", p)

        assert_merge_fails(sha_mismatch, "results sha256")

        def count_mismatch(root, out, proofs, expected):
            p = json.loads((proofs / "proof_rank0.json").read_text())
            p["counts"] = {"error": 2}
            kg.atomic_write_json(proofs / "proof_rank0.json", p)

        assert_merge_fails(count_mismatch, "counts")

        def missing_expected(root, out, proofs, expected):
            expected.append("missing-row")

        assert_merge_fails(missing_expected, "proof row total")

    def test_merge_rejects_empty_expected_and_duplicate_expected(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, proofs, rows = make_fixture(tmp, ["r0", "r1"])
            with self.assertRaises(ValueError):
                kg.merge_rank_outputs(out, proofs, [])
            with self.assertRaises(ValueError):
                kg.merge_rank_outputs(out, proofs, ["r0", "r0"])

    def test_cli_merge_rows_mode(self):
        ids = ["r0", "r1", "r2"]
        with tempfile.TemporaryDirectory() as tmp:
            out, proofs, rows = make_fixture(tmp, ids)
            cmd = [
                sys.executable,
                str(Path(kg.__file__)),
                "merge",
                "--rows",
                str(rows),
                "--out-dir",
                str(out),
                "--proof-out",
                str(proofs),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertIs(summary["verified"], True)
            self.assertEqual(summary["rows"], 3)
            self.assertEqual(summary["counts"], {"ok": 3})
            self.assertTrue((out / "results.jsonl").is_file())
            self.assertTrue((out / "eval-ranks.json").is_file())


if __name__ == "__main__":
    unittest.main()
