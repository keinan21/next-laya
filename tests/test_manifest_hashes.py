"""Tests for scripts/build_manifest_sha256.py against synthetic worktrees."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "build_manifest_sha256.py"
LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def load_generator():
    spec = importlib.util.spec_from_file_location("build_manifest_sha256", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


INCLUDED = {
    ".gitignore": "*.zip\n",
    "README.md": "readme\n",
    "NOTICE.md": "notice\n",
    "docs/06-sota-hardening-protocol.md": "doc06\n",
    "docs/07-phase2-results.md": "doc07\n",
    "docs/figures/a.png": "pngbytes",
    "huggingface/README.md": "card\n",
    "requirements-kaggle.txt": "laya==0.7.0\n",
    "requirements-analysis.txt": "numpy==2.3.5\n",
    "scripts/foo.py": "print('foo')\n",
    "scripts/check_release.sh": "#!/usr/bin/env bash\nexit 0\n",
    "notebooks/x.ipynb": "{}\n",
    "data/manifests/audit.json": '{"schema": "audit"}\n',
    "results-summary/foo.csv": "a,b\n1,2\n",
    "tests/test_x.py": "import unittest\n",
    "environments/x.json": "{}\n",
    ".github/workflows/checks.yml": "name: checks\n",
    "Makefile": "all:\n\ttrue\n",
}

EXCLUDED = {
    "results/a.txt": "raw result\n",
    "raw/a.txt": "raw\n",
    "results-summary/x.zip": "zipdata",
    "scripts/model.safetensors": "weights",
    "scripts/w.pt": "weights",
    "tests/__pycache__/a.pyc": "pyc",
    "tests/.env": "SECRET=1\n",
    ".env.local": "SECRET=1\n",
    ".slim/a.md": "plan\n",
    "data/manifests/x.jsonl": "{}\n",
    "task_plan.md": "plan\n",
    "findings.md": "findings\n",
    "progress.md": "progress\n",
    ".ignore": "ignore\n",
    "scripts/build_manifest_sha256.py": "# fake generator\n",
    "scripts/__pycache__/x.py": "pyc\n",
    ".pytest_cache/state": "cache\n",
    "results-summary/x/pred_rows_test.jsonl.gz": "raw\n",
    "results-summary/x/full/results.jsonl.gz": "raw\n",
    "results-summary/x/sample20/results.jsonl": "raw\n",
    "results-summary/x/smoke/smoke.jsonl": "raw\n",
    "results-summary/x/return.tar.gz": "tarball\n",
    "results-summary/x/return.tar.gz.sha256": "hex\n",
    "results-summary/x/y.tgz": "tarball\n",
}


def write_tree(base: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = base / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


def run_generator(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=60,
    )


class ExcludedPayloadBuild(unittest.TestCase):
    def make_tree(self, tmp: str, extra: dict[str, str] | None = None) -> Path:
        base = Path(tmp)
        write_tree(base, INCLUDED)
        write_tree(base, EXCLUDED)
        if extra:
            write_tree(base, extra)
        return base


class ManifestGeneratorTests(ExcludedPayloadBuild):
    def test_generate_ledger_and_json_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            proc = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--json", "MANIFEST.json"
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertIn("wrote", proc.stdout)

            ledger_bytes = (base / "MANIFEST.sha256").read_bytes()
            self.assertNotIn(b"\r", ledger_bytes)
            lines = ledger_bytes.decode("utf-8").splitlines()
            self.assertTrue(lines)
            parsed: dict[str, str] = {}
            previous: bytes | None = None
            for line in lines:
                match = LINE_RE.match(line)
                self.assertIsNotNone(match, msg=f"malformed line: {line!r}")
                digest, rel = match.groups()
                if previous is not None:
                    self.assertLess(previous, rel.encode("utf-8"), msg="not sorted")
                previous = rel.encode("utf-8")
                parsed[rel] = digest
                actual = hashlib.sha256((base / rel).read_bytes()).hexdigest()
                self.assertEqual(digest, actual, rel)

            self.assertEqual(set(parsed), set(INCLUDED))
            for rel in INCLUDED:
                self.assertIn(rel, parsed)
            for rel in EXCLUDED:
                self.assertNotIn(rel, parsed)
            self.assertNotIn("MANIFEST.sha256", parsed)
            self.assertNotIn("MANIFEST.json", parsed)
            self.assertNotIn("scripts/build_manifest_sha256.py", parsed)

            payload = json.loads((base / "MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(
                set(payload),
                {
                    "schema", "generated_at", "root", "manifest_sha256", "git_head",
                    "git_branch", "git_dirty", "file_count", "total_bytes",
                    "required_paths", "exclusions", "exclusion_notes", "files",
                },
            )
            self.assertEqual(payload["schema"], "next-laya-release-manifest/1")
            self.assertEqual(payload["root"], ".")
            self.assertEqual(payload["manifest_sha256"], "MANIFEST.sha256")
            self.assertEqual(payload["file_count"], len(INCLUDED))
            self.assertEqual(
                payload["total_bytes"], sum(len(v.encode()) for v in INCLUDED.values())
            )
            self.assertEqual(
                payload["required_paths"],
                [
                    "README.md",
                    "docs/06-sota-hardening-protocol.md",
                    "docs/07-phase2-results.md",
                    "huggingface/README.md",
                    "requirements-kaggle.txt",
                    "requirements-analysis.txt",
                ],
            )
            self.assertIn("results/**", payload["exclusions"])
            self.assertIn("MANIFEST.sha256", payload["exclusions"])
            self.assertIn(
                "scripts/build_manifest_sha256.py", payload["exclusions"]
            )
            self.assertTrue(payload["exclusion_notes"])
            self.assertEqual(
                [entry["path"] for entry in payload["files"]],
                sorted(INCLUDED, key=lambda p: p.encode("utf-8")),
            )
            for entry in payload["files"]:
                self.assertEqual(set(entry), {"path", "sha256", "bytes"})
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                data = (base / entry["path"]).read_bytes()
                self.assertEqual(entry["bytes"], len(data))
                self.assertEqual(entry["sha256"], hashlib.sha256(data).hexdigest())

    def test_regeneration_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            args = ("--root", str(base), "--out", "MANIFEST.sha256")
            first = run_generator(*args)
            self.assertEqual(first.returncode, 0, msg=first.stdout + first.stderr)
            ledger1 = (base / "MANIFEST.sha256").read_bytes()
            second = run_generator(*args)
            self.assertEqual(second.returncode, 0, msg=second.stdout + second.stderr)
            ledger2 = (base / "MANIFEST.sha256").read_bytes()
            self.assertEqual(ledger1, ledger2)

    def test_no_json_flag_writes_only_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            proc = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--no-json"
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
            self.assertTrue((base / "MANIFEST.sha256").is_file())
            self.assertFalse((base / "MANIFEST.json").exists())

    def test_same_out_and_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            proc = run_generator(
                "--root", str(base), "--out", "M", "--json", "M"
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("must differ", proc.stderr)

    def test_generate_missing_required_path_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = dict(INCLUDED)
            files.pop("docs/07-phase2-results.md")
            write_tree(Path(tmp), files)
            proc = run_generator(
                "--root", tmp, "--out", "MANIFEST.sha256", "--json", "MANIFEST.json"
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("required path(s) missing", proc.stderr)
            self.assertIn("docs/07-phase2-results.md", proc.stderr)
            self.assertFalse((Path(tmp) / "MANIFEST.sha256").exists())


class ManifestCheckTests(ExcludedPayloadBuild):
    def test_check_passes_clean_then_fails_on_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            gen = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--no-json"
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stdout + gen.stderr)
            ok = run_generator("--root", str(base), "--out", "MANIFEST.sha256", "--check")
            self.assertEqual(ok.returncode, 0, msg=ok.stdout + ok.stderr)
            self.assertIn("OK:", ok.stdout)

            target = base / "scripts" / "foo.py"
            target.write_bytes(target.read_bytes() + b"# tamper\n")
            bad = run_generator("--root", str(base), "--out", "MANIFEST.sha256", "--check")
            self.assertEqual(bad.returncode, 1)
            self.assertIn("sha256 mismatch: scripts/foo.py", bad.stderr)

    def test_check_fails_on_deleted_and_added_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            gen = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--no-json"
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stdout + gen.stderr)

            (base / "tests" / "test_x.py").unlink()
            deleted = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(deleted.returncode, 1)
            self.assertIn("extra entry", deleted.stderr)

            (base / "tests" / "test_x.py").write_text("import unittest\n", encoding="utf-8")
            (base / "tests" / "test_new.py").write_text("x = 1\n", encoding="utf-8")
            added = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(added.returncode, 1)
            self.assertIn("missing from manifest: tests/test_new.py", added.stderr)

    def test_check_missing_ledger_and_missing_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            absent = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(absent.returncode, 1)
            self.assertIn("manifest not found", absent.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            files = dict(INCLUDED)
            files.pop("requirements-analysis.txt")
            write_tree(Path(tmp), files)
            (Path(tmp) / "MANIFEST.sha256").write_text("", encoding="utf-8")
            proc = run_generator(
                "--root", tmp, "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("required path(s) missing", proc.stderr)

    def test_require_clean_fails_without_git_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            gen = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--no-json"
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stdout + gen.stderr)
            plain = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(plain.returncode, 0, msg=plain.stdout + plain.stderr)
            clean = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check",
                "--require-clean",
            )
            self.assertEqual(clean.returncode, 1)
            self.assertIn("cannot verify clean git worktree", clean.stderr)

    def test_check_rejects_forbidden_entries_and_malformed_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            gen = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--no-json"
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stdout + gen.stderr)
            ledger = base / "MANIFEST.sha256"
            original = ledger.read_text(encoding="utf-8")

            forbidden = (
                "0" * 64 + "  results-summary/x.zip\n"
                + "1" * 64 + "  scripts/build_manifest_sha256.py\n"
                + "2" * 64 + "  data/manifests/x.jsonl\n"
            )
            ledger.write_text(original + forbidden, encoding="utf-8")
            proc = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("forbidden/excluded path listed: results-summary/x.zip", proc.stderr)
            self.assertIn(
                "forbidden/excluded path listed: scripts/build_manifest_sha256.py",
                proc.stderr,
            )
            self.assertIn(
                "forbidden/excluded path listed: data/manifests/x.jsonl", proc.stderr
            )

            ledger.write_text("# comment\n" + original, encoding="utf-8")
            comment = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(comment.returncode, 1)
            self.assertIn("comments not allowed", comment.stderr)

            # Duplicate entry also rejected.
            ledger.write_text(original + original.splitlines(True)[0], encoding="utf-8")
            dup = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(dup.returncode, 1)
            self.assertIn("duplicate entry", dup.stderr)

    def test_check_rejects_path_traversal_and_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.make_tree(tmp)
            gen = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--no-json"
            )
            self.assertEqual(gen.returncode, 0, msg=gen.stdout + gen.stderr)
            ledger = base / "MANIFEST.sha256"
            original = ledger.read_text(encoding="utf-8")
            ledger.write_text(
                original
                + "3" * 64 + "  ../outside.txt\n"
                + "4" * 64 + "  /etc/passwd\n",
                encoding="utf-8",
            )
            proc = run_generator(
                "--root", str(base), "--out", "MANIFEST.sha256", "--check"
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn("path must be normalized relative POSIX", proc.stderr)


class ExclusionPolicyUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gen = load_generator()

    def test_is_excluded_true_cases(self):
        for rel in (
            "results/a",
            "raw/a",
            "results-summary/x/pred_rows_test.jsonl.gz",
            "results-summary/x/full/results.jsonl.gz",
            "results-summary/x/sample20/results.jsonl",
            "results-summary/x/smoke/smoke.jsonl",
            "results-summary/x/return.tar.gz",
            "results-summary/x/return.tar.gz.sha256",
            "results-summary/x/y.tgz",
            "x.zip",
            "nested/results-summary/x.zip",
            "model.safetensors",
            "w.pt",
            "tests/__pycache__/a.pyc",
            "scripts/__pycache__/x.py",
            ".env",
            "tests/.env",
            ".env.local",
            ".slim/a",
            ".git/config",
            ".pytest_cache/x",
            "data/manifests/x.jsonl",
            "task_plan.md",
            "findings.md",
            "progress.md",
            ".ignore",
            "MANIFEST.sha256",
            "MANIFEST.json",
            "scripts/build_manifest_sha256.py",
        ):
            with self.subTest(rel=rel):
                self.assertTrue(self.gen.is_excluded(rel))

    def test_is_excluded_false_cases(self):
        for rel in (
            ".gitignore",
            "README.md",
            "NOTICE.md",
            "scripts/foo.py",
            "scripts/check_release.sh",
            "notebooks/x.ipynb",
            "docs/figures/a.png",
            "data/manifests/audit.json",
            "results-summary/foo.csv",
            "tests/test_x.py",
            "environments/x.json",
            ".github/workflows/checks.yml",
            "Makefile",
        ):
            with self.subTest(rel=rel):
                self.assertFalse(self.gen.is_excluded(rel))

    def test_discover_files_scoped_sorted_and_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            write_tree(base, INCLUDED)
            write_tree(base, EXCLUDED)
            found = self.gen.discover_files(base)
            self.assertEqual(found, sorted(INCLUDED, key=lambda p: p.encode("utf-8")))
            self.assertEqual(len(found), len(set(found)))

    def test_constants(self):
        self.assertEqual(self.gen.SCHEMA, "next-laya-release-manifest/1")
        self.assertEqual(
            self.gen.REQUIRED_PATHS,
            (
                "README.md",
                "docs/06-sota-hardening-protocol.md",
                "docs/07-phase2-results.md",
                "huggingface/README.md",
                "requirements-kaggle.txt",
                "requirements-analysis.txt",
            ),
        )
        self.assertEqual(
            self.gen.LEDGER_FILES, ("MANIFEST.sha256", "MANIFEST.json")
        )
        self.assertEqual(
            self.gen.GENERATOR_REL, "scripts/build_manifest_sha256.py"
        )


if __name__ == "__main__":
    unittest.main()
