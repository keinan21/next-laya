#!/usr/bin/env python3
"""Build and verify the Next-Laya release checksum ledger.

Outputs:
  MANIFEST.sha256  GNU sha256sum-compatible lines ``<64hex>  <posix rel path>``,
                   sorted by path. Contains NO timestamps and is byte-identical
                   when regenerated on the same worktree.
  MANIFEST.json    Provenance sidecar: schema ``next-laya-release-manifest/1``,
                   generated_at UTC, git HEAD/dirty flag, exclusions, files.

Scope (included when present):
  README.md, NOTICE.md, LICENSE, LICENSE.md, CITATION.cff, .gitignore,
  docs/** (markdown + docs/figures/*),
  data/manifests/audit.json,
  results-summary/** (committed summaries, metrics, stats, logs; raw per-row
    predictions/results/duplicate archives excluded: *.zip, *.jsonl,
    *.jsonl.gz, *.tar.gz, *.tgz, *.tar.gz.sha256),
  scripts/*.py (except this generator) and scripts/check_release.sh,
  notebooks/*.ipynb, huggingface/README.md,
  requirements-kaggle.txt, requirements-analysis.txt,
  environments/*.json, tests/**,
  Makefile, .github/workflows/*.yml.

Self-exclusion: MANIFEST.sha256, MANIFEST.json and scripts/build_manifest_sha256.py
are NOT listed in the ledger (avoids chicken-and-egg when regenerating and
committing). Everything else in scope is attested.

Exclusions (never listed): results/**, raw/**, *.zip, *.safetensors, *.pt,
__pycache__/ (and *.pyc), .env / .env.*, .slim/**, .git/**, .pytest_cache/**,
data/manifests/*.jsonl (gitignored; rebuild via scripts/build_manifests.py from
pinned upstream + audit.json hashes), root task_plan.md / findings.md /
progress.md, .ignore, and under results-summary/ only: raw per-row predictions/
results and duplicate archives (*.jsonl, *.jsonl.gz, *.tar.gz, *.tgz,
*.tar.gz.sha256). Plain .gz outside those patterns is NOT excluded.

Caveat: hashes attest file bytes at generation time; regenerate after any
content edit. git HEAD / dirty flag are recorded in MANIFEST.json only;
``--check`` does not require a clean git worktree unless ``--require-clean``.

Usage:
  python3 scripts/build_manifest_sha256.py --root . --out MANIFEST.sha256 \\
      --json MANIFEST.json
  python3 scripts/build_manifest_sha256.py --root . --check

Stdlib only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

SCHEMA = "next-laya-release-manifest/1"
GENERATOR_REL = "scripts/build_manifest_sha256.py"
LEDGER_FILES = ("MANIFEST.sha256", "MANIFEST.json")

REQUIRED_PATHS = (
    "README.md",
    "docs/06-sota-hardening-protocol.md",
    "docs/07-phase2-results.md",
    "huggingface/README.md",
    "requirements-kaggle.txt",
    "requirements-analysis.txt",
)

EXPLICIT_FILES = (
    "README.md",
    "NOTICE.md",
    "LICENSE",
    "LICENSE.md",
    "CITATION.cff",
    "requirements-kaggle.txt",
    "requirements-analysis.txt",
    "Makefile",
    ".gitignore",
    "huggingface/README.md",
    "data/manifests/audit.json",
    "scripts/check_release.sh",
)

EXCLUDED_DIR_NAMES = frozenset({".git", ".slim", ".pytest_cache", "__pycache__"})
EXCLUDED_ROOT_DIRS = frozenset({"results", "raw"})
EXCLUDED_ROOT_FILES = frozenset(
    {"task_plan.md", "findings.md", "progress.md", ".ignore"}
)
EXCLUDED_SUFFIXES = (".zip", ".safetensors", ".pt", ".pyc")
RESULTS_SUMMARY_RAW_SUFFIXES = (
    ".jsonl",
    ".jsonl.gz",
    ".tar.gz",
    ".tar.gz.sha256",
    ".tgz",
)

EXCLUSIONS = [
    "results/**",
    "raw/**",
    "*.zip",
    "results-summary/**/*.jsonl",
    "results-summary/**/*.jsonl.gz",
    "results-summary/**/*.tar.gz",
    "results-summary/**/*.tar.gz.sha256",
    "results-summary/**/*.tgz",
    "*.safetensors",
    "*.pt",
    "__pycache__/",
    "*.pyc",
    ".env",
    ".env.*",
    ".slim/**",
    ".git/**",
    ".pytest_cache/**",
    "data/manifests/*.jsonl",
    "task_plan.md",
    "findings.md",
    "progress.md",
    ".ignore",
    "MANIFEST.sha256",
    "MANIFEST.json",
    "scripts/build_manifest_sha256.py",
]

EXCLUSION_NOTES = [
    "results/**, raw/**, *.safetensors, *.pt: raw predictions/weights/zips are local or gitignored.",
    "*.zip: zip archives excluded by global pattern (including under results-summary; FT v3/v2 zips are local/gitignored).",
    "results-summary/**/*.jsonl, *.jsonl.gz, *.tar.gz, *.tgz, *.tar.gz.sha256: raw per-row predictions/results, duplicate tarballs, and sidecars are local/gitignored audit artifacts, not release-ledger files. Plain *.gz is not excluded.",
    "data/manifests/*.jsonl: gitignored; rebuildable via scripts/build_manifests.py from pinned upstream + data/manifests/audit.json hashes.",
    "MANIFEST.sha256, MANIFEST.json, scripts/build_manifest_sha256.py: excluded from their own ledger to avoid chicken-and-egg; regenerate after any content edit.",
    ".slim/**, .git/**, .pytest_cache/**, __pycache__/, task_plan.md/findings.md/progress.md, .ignore: local/tool state, not release artifacts.",
]

LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")


def is_excluded(rel: str) -> bool:
    """Return True if a POSIX relative path must never appear in the ledger."""
    parts = rel.split("/")
    if any(part in EXCLUDED_DIR_NAMES for part in parts):
        return True
    if parts[0] in EXCLUDED_ROOT_DIRS:
        return True
    if rel in EXCLUDED_ROOT_FILES or rel in LEDGER_FILES:
        return True
    if rel == GENERATOR_REL:
        return True
    if rel.startswith("data/manifests/") and rel.endswith(".jsonl"):
        return True
    name = parts[-1]
    if rel.startswith("results-summary/") and name.endswith(RESULTS_SUMMARY_RAW_SUFFIXES):
        return True
    if name == ".env" or name.startswith(".env."):
        return True
    if name.endswith(EXCLUDED_SUFFIXES):
        return True
    return False


def _posix_rel(path: Path, root: Path) -> str:
    rel = path.relative_to(root).as_posix()
    if rel.startswith("./"):
        rel = rel[2:]
    return rel


def _walk_dir(root: Path, rel_dir: str, out: set[str], suffixes: tuple[str, ...] | None = None) -> None:
    base = root / rel_dir
    if not base.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIR_NAMES)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if not path.is_file() or path.is_symlink():
                continue
            if suffixes is not None and not name.endswith(suffixes):
                continue
            out.add(_posix_rel(path, root))


def discover_files(root: Path) -> list[str]:
    candidates: set[str] = set()

    for rel in EXPLICIT_FILES:
        path = root / rel
        if path.is_file():
            candidates.add(rel)

    # docs/** (markdown, figures png/pdf)
    _walk_dir(root, "docs", candidates)
    # results-summary/** (committed summaries, metrics, stats, logs)
    _walk_dir(root, "results-summary", candidates)
    # scripts: *.py and check_release.sh
    _walk_dir(root, "scripts", candidates, suffixes=(".py", ".sh"))
    # notebooks: *.ipynb
    _walk_dir(root, "notebooks", candidates, suffixes=(".ipynb",))
    # environments: *.json
    _walk_dir(root, "environments", candidates, suffixes=(".json",))
    # tests/** if present
    _walk_dir(root, "tests", candidates)
    # .github/workflows/*.yml|*.yaml
    _walk_dir(root, ".github/workflows", candidates, suffixes=(".yml", ".yaml"))

    # Apply the exclusion policy; included paths are exactly the non-excluded
    # candidates (no forbidden path can survive this filter).
    included = [rel for rel in candidates if not is_excluded(rel)]
    return sorted(included, key=lambda p: p.encode("utf-8"))


def sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def git_state(root: Path) -> tuple[str | None, str | None, bool | None]:
    if shutil.which("git") is None:
        return None, None, None

    def run(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", "-C", str(root), *args],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except Exception:
            return None
        if proc.returncode != 0:
            return None
        return proc.stdout.strip()

    head = run("rev-parse", "HEAD")
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    status = run("status", "--porcelain")
    dirty = None if status is None else bool(status)
    return head, branch, dirty


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    return path


def display_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def check_required(root: Path) -> list[str]:
    return [rel for rel in REQUIRED_PATHS if not (root / rel).is_file()]


def generate(root: Path, out_path: Path, json_path: Path | None) -> int:
    missing_required = check_required(root)
    if missing_required:
        print(
            "FAIL: required path(s) missing: " + ", ".join(missing_required),
            file=sys.stderr,
        )
        return 1

    files = discover_files(root)
    records = []
    lines = []
    for rel in files:
        if "\n" in rel or "\\" in rel:
            print(f"FAIL: unsupported character in path: {rel!r}", file=sys.stderr)
            return 1
        digest, size = sha256_file(root / rel)
        records.append({"path": rel, "sha256": digest, "bytes": size})
        lines.append(f"{digest}  {rel}\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(lines)

    if json_path is not None:
        head, branch, dirty = git_state(root)
        payload = {
            "schema": SCHEMA,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "root": ".",
            "manifest_sha256": display_path(root, out_path),
            "git_head": head,
            "git_branch": branch,
            "git_dirty": dirty,
            "file_count": len(records),
            "total_bytes": sum(r["bytes"] for r in records),
            "required_paths": list(REQUIRED_PATHS),
            "exclusions": list(EXCLUSIONS),
            "exclusion_notes": list(EXCLUSION_NOTES),
            "files": records,
        }
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")

    print(
        f"wrote {len(records)} entries to {display_path(root, out_path)}"
        + (f" and {display_path(root, json_path)}" if json_path is not None else "")
    )
    return 0


def check(root: Path, out_path: Path, require_clean: bool) -> int:
    errors: list[str] = []

    if not out_path.is_file():
        print(f"FAIL: manifest not found: {out_path}", file=sys.stderr)
        return 1

    missing_required = check_required(root)
    if missing_required:
        print(
            "FAIL: required path(s) missing: " + ", ".join(missing_required),
            file=sys.stderr,
        )
        return 1

    entries: dict[str, str] = {}
    with open(out_path, "r", encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, 1):
            line = raw.rstrip("\n")
            if not line.strip():
                continue
            if line.startswith("#"):
                errors.append(f"line {lineno}: comments not allowed in deterministic manifest")
                continue
            match = LINE_RE.match(line)
            if not match:
                errors.append(f"line {lineno}: malformed sha256sum line")
                continue
            digest, rel = match.groups()
            if rel.startswith("/") or rel.startswith("./") or ".." in PurePosixPath(rel).parts:
                errors.append(f"line {lineno}: path must be normalized relative POSIX: {rel}")
                continue
            if is_excluded(rel):
                errors.append(f"line {lineno}: forbidden/excluded path listed: {rel}")
                continue
            if rel in entries:
                errors.append(f"line {lineno}: duplicate entry: {rel}")
                continue
            entries[rel] = digest

    expected = set(discover_files(root))

    for rel in sorted(expected - set(entries), key=lambda p: p.encode("utf-8")):
        errors.append(f"missing from manifest: {rel}")

    for rel in sorted(set(entries) - expected, key=lambda p: p.encode("utf-8")):
        errors.append(f"extra entry (not in current scope or file gone): {rel}")

    for rel in sorted(set(entries) & expected, key=lambda p: p.encode("utf-8")):
        path = root / rel
        try:
            actual, _ = sha256_file(path)
        except OSError as exc:
            errors.append(f"unreadable: {rel}: {exc}")
            continue
        if actual != entries[rel]:
            errors.append(f"sha256 mismatch: {rel} (expected {entries[rel]}, got {actual})")

    if require_clean:
        head, _branch, dirty = git_state(root)
        if head is None or dirty is None:
            errors.append("cannot verify clean git worktree (git unavailable or not a repo)")
        elif dirty:
            errors.append("git worktree is dirty (--require-clean)")

    if errors:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        print(f"FAIL: manifest check failed with {len(errors)} error(s)", file=sys.stderr)
        return 1

    print(f"OK: {len(entries)} files verified against {out_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default=".", help="repository root (default: .)")
    parser.add_argument(
        "--out",
        default="MANIFEST.sha256",
        help="sha256 ledger path, relative to root unless absolute",
    )
    parser.add_argument(
        "--json",
        default="MANIFEST.json",
        help="provenance JSON path, relative to root unless absolute (generation only)",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="do not write the provenance JSON sidecar",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing ledger against current files (fails nonzero on mismatch/missing/extra)",
    )
    parser.add_argument(
        "--require-clean",
        action="store_true",
        help="with --check, also fail unless git worktree is clean",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"FAIL: root not a directory: {root}", file=sys.stderr)
        return 1

    out_path = resolve_path(root, args.out)
    if args.check:
        return check(root, out_path, args.require_clean)

    json_path = None if args.no_json else resolve_path(root, args.json)
    if json_path is not None and json_path.resolve() == out_path.resolve():
        print("FAIL: --json and --out must differ", file=sys.stderr)
        return 1
    return generate(root, out_path, json_path)


if __name__ == "__main__":
    sys.exit(main())
