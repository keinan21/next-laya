#!/usr/bin/env python3
"""Two-rank Kaggle T4 runner helpers for the Next-Laya Decision Index eval.

This module is intentionally importable without torch, transformers, or laya.
Torch and the Decision Index kit are imported lazily inside ``shard`` /
``merge`` runtime paths.  The pure helpers cover deterministic rank striding,
rank proof construction/validation, and disjoint verified merging.

Usage under torchrun (both ranks):

    torchrun --standalone --nproc_per_node=2 jev_kaggle_two_gpu.py shard \
        --rows <rows.jsonl[.gz]> [--suite-dir <dir> --edition 0.3] \
        --out-dir <run_dir> --proof-out <proof_dir> \
        --engine-options-json '{"checkpoint": "...", "revision": "..."}' \
        [--compact|--no-compact] [--limit N]

The parent then runs (CPU-only, no torch needed):

    python jev_kaggle_two_gpu.py merge \
        --rows <rows.jsonl[.gz]> [--suite-dir <dir> --edition 0.3] \
        --out-dir <run_dir> --proof-out <proof_dir> [--limit N]
"""

from __future__ import annotations

import argparse
import collections
import copy
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ENGINE_NAME = "jev_next_laya_engine:NextLayaEngine"
EXPECTED_WORLD_SIZE = 2
EXPECTED_RANKS = (0, 1)
PROOF_FILENAME = "proof_rank{rank}.json"
SECRET_KEY_FRAGMENTS = ("token", "secret", "password", "api_key", "apikey")


# ---------------------------------------------------------------------------
# Small filesystem/JSON helpers (stdlib only)
# ---------------------------------------------------------------------------


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def atomic_write_json(path, value) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(tmp, target)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path, complete_lines_only: bool = False):
    target = Path(path)
    opener = gzip.open if target.suffix == ".gz" else open
    with opener(target, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if complete_lines_only and not line.endswith("\n"):
                raise ValueError(
                    f"{target}: incomplete trailing line {line_number}"
                )
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except Exception as exc:  # noqa: BLE001
                raise ValueError(
                    f"{target}:{line_number}: invalid JSON: {exc}"
                ) from exc


def normalize_row_paths(rows) -> list[Path]:
    if isinstance(rows, (str, os.PathLike)):
        return [Path(rows)]
    if isinstance(rows, (list, tuple)):
        paths = [Path(item) for item in rows]
        if not paths:
            raise ValueError("row paths list must not be empty")
        return paths
    raise ValueError(f"unsupported rows path type: {type(rows).__name__}")


def _normalize_counts(counts) -> dict[str, int]:
    if not isinstance(counts, dict):
        raise ValueError(f"counts must be a dict, got {counts!r}")
    out: dict[str, int] = {}
    for key, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid count {key!r}={value!r}")
        if value:
            out[str(key)] = value
    return out


def _validate_limit(limit):
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit!r}")
    return limit


def _run_id_from_result(row) -> str:
    if not isinstance(row, dict):
        raise RuntimeError("result row must be a JSON object")
    rid = row.get("run_id")
    if rid is None and isinstance(row.get("_evaluation"), dict):
        rid = row["_evaluation"].get("run_id")
    if not isinstance(rid, str) or not rid:
        raise RuntimeError(f"result row has no valid run_id: {row!r}")
    return rid


# ---------------------------------------------------------------------------
# Rank environment / options / striding (pure, unit-testable)
# ---------------------------------------------------------------------------


def read_rank_env(env=None) -> dict:
    source = os.environ if env is None else env
    values = {}
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        raw = source.get(key)
        if raw is None or str(raw).strip() == "":
            raise RuntimeError(
                f"environment variable {key} missing; invoke under "
                "`torchrun --standalone --nproc_per_node=2`"
            )
        try:
            values[key.lower()] = int(raw)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"invalid {key}={raw!r}") from exc
    return {
        "rank": values["rank"],
        "local_rank": values["local_rank"],
        "world_size": values["world_size"],
    }


def validate_rank_env(
    *, rank, local_rank, world_size, cuda_available, device_count
) -> dict:
    if int(world_size) != EXPECTED_WORLD_SIZE:
        raise RuntimeError(
            f"WORLD_SIZE={world_size!r} != {EXPECTED_WORLD_SIZE}; "
            "2xT4 sharding requires exactly 2 ranks (no 1-GPU fallback)"
        )
    if not bool(cuda_available):
        raise RuntimeError("CUDA is not available; 2xT4 sharding requires CUDA")
    if int(device_count) != EXPECTED_WORLD_SIZE:
        raise RuntimeError(
            f"torch.cuda.device_count()={device_count!r} != {EXPECTED_WORLD_SIZE}; "
            "exactly 2 T4 GPUs are required (no 1-GPU fallback)"
        )
    if int(rank) not in EXPECTED_RANKS:
        raise RuntimeError(f"rank {rank!r} not in {EXPECTED_RANKS}")
    if int(local_rank) not in EXPECTED_RANKS:
        raise RuntimeError(f"local_rank {local_rank!r} not in {EXPECTED_RANKS}")
    return {
        "rank": int(rank),
        "local_rank": int(local_rank),
        "world_size": int(world_size),
        "cuda_available": True,
        "device_count": int(device_count),
    }


def parse_engine_options_json(raw) -> dict:
    if isinstance(raw, dict):
        options = copy.deepcopy(raw)
    elif isinstance(raw, str):
        try:
            options = json.loads(raw)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid engine options JSON: {exc}") from exc
    else:
        raise ValueError("engine options must be a JSON object string or dict")
    if not isinstance(options, dict):
        raise ValueError("engine options JSON must be an object")
    return options


def rank_engine_options(base_options: dict, local_rank: int) -> dict:
    """Return per-rank options, injecting ``device=cuda:{local_rank}``."""
    rank = int(local_rank)
    if rank not in EXPECTED_RANKS:
        raise ValueError(f"local_rank {local_rank!r} not in {EXPECTED_RANKS}")
    if not isinstance(base_options, dict):
        raise ValueError("base engine options must be a dict")
    expected_device = f"cuda:{rank}"
    options = copy.deepcopy(base_options)
    if "device" in options and options.get("device") != expected_device:
        raise ValueError(
            f"user-supplied engine device {options.get('device')!r} does not "
            f"match shard device {expected_device!r}"
        )
    options["device"] = expected_device
    return options


def sanitize_engine_options(options: dict) -> dict:
    """Drop any accidental secret-looking option keys before writing proofs."""
    if not isinstance(options, dict):
        raise ValueError("engine options must be a dict")
    clean = {}
    for key, value in options.items():
        lowered = str(key).lower()
        if any(fragment in lowered for fragment in SECRET_KEY_FRAGMENTS):
            clean[str(key)] = "<redacted>"
        else:
            clean[str(key)] = value
    return clean


def make_shard_keep(rank: int, in_edition=None, limit=None):
    """Deterministic kept-row stride: kept index % 2 == rank.

    The kept index counts only rows accepted by ``in_edition`` (if supplied),
    before this rank's stride filter.  Thus both ranks see the same global
    kept order and split it disjointly.  ``limit`` truncates the global kept
    order (not each rank independently).
    """
    rank = int(rank)
    if rank not in EXPECTED_RANKS:
        raise ValueError(f"rank {rank!r} not in {EXPECTED_RANKS}")
    limit = _validate_limit(limit)
    state = {"kept_index": 0}

    def keep(evaluation) -> bool:
        if in_edition is not None and not in_edition(evaluation):
            return False
        index = state["kept_index"]
        if limit is not None and index >= limit:
            return False
        state["kept_index"] += 1
        return index % EXPECTED_WORLD_SIZE == rank

    return keep


def expected_run_ids(row_paths, in_edition=None, limit=None) -> list[str]:
    paths = normalize_row_paths(row_paths)
    limit = _validate_limit(limit)
    ids: list[str] = []
    seen: set[str] = set()
    kept = 0
    for path in paths:
        if limit is not None and kept >= limit:
            break
        for row in read_jsonl(path):
            if not isinstance(row, dict) or not isinstance(
                row.get("_evaluation"), dict
            ):
                raise ValueError(f"{path}: row missing _evaluation object")
            evaluation = row["_evaluation"]
            if in_edition is not None and not in_edition(evaluation):
                continue
            if limit is not None and kept >= limit:
                break
            rid = evaluation.get("run_id")
            if not isinstance(rid, str) or not rid:
                raise ValueError(f"{path}: row has invalid run_id {rid!r}")
            if rid in seen:
                raise ValueError(f"{path}: duplicate run_id in rows: {rid!r}")
            seen.add(rid)
            ids.append(rid)
            kept += 1
    return ids


def load_mode_context(rows=None, suite_dir=None, edition="0.3") -> dict:
    """Load suite (strict verified) or plain rows context; kit imported lazily."""
    if suite_dir:
        from decision_index.suite.io import Suite

        suite = Suite(str(suite_dir), edition or None)
        verification = suite.verify(strict=True)
        if not isinstance(verification, dict) or not verification.get("match"):
            raise RuntimeError(f"strict suite verification failed: {verification}")
        return {
            "mode": "suite",
            "suite": suite,
            "suite_dir": str(suite_dir),
            "edition": str(edition),
            "row_paths": [Path(p) for p in suite.row_paths],
            "runner_rows": list(suite.row_paths),
            "in_edition": suite.in_edition,
            "corpus_sha256": verification["sha256"],
        }
    if rows is None:
        raise ValueError("either --rows or --suite-dir is required")
    path = Path(rows)
    if not path.is_file():
        raise FileNotFoundError(f"rows file not found: {path}")
    return {
        "mode": "rows",
        "suite": None,
        "suite_dir": None,
        "edition": None,
        "row_paths": [path],
        "runner_rows": str(path),
        "in_edition": None,
        "corpus_sha256": None,
    }


def rank_output_dir(out_dir, rank: int) -> Path:
    rank = int(rank)
    if rank not in EXPECTED_RANKS:
        raise ValueError(f"rank {rank!r} not in {EXPECTED_RANKS}")
    return Path(out_dir) / f"rank{rank}"


def proof_path(proof_dir, rank: int) -> Path:
    rank = int(rank)
    if rank not in EXPECTED_RANKS:
        raise ValueError(f"rank {rank!r} not in {EXPECTED_RANKS}")
    return Path(proof_dir) / PROOF_FILENAME.format(rank=rank)


def resolve_kit_commit() -> str | None:
    explicit = os.environ.get("JEV_KIT_COMMIT")
    if explicit:
        return explicit.strip() or None
    candidates = []
    env_dir = os.environ.get("JEV_KIT_DIR") or os.environ.get("KIT_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    try:
        import decision_index

        candidates.insert(
            0, Path(decision_index.__file__).resolve().parent.parent
        )
    except Exception:  # noqa: BLE001
        pass
    for candidate in candidates:
        if not (candidate / ".git").exists():
            continue
        result = subprocess.run(
            ["git", "-C", str(candidate), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    return None


# ---------------------------------------------------------------------------
# Rank proof + merge
# ---------------------------------------------------------------------------


def build_proof(
    *,
    rank,
    local_rank,
    world_size,
    device_count,
    device_index,
    device_name,
    torch_version,
    cuda_version,
    counts,
    rows,
    peak_allocated_mb,
    peak_reserved_mb,
    seconds,
    results_sha256,
    engine_options,
    engine=ENGINE_NAME,
    kit_commit=None,
    results_file=None,
) -> dict:
    return {
        "rank": int(rank),
        "local_rank": int(local_rank),
        "world_size": int(world_size),
        "device_count": int(device_count),
        "device_index": int(device_index),
        "device_name": str(device_name),
        "torch": str(torch_version),
        "cuda": None if cuda_version is None else str(cuda_version),
        "counts": _normalize_counts(counts),
        "rows": int(rows),
        "peak_allocated_mb": round(float(peak_allocated_mb), 3),
        "peak_reserved_mb": round(float(peak_reserved_mb), 3),
        "seconds": round(float(seconds), 3),
        "results_file": None if results_file is None else str(results_file),
        "results_sha256": str(results_sha256),
        "engine": str(engine),
        "engine_options": sanitize_engine_options(engine_options),
        "kit_commit": kit_commit,
    }


def _proof_int(proof: dict, key: str) -> int:
    value = proof.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise RuntimeError(f"proof {key!r} must be an integer, got {value!r}")
    return value


def _validate_proof(proof, expected_rank: int) -> dict:
    if not isinstance(proof, dict):
        raise RuntimeError(f"proof rank {expected_rank} is not a JSON object")
    if _proof_int(proof, "rank") != expected_rank:
        raise RuntimeError(
            f"proof rank mismatch: file rank {expected_rank} has rank={proof.get('rank')!r}"
        )
    local_rank = _proof_int(proof, "local_rank")
    world_size = _proof_int(proof, "world_size")
    device_count = _proof_int(proof, "device_count")
    device_index = _proof_int(proof, "device_index")
    rows = _proof_int(proof, "rows")
    if world_size != EXPECTED_WORLD_SIZE:
        raise RuntimeError(
            f"proof rank {expected_rank}: world_size={world_size} != {EXPECTED_WORLD_SIZE}"
        )
    if device_count != EXPECTED_WORLD_SIZE:
        raise RuntimeError(
            f"proof rank {expected_rank}: device_count={device_count} != {EXPECTED_WORLD_SIZE}"
        )
    if local_rank not in EXPECTED_RANKS:
        raise RuntimeError(
            f"proof rank {expected_rank}: local_rank={local_rank} not in {EXPECTED_RANKS}"
        )
    if device_index not in EXPECTED_RANKS:
        raise RuntimeError(
            f"proof rank {expected_rank}: device_index={device_index} not in {EXPECTED_RANKS}"
        )
    device_name = proof.get("device_name")
    if not isinstance(device_name, str) or not device_name.strip():
        raise RuntimeError(f"proof rank {expected_rank}: missing device_name")
    counts = _normalize_counts(proof.get("counts"))
    if rows < 0:
        raise RuntimeError(f"proof rank {expected_rank}: negative rows {rows}")
    if sum(counts.values()) != rows:
        raise RuntimeError(
            f"proof rank {expected_rank}: counts sum {sum(counts.values())} != rows {rows}"
        )
    for key in ("peak_allocated_mb", "peak_reserved_mb", "seconds"):
        value = proof.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RuntimeError(f"proof rank {expected_rank}: invalid {key}={value!r}")
        if float(value) < 0:
            raise RuntimeError(f"proof rank {expected_rank}: negative {key}={value!r}")
    results_sha = proof.get("results_sha256")
    if not isinstance(results_sha, str) or len(results_sha) != 64:
        raise RuntimeError(
            f"proof rank {expected_rank}: missing/invalid results_sha256"
        )
    return proof


def _validate_proof_pair(proofs: list[dict]) -> None:
    if len(proofs) != EXPECTED_WORLD_SIZE:
        raise RuntimeError(f"expected {EXPECTED_WORLD_SIZE} proofs, got {len(proofs)}")
    for proof in proofs:
        if proof is None:
            raise RuntimeError("missing rank proof")
    ranks = {int(p["rank"]) for p in proofs}
    local_ranks = {int(p["local_rank"]) for p in proofs}
    device_indices = {int(p["device_index"]) for p in proofs}
    if ranks != set(EXPECTED_RANKS):
        raise RuntimeError(f"proof ranks {sorted(ranks)} != {list(EXPECTED_RANKS)}")
    if local_ranks != set(EXPECTED_RANKS):
        raise RuntimeError(
            f"proof local_ranks {sorted(local_ranks)} != {list(EXPECTED_RANKS)}"
        )
    if device_indices != set(EXPECTED_RANKS):
        raise RuntimeError(
            f"distinct devices not proven: device_indices={sorted(device_indices)} "
            f"!= {list(EXPECTED_RANKS)}"
        )
    for proof in proofs:
        if int(proof["rows"]) <= 0:
            raise RuntimeError(
                f"rank {proof['rank']} processed zero rows; both ranks must do real work"
            )


def merge_rank_outputs(out_dir, proof_dir, expected_ids) -> dict:
    """Verify two rank shards and merge them in expected row order.

    Pure stdlib; fails loudly on missing/overlapping/wrong-shard results,
    proof mismatches, or count discrepancies.
    """
    out = Path(out_dir)
    proof_root = Path(proof_dir)
    expected = list(expected_ids)
    if not expected:
        raise ValueError("expected run_ids is empty; refusing empty merge")
    if len(set(expected)) != len(expected):
        raise ValueError("duplicate run_id in expected_run_ids")
    expected_index = {rid: index for index, rid in enumerate(expected)}

    proofs: list[dict] = []
    for rank in EXPECTED_RANKS:
        path = proof_path(proof_root, rank)
        if not path.is_file():
            raise RuntimeError(f"missing rank proof: {path}")
        try:
            proof = read_json(path)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"cannot read rank proof {path}: {exc}") from exc
        proofs.append(_validate_proof(proof, rank))
    _validate_proof_pair(proofs)

    if sum(int(p["rows"]) for p in proofs) != len(expected):
        raise RuntimeError(
            f"proof row total {sum(int(p['rows']) for p in proofs)} != "
            f"expected rows {len(expected)}"
        )

    rank_rows: dict[int, dict[str, dict]] = {}
    for rank in EXPECTED_RANKS:
        results_path = out / f"rank{rank}" / "results.jsonl"
        if not results_path.is_file():
            raise RuntimeError(f"missing rank results: {results_path}")
        proof = proofs[rank]
        actual_sha = sha256_file(results_path)
        if actual_sha != proof["results_sha256"]:
            raise RuntimeError(
                f"rank {rank}: results sha256 {actual_sha} != proof "
                f"{proof['results_sha256']}"
            )
        rows = list(read_jsonl(results_path, complete_lines_only=True))
        if len(rows) != int(proof["rows"]):
            raise RuntimeError(
                f"rank {rank}: results rows {len(rows)} != proof rows {proof['rows']}"
            )
        counts = collections.Counter(
            str(row.get("status", "")) for row in rows
        )
        if _normalize_counts(counts) != _normalize_counts(proof["counts"]):
            raise RuntimeError(
                f"rank {rank}: results counts {dict(counts)} != proof "
                f"{proof['counts']}"
            )
        local: dict[str, dict] = {}
        for row in rows:
            rid = _run_id_from_result(row)
            if rid in local:
                raise RuntimeError(f"rank {rank}: duplicate run_id in results: {rid!r}")
            index = expected_index.get(rid)
            if index is None:
                raise RuntimeError(f"rank {rank}: unexpected run_id {rid!r}")
            if index % EXPECTED_WORLD_SIZE != rank:
                raise RuntimeError(
                    f"rank {rank}: run_id {rid!r} belongs to rank "
                    f"{index % EXPECTED_WORLD_SIZE} by expected stride"
                )
            local[rid] = row
        rank_rows[rank] = local

    left = set(rank_rows[0])
    right = set(rank_rows[1])
    overlap = left & right
    if overlap:
        raise RuntimeError(
            f"rank results overlap on {len(overlap)} run_id(s), e.g. {sorted(overlap)[:3]}"
        )
    union = left | right
    expected_set = set(expected)
    if union != expected_set:
        missing = sorted(expected_set - union)
        extra = sorted(union - expected_set)
        raise RuntimeError(
            f"rank union mismatch: missing={len(missing)} extra={len(extra)} "
            f"missing_sample={missing[:3]} extra_sample={extra[:3]}"
        )

    merged_rows = [
        rank_rows[index % EXPECTED_WORLD_SIZE][rid]
        for index, rid in enumerate(expected)
    ]
    merged_path = out / "results.jsonl"
    tmp_path = out / "results.jsonl.tmp"
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in merged_rows:
            handle.write(dumps(row) + "\n")
    os.replace(tmp_path, merged_path)
    merged_sha = sha256_file(merged_path)
    merged_counts = collections.Counter(
        str(row.get("status", "")) for row in merged_rows
    )
    expected_per_rank = {
        "rank0": sum(1 for i in range(len(expected)) if i % 2 == 0),
        "rank1": sum(1 for i in range(len(expected)) if i % 2 == 1),
    }
    doc = {
        "verified": True,
        "verified_disjoint": True,
        "verified_complete": True,
        "world_size": EXPECTED_WORLD_SIZE,
        "device_count": EXPECTED_WORLD_SIZE,
        "ranks": [int(p["rank"]) for p in proofs],
        "local_ranks": [int(p["local_rank"]) for p in proofs],
        "device_indices": [int(p["device_index"]) for p in proofs],
        "device_names": [p["device_name"] for p in proofs],
        "proofs": proofs,
        "counts": _normalize_counts(merged_counts),
        "per_rank_counts": {
            str(p["rank"]): p["counts"] for p in proofs
        },
        "expected_counts": {
            "total_rows": len(expected),
            "rank0_rows": expected_per_rank["rank0"],
            "rank1_rows": expected_per_rank["rank1"],
        },
        "rows": {
            "expected": len(expected),
            "merged": len(merged_rows),
            "per_rank": {
                str(p["rank"]): int(p["rows"]) for p in proofs
            },
        },
        "expected_rows": len(expected),
        "merged_rows": len(merged_rows),
        "expected_per_rank": expected_per_rank,
        "merged_sha256": merged_sha,
        "results_sha256": merged_sha,
    }
    atomic_write_json(out / "eval-ranks.json", doc)
    return doc


# Compatibility alias with a descriptive name.
merge_shards = merge_rank_outputs


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_common_io(parser) -> None:
    parser.add_argument("--rows", help="plain rows JSONL(.gz); ignored if --suite-dir is given")
    parser.add_argument("--suite-dir", help="verified Decision Index suite directory")
    parser.add_argument("--edition", default="0.3", help="suite edition (default: 0.3)")
    parser.add_argument("--out-dir", required=True, help="run directory (rank0/rank1 + merged results)")
    parser.add_argument("--proof-out", required=True, help="directory for proof_rank{0,1}.json")
    parser.add_argument("--limit", type=int, default=None, help="global kept-row limit")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    shard = sub.add_parser("shard", help="run one torchrun rank shard")
    _add_common_io(shard)
    shard.add_argument(
        "--engine-options-json",
        required=True,
        help="JSON object with adapter options (without per-rank device)",
    )
    group = shard.add_mutually_exclusive_group()
    group.add_argument("--compact", dest="compact", action="store_true")
    group.add_argument("--no-compact", dest="compact", action="store_false")
    shard.set_defaults(compact=False)
    shard.set_defaults(func=cmd_shard)

    merge = sub.add_parser("merge", help="CPU-only verify + merge both shards")
    _add_common_io(merge)
    merge.set_defaults(func=cmd_merge)
    return parser


def _gpu_peak_mb(torch, name: str, device_index: int) -> float:
    func = getattr(getattr(torch, "cuda", None), name, None)
    if not callable(func):
        return 0.0
    try:
        return float(func(device_index)) / 1e6
    except Exception:  # noqa: BLE001
        return 0.0


def cmd_shard(args) -> None:
    import torch

    rank_env = read_rank_env()
    rank = rank_env["rank"]
    local_rank = rank_env["local_rank"]
    world_size = rank_env["world_size"]
    validate_rank_env(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        cuda_available=bool(torch.cuda.is_available()),
        device_count=int(torch.cuda.device_count()),
    )
    torch.cuda.set_device(local_rank)
    current_device = int(torch.cuda.current_device())
    if current_device != local_rank:
        raise RuntimeError(
            f"rank {rank}: torch.cuda.current_device()={current_device} != local_rank {local_rank}"
        )
    device_name = str(torch.cuda.get_device_name(local_rank))
    if not device_name.strip():
        raise RuntimeError(f"rank {rank}: empty CUDA device name")
    print(
        f"[rank {rank}] logical={local_rank} device=cuda:{current_device} "
        f"name={device_name!r} world_size={world_size}",
        flush=True,
    )

    context = load_mode_context(args.rows, args.suite_dir, args.edition)
    base_options = parse_engine_options_json(args.engine_options_json)
    options = rank_engine_options(base_options, local_rank)
    keep = make_shard_keep(rank, context["in_edition"], args.limit)

    rank_dir = rank_output_dir(args.out_dir, rank)
    rank_dir.mkdir(parents=True, exist_ok=True)
    proof_dir = Path(args.proof_out)
    proof_dir.mkdir(parents=True, exist_ok=True)

    torch.cuda.reset_peak_memory_stats(local_rank)
    from decision_index.runner import run as runner_run

    started = time.perf_counter()
    print(
        f"[rank {rank}] starting {ENGINE_NAME} rows={context['row_paths']} "
        f"compact={bool(args.compact)} limit={args.limit} out={rank_dir}",
        flush=True,
    )
    runner_run(
        ENGINE_NAME,
        options,
        context["runner_rows"],
        rank_dir,
        compact=bool(args.compact),
        resume=True,
        warm=True,
        corpus_sha256=context["corpus_sha256"],
        keep=keep,
    )
    seconds = time.perf_counter() - started
    torch.cuda.synchronize(local_rank)
    peak_alloc = _gpu_peak_mb(torch, "max_memory_allocated", local_rank)
    peak_reserved = _gpu_peak_mb(torch, "max_memory_reserved", local_rank)

    results_path = rank_dir / "results.jsonl"
    if not results_path.is_file():
        raise RuntimeError(f"rank {rank}: runner did not write {results_path}")
    rows = list(read_jsonl(results_path, complete_lines_only=True))
    counts = collections.Counter(str(row.get("status", "")) for row in rows)
    if any(not row.get("status") for row in rows):
        raise RuntimeError(f"rank {rank}: result row missing status")
    proof = build_proof(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device_count=int(torch.cuda.device_count()),
        device_index=current_device,
        device_name=device_name,
        torch_version=torch.__version__,
        cuda_version=getattr(torch.version, "cuda", None),
        counts=dict(counts),
        rows=len(rows),
        peak_allocated_mb=peak_alloc,
        peak_reserved_mb=peak_reserved,
        seconds=seconds,
        results_sha256=sha256_file(results_path),
        engine_options=sanitize_engine_options(options),
        kit_commit=resolve_kit_commit(),
        results_file=results_path,
    )
    atomic_write_json(proof_path(proof_dir, rank), proof)
    print(
        f"[rank {rank}] done rows={len(rows)} counts={dict(counts)} "
        f"seconds={seconds:.1f} peak_allocated_mb={peak_alloc:.1f} "
        f"peak_reserved_mb={peak_reserved:.1f}",
        flush=True,
    )


def cmd_merge(args) -> None:
    context = load_mode_context(args.rows, args.suite_dir, args.edition)
    expected = expected_run_ids(
        context["row_paths"], context["in_edition"], args.limit
    )
    doc = merge_rank_outputs(args.out_dir, args.proof_out, expected)
    print(
        json.dumps(
            {
                "verified": doc["verified"],
                "rows": doc["merged_rows"],
                "expected_rows": doc["expected_rows"],
                "counts": doc["counts"],
                "device_indices": doc["device_indices"],
                "device_names": doc["device_names"],
                "merged_sha256": doc["merged_sha256"],
                "results": str(Path(args.out_dir) / "results.jsonl"),
                "eval_ranks": str(Path(args.out_dir) / "eval-ranks.json"),
            },
            ensure_ascii=False,
        )
    )


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
