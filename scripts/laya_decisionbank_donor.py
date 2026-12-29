#!/usr/bin/env python3
"""Next-Laya Phase 2 donor baseline on DecisionBank (A1 zero-shot + A2 full FT).

Self-contained implementation following
`.slim/deepwork/sota-hardening/phase2-laya-donor-spec.md`, `docs/06` §4,
`docs/02`, and `notebooks/02-decisionbank-nextera-full.ipynb`.

Mandatory protocol properties:
- A1 eval and A2 training/eval MUST run on 2 GPUs in parallel via
  `torchrun --standalone --nproc_per_node=2`; both ranks do real work and the
  parent verifies rank proofs. Any deviation raises RuntimeError (no 1-GPU
  fallback).
- A2 scheduler (Oracle decision 2026-12-28): NO-WARMUP
  `CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=1e-6)` with
  `scheduler.step()` after each optimizer update (matches arm2-FT notebook 02).
- A2 train data/order recipe matches notebook 02 cell 16 exactly.
- Test alignment vs arm2 `test-per-baris.csv` on data-only columns
  `id,family,part,qtype,soft_target,k,gold_label`; fail loud on mismatch.
- Raw probabilities only for primary metrics (no temperature fit/application).

Subcommands:
  prepare       download/verify dataset+model, build items, verify alignment
  eval-worker   torchrun 2-GPU worker (formally not meant to be run standalone)
  ft-worker     torchrun 2-GPU DDP training worker
  reload-gate   save/reload checkpoint consistency gate (CPU fp32)
  verify-eval   CPU verification of eval outputs + rank proof
  analyze       CPU pre-registered statistics (paired McNemar, bootstrap, etc.)
  selftest      pure-CPU self tests (no torch/laya needed)
"""

import argparse
import collections
import contextlib
import csv
import gzip
import hashlib
import importlib
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Locked constants
# ---------------------------------------------------------------------------

DATASET_ID = "jgeuter/DecisionBank"
DATASET_REV = "fbeee67758966fe78bfb008b28fc771924c0bc71"
SUBSET = "DecisionBank-260k"
SHARD_RE = "train-*-of-00006.jsonl"
SHARD_SHA256 = {
    "train-00000-of-00006.jsonl": "cc114a021bfb190ba347837d824be1a6c4bc66baffa16193128243484aa237fc",
    "train-00001-of-00006.jsonl": "58d1cbd0ab933a6e1d4b024797e36977f3fb3e44955ced8a3fc5c0dfb91251a3",
    "train-00002-of-00006.jsonl": "f2e73a854d18fe85ac561d03f6be0f9a9249cdd669f09fa42fe64d1cebe87179",
    "train-00003-of-00006.jsonl": "81f52d0ed41262a8ff103484640a349fa07868348e81eaf4defc446577ce1fde",
    "train-00004-of-00006.jsonl": "1a694f38c4b4e059467e18cfba482703492afd4d6b45550b4257acc1be4f236e",
    "train-00005-of-00006.jsonl": "f4802401f7ef7d38b5413d11578e15f16625ec40e67f3574aa95a181a3b8fa91",
}
EXPECTED_TOTAL_ROWS = 261561
EXPECTED_EN_ROWS = 250797
TEST_FAMS = {"mnli", "boolq", "helpsteer3_pref", "prosocial_safety", "imdb",
             "rules_boolean", "j11_llm_router"}
DEV_FAMS = {"qnli", "rte", "helpsteer2", "stsb", "sst2", "commands", "j11_fairness"}
if TEST_FAMS & DEV_FAMS:
    raise RuntimeError("TEST_FAMS/DEV_FAMS overlap")
FAM_SPLIT = {f: "test" for f in TEST_FAMS}
FAM_SPLIT.update({f: "dev" for f in DEV_FAMS})
QTYPE_ORDER = ("choice", "score", "noul")
EXPECTED_SPLIT_QTYPE = {
    "train": {"choice": 137647, "noul": 51835, "score": 24295},
    "dev": {"choice": 4764, "noul": 5970, "score": 4887},
    "test": {"choice": 9198, "noul": 6341, "score": 5860},
}
EXPECTED_SPLIT_TOTAL = {k: sum(v.values()) for k, v in EXPECTED_SPLIT_QTYPE.items()}
EXPECTED_SELECTED_TOTAL = {"train": 213777, "dev": 15621, "test": 21399}
N_TRAIN_FULL = 213777
ARM2_TEST_TRUNC_REF = {"total": 3013, "choice": 813, "score": 1514, "noul": 686}
ALIGN_COLS = ("id", "family", "part", "qtype", "soft_target", "k", "gold_label")

MODEL_ID = "convaiinnovations/laya-multilingual"
MODEL_REV = "d271d5625fc09acfb6e28398584275fdbec9134f"
LAYA_PKG_VERSION = "0.7.0"
EXPECTED_TORCH_VERSION = "2.11.0+cu130"
EXPECTED_TRANSFORMERS_VERSION = "5.20.2"
MAX_LEN = 512
HEAD_MAX_LEN = 256
SEED = 20261224
STAT_SEED = 20261228
N_BOOT = 4000
N_PERM = 20000
EFFECTIVE_BATCH = 64
WORLD_SIZE_REQUIRED = 2
MICRO_FALLBACKS = ((8, 4), (4, 8), (2, 16))
TRAIN_TRIM_N = 213776
DROPPED_TAIL_INDEX = 213776

# Priority order: gzip, plain CSV under non-tabular .dat extension (survives Kaggle
# server normalization), then plain .csv (local repo layout).
REF_TEST_BASENAMES = ("test-per-baris.csv.gz", "test-per-baris.dat", "test-per-baris.csv")
ARM2_REF_REQUIRED = REF_TEST_BASENAMES
ARM2_REF_FILES = ("manifest.json", "data-audit.json", "split-families.json", "data-siap.csv")


def is_gzip_file(path):
    """Detect gzip by magic bytes, never by filename suffix."""
    try:
        with open(path, "rb") as f:
            return f.read(2) == b"\x1f\x8b"
    except OSError:
        return False


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def parse_bool(v, field="bool"):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1"):
        return True
    if s in ("false", "0"):
        return False
    raise RuntimeError(f"cannot parse bool for {field}: {v!r}")


def pkg_version(name):
    try:
        mod = importlib.import_module(name)
        return getattr(mod, "__version__", "?")
    except Exception:
        return None


def package_versions():
    out = {}
    for n in ("torch", "transformers", "laya", "safetensors", "huggingface_hub", "numpy", "pyarrow"):
        out[n] = pkg_version(n)
    return out


def write_jsonl_gz(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl_gz(path):
    path = Path(path)
    if path.suffix == ".gz":
        f = gzip.open(path, "rt", encoding="utf-8")
    else:
        f = open(path, "rt", encoding="utf-8")
    rows = []
    with f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Pure metrics (ECE 15-bin Laya semantics, raw softmax probabilities only)
# ---------------------------------------------------------------------------

def ece15(conf, correct):
    conf = [float(c) for c in conf]
    correct = [float(y) for y in correct]
    n = len(conf)
    if n == 0:
        return None
    bins = 15
    edges = [i / bins for i in range(bins + 1)]
    e = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        sel = [(c, y) for c, y in zip(conf, correct)
               if (c >= lo if i == 0 else c > lo) and c <= hi]
        if sel:
            mc = sum(c for c, _ in sel) / len(sel)
            my = sum(y for _, y in sel) / len(sel)
            e += (len(sel) / n) * abs(mc - my)
    return float(e)


def brier_values(probs, target):
    return sum((p - t) ** 2 for p, t in zip(probs, target))


def metric_summary(recs, items):
    """recs: per-row dicts in item order (with probs, correct, loss, conf)."""
    n = len(recs)
    if n == 0:
        return {"n": 0, "loss": None, "accuracy": None, "mean_confidence": None,
                "ece": None, "brier": None, "brier_top1": None,
                "truncated": 0, "truncated_pct": None}
    loss_sum = brier_sum = brier_top1_sum = conf_sum = 0.0
    confs, oks = [], []
    trunc = 0
    for rec, it in zip(recs, items):
        k = int(it["k"])
        probs = [float(x) for x in rec["probs"][:k]]
        tgt = [float(x) for x in it["target"][:k]]
        ok = 1.0 if bool(rec["correct"]) else 0.0
        conf = max(probs)
        loss_sum += -sum(t * math.log(max(p, 1e-12)) for t, p in zip(tgt, probs))
        brier_sum += brier_values(probs, tgt)
        brier_top1_sum += (conf - ok) ** 2
        conf_sum += conf
        confs.append(conf)
        oks.append(ok)
        trunc += int(bool(it.get("truncated", False)))
    return {
        "n": n,
        "loss": loss_sum / n,
        "accuracy": sum(oks) / n,
        "mean_confidence": conf_sum / n,
        "ece": ece15(confs, oks),
        "brier": brier_sum / n,
        "brier_top1": brier_top1_sum / n,
        "truncated": trunc,
        "truncated_pct": 100.0 * trunc / n,
    }


def _slice_rows(recs, items, idxs, split, group, name):
    sub_r = [recs[i] for i in idxs]
    sub_i = [items[i] for i in idxs]
    s = metric_summary(sub_r, sub_i)
    return {"split": split, "group": group, "name": name, "n": s["n"],
            "loss": s["loss"], "accuracy": s["accuracy"],
            "mean_confidence": s["mean_confidence"], "ece": s["ece"],
            "brier": s["brier"], "brier_top1": s["brier_top1"],
            "truncated": s["truncated"], "truncated_pct": s["truncated_pct"]}


def compute_metric_rows(recs, items, split):
    rows = [_slice_rows(recs, items, list(range(len(items))), split, "overall", "all")]
    for qt in QTYPE_ORDER:
        idx = [i for i, it in enumerate(items) if it["qtype_name"] == qt]
        if idx:
            rows.append(_slice_rows(recs, items, idx, split, "qtype", qt))
    for field, grp in (("family", "family"), ("part", "part")):
        groups = defaultdict(list)
        for i, it in enumerate(items):
            groups[str(it.get(field))].append(i)
        for val in sorted(groups):
            rows.append(_slice_rows(recs, items, groups[val], split, grp, val))
    fq = defaultdict(list)
    for i, it in enumerate(items):
        fq[f"{it['family']}||{it['qtype_name']}"].append(i)
    for val in sorted(fq):
        rows.append(_slice_rows(recs, items, fq[val], split, "family_qtype", val))
    return rows


def write_metrics(out_dir, all_rows, meta):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["split", "group", "name", "n", "loss", "accuracy", "mean_confidence",
            "ece", "brier", "brier_top1", "truncated", "truncated_pct"]
    with open(out_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow({c: r.get(c) for c in cols})
    write_json(out_dir / "metrics.json", {"metadata": meta, "rows": all_rows})


# ---------------------------------------------------------------------------
# Statistics (mirrors scripts/stat_robustness.py formulas)
# ---------------------------------------------------------------------------

def _np():
    import numpy as np
    return np


def exact_mcnemar_p(b, c):
    from scipy import stats as _st
    b, c = int(b), int(c)
    if b + c == 0:
        return 1.0
    return float(_st.binomtest(b, b + c, 0.5).pvalue)


def _binom_two_sided_p(b, c):
    """Pure-python fallback exact two-sided paired McNemar (scipy preferred)."""
    try:
        return exact_mcnemar_p(b, c)
    except Exception:
        pass
    b, c = int(b), int(c)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def bh_adjust(pvals):
    np = _np()
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = q
    return out


def holm_adjust(pvals):
    np = _np()
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return p.copy()
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    adj = (m - np.arange(1, m + 1) + 1) * ranked
    adj = np.maximum.accumulate(adj)
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    return out


def sign_flip_p(d, rng=None, rng_seed=None):
    """Two-sided cluster sign-flip p for S=sum_i d_i; matches stat_robustness.py."""
    np = _np()
    d = np.asarray(d, dtype=np.int64)
    k = len(d)
    obs = abs(int(d.sum()))
    if np.all(d == 0):
        return 1.0
    if k <= 16:
        n_patterns = 1 << k
        idx = np.arange(n_patterns, dtype=np.uint32)
        bits = ((idx[:, None] >> np.arange(k, dtype=np.uint32)) & 1).astype(np.int64)
        signs = 2 * bits - 1
        sums = signs @ d
        count = int(np.sum(np.abs(sums) >= obs))
        return float(count / n_patterns)
    if rng is None:
        rng = np.random.default_rng(list(rng_seed) if rng_seed is not None
                                   else [STAT_SEED, 101])
    nz = d[d != 0].astype(np.int32)
    cnt = 0
    done = 0
    while done < N_PERM:
        m = min(2000, N_PERM - done)
        bits = rng.integers(0, 2, size=(m, len(nz)), dtype=np.int8)
        sums = 2 * (bits.astype(np.int32) @ nz) - int(nz.sum())
        cnt += int(np.sum(np.abs(sums) >= obs))
        done += m
    return float((cnt + 1) / (N_PERM + 1))


def cluster_bootstrap_ci(d, n_c, rng=None, rng_seed=None):
    np = _np()
    d = np.asarray(d, dtype=np.int64)
    n_c = np.asarray(n_c, dtype=np.int64)
    k = len(d)
    point = float(100.0 * d.sum() / n_c.sum())
    if k == 1:
        return point, point
    if rng is None:
        rng = np.random.default_rng(list(rng_seed) if rng_seed is not None
                                   else [STAT_SEED, 102])
    deltas = np.empty(N_BOOT, dtype=float)
    done = 0
    chunk = 250
    while done < N_BOOT:
        m = min(chunk, N_BOOT - done)
        idx = rng.integers(0, k, size=(m, k))
        dsel = d[idx].sum(axis=1)
        nsel = n_c[idx].sum(axis=1).astype(float)
        deltas[done:done + m] = 100.0 * dsel / nsel
        done += m
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def paired_bootstrap_ci(ok_a, ok_b, seed=STAT_SEED, n_boot=N_BOOT):
    """Paired row bootstrap CI for 100*(acc_a - acc_b), same resampled indices."""
    np = _np()
    a = np.asarray(ok_a, dtype=np.float64)
    b = np.asarray(ok_b, dtype=np.float64)
    n = len(a)
    if n == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=float)
    done = 0
    chunk = 100
    while done < n_boot:
        m = min(chunk, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        d = 100.0 * (a[idx].mean(axis=1) - b[idx].mean(axis=1))
        deltas[done:done + m] = d
        done += m
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def paired_mcnemar(ok_a, ok_b, do_ci=True):
    """ok_a, ok_b bool arrays: A-B comparison; returns effect and exact test."""
    np = _np()
    a = np.asarray(ok_a, dtype=bool)
    b = np.asarray(ok_b, dtype=bool)
    n = int(len(a))
    if n == 0:
        return {"n": 0, "acc_a": None, "acc_b": None, "delta_pp": None,
                "b_a_only": 0, "c_b_only": 0, "p_exact": None,
                "ci_low_pp": None, "ci_high_pp": None}
    na = int(a.sum())
    nb = int(b.sum())
    b_cnt = int(np.sum(a & ~b))
    c_cnt = int(np.sum(~a & b))
    delta = 100.0 * (na - nb) / n
    p = _binom_two_sided_p(b_cnt, c_cnt)
    ci_lo = ci_hi = None
    if do_ci:
        ci_lo, ci_hi = paired_bootstrap_ci(a, b)
    return {"n": n, "acc_a": na / n, "acc_b": nb / n, "delta_pp": delta,
            "b_a_only": b_cnt, "c_b_only": c_cnt, "p_exact": p,
            "ci_low_pp": ci_lo, "ci_high_pp": ci_hi}


def cluster_sensitivity(ok_a, ok_b, cluster_keys, slice_index=0, baseline_index=0):
    """Cluster-robust sign-flip sensitivity; not replacement for primary McNemar.

    RNG seeds match scripts/stat_robustness.py: perm [SEED,101,slice,baseline],
    cluster bootstrap [SEED,102,slice,baseline].
    """
    np = _np()
    a = np.asarray(ok_a, dtype=np.int64)
    b = np.asarray(ok_b, dtype=np.int64)
    keys = np.asarray([str(x) for x in cluster_keys], dtype=object)
    n = len(a)
    if n == 0:
        return {"n": 0, "n_clusters": 0, "n_nonzero_clusters": 0,
                "delta_pp": None, "ci_low_pp": None, "ci_high_pp": None,
                "p_perm": None, "p_method": "empty"}
    uniq, inv = np.unique(keys, return_inverse=True)
    k = int(len(uniq))
    n_c = np.bincount(inv, minlength=k).astype(np.int64)
    x = a - b
    d = np.rint(np.bincount(inv, weights=x, minlength=k)).astype(np.int64)
    obs = int(d.sum())
    delta = 100.0 * obs / n
    if k == n:
        b_cnt = int(np.sum((a == 1) & (b == 0)))
        c_cnt = int(np.sum((a == 0) & (b == 1)))
        p_perm = _binom_two_sided_p(b_cnt, c_cnt)
        method = "exact_mcnemar_k_eq_n"
    elif k <= 16:
        p_perm = sign_flip_p(d)
        method = "exact_enum_2k"
    else:
        rng_perm = np.random.default_rng([STAT_SEED, 101, int(slice_index), int(baseline_index)])
        p_perm = sign_flip_p(d, rng=rng_perm)
        method = "mc_20000_plus1"
    rng_boot = np.random.default_rng([STAT_SEED, 102, int(slice_index), int(baseline_index)])
    ci_lo, ci_hi = cluster_bootstrap_ci(d, n_c, rng=rng_boot)
    return {"n": int(n), "n_clusters": k,
            "n_nonzero_clusters": int(np.sum(d != 0)),
            "delta_pp": float(delta), "ci_low_pp": float(ci_lo),
            "ci_high_pp": float(ci_hi), "p_perm": float(p_perm),
            "p_method": method,
            "cluster_size_histogram": {str(int(s)): int(c) for s, c in
                                       sorted(zip(*np.unique(n_c, return_counts=True)))},
            "max_cluster_size": int(n_c.max())}


# ---------------------------------------------------------------------------
# Dataset schema rules (copied verbatim from notebook 02 cell 8/10)
# ---------------------------------------------------------------------------

def is_english(r):
    return (r.get("language") == "en") or (
        r.get("language") is None and r.get("family") != "j11_multilingual"
    )


def clean_option_text(o):
    oid = str(o.get("id") or "").strip()
    desc = str(o.get("description") or "").strip()
    if oid and desc.lower().startswith(oid.lower()):
        rest = desc[len(oid):]
        if rest == "" or rest[0] in " \t\n:-—,.;":
            desc = rest.lstrip(" \t\n:-—,.;").strip()
    return desc or oid


def noul_flag(o):
    for s in (str(o.get("id") or ""), str(o.get("description") or "")):
        token = s.strip().lower().split(":", 1)[0].strip()
        if token in ("yes", "true", "1"):
            return True
        if token in ("no", "false", "0"):
            return False
    return None


def validate_db_row(r):
    np = _np()
    issues = []
    t = r.get("qtype")
    if t not in ("choice", "noul", "score"):
        issues.append("qtype")
    opts = r.get("options")
    if not isinstance(opts, list) or len(opts) < 2:
        issues.append("options_len")
        opts = opts if isinstance(opts, list) else []
    if t == "noul" and len(opts) != 2:
        issues.append("noul_len")
    if t == "choice" and len(opts) > 16:
        issues.append("choice_k")
    if not str(r.get("question") or "").strip():
        issues.append("question_empty")
    if not str(r.get("state") or "").strip():
        issues.append("state_empty")
    label = r.get("label")
    if not isinstance(label, int) or isinstance(label, bool) or not (0 <= label < len(opts)):
        issues.append("label")
    td = r.get("target_distribution")
    if td is not None:
        if not isinstance(td, list) or len(td) != len(opts):
            issues.append("target_len")
        else:
            try:
                vals = [float(x) for x in td]
                if any((not np.isfinite(x)) or x < 0 for x in vals):
                    issues.append("target_value")
                elif abs(sum(vals) - 1.0) > 1e-4:
                    issues.append("target_sum")
                elif int(np.argmax(vals)) != label:
                    issues.append("target_argmax")
            except Exception:
                issues.append("target_parse")
    if t == "noul":
        flags = [noul_flag(o) for o in opts]
        if any(x is None for x in flags) or sorted(flags) != [False, True]:
            issues.append("noul_flags")
    if t == "score":
        ids = [str(o.get("id")) for o in opts]
        if not all(x.lstrip("-").isdigit() for x in ids):
            issues.append("score_ids")
        else:
            nums = [int(x) for x in ids]
            if any(b <= a for a, b in zip(nums, nums[1:])):
                issues.append("score_order")
    return issues


def db_to_laya(r):
    t = r["qtype"]
    opts = r["options"]
    k = len(opts)
    td = r.get("target_distribution")
    label = int(r["label"])
    if t == "choice":
        if k > 26:
            raise ValueError("terlalu banyak opsi choice: %d" % k)
        labels = [chr(65 + i) for i in range(k)]
        crit = {lab: (clean_option_text(o) or lab) for lab, o in zip(labels, opts)}
        question = {"type": "choice", "instructions": str(r["question"]), "criteria": crit}
        probs = {labels[label]: 1.0} if td is None else {lab: float(v) for lab, v in zip(labels, td)}
    elif t == "noul":
        flags = [noul_flag(o) for o in opts]
        if any(x is None for x in flags) or sorted(flags) != [False, True]:
            raise ValueError("noul flags bukan boolean lengkap: %r" % (flags,))
        crit = {}
        for flag, o in zip(flags, opts):
            d = clean_option_text(o)
            crit["true" if flag else "false"] = (
                d if d and d.lower() not in ("yes", "no", "true", "false") else None
            )
        question = {"type": "noul", "instructions": str(r["question"]), "criteria": crit,
                    "labels": {"false": "no", "true": "yes"}}
        if td is None:
            pf = 1.0 if flags[label] is False else 0.0
            pt = 1.0 - pf
        else:
            pf = float(td[flags.index(False)])
            pt = float(td[flags.index(True)])
        probs = {"false": pf, "true": pt}
    elif t == "score":
        question = {"type": "score", "instructions": str(r["question"]),
                    "criteria": [clean_option_text(o) for o in opts]}
        probs = {str(label): 1.0} if td is None else {str(i): float(v) for i, v in enumerate(td)}
    else:
        raise ValueError("qtype tak dikenal: %r" % (t,))
    return question, probs


def build_items(entries, tok, max_len=MAX_LEN, head_max_len=HEAD_MAX_LEN):
    """Exact notebook-02 build_items + group_id capture; fail loud on any skip."""
    from laya.train import to_internal, target_from_gold, encode_state, make_item
    from laya.common import state_room
    items = []
    skips = Counter()
    trunc = Counter()
    for e in entries:
        r = e["row"]
        sp = e["split"]
        gid = str(r.get("group_id") or "").strip()
        if not gid:
            raise RuntimeError("missing/empty group_id for row id=%r split=%s" % (r.get("id"), sp))
        meta = {
            "id": str(r["id"]),
            "group_id": gid,
            "family": str(r["family"]),
            "qtype_name": str(r["qtype"]),
            "part": str(r.get("part")),
            "split": str(sp),
            "label": int(r["label"]),
            "soft_target": bool(r.get("target_distribution") is not None),
            "state_is_json": bool(r.get("state_is_json")),
        }
        try:
            q, probs = db_to_laya(r)
            qi = to_internal("q", q)
            tgt = target_from_gold(qi, {"probabilities": probs})
            sids = encode_state(tok, r["state"], max_len)
            item, reason = make_item(tok, qi, tgt, sids, head_max_len, max_len)
            if reason is not None:
                skips["%s|%s" % (sp, reason)] += 1
                continue
            room = state_room(tok, qi, max_len, head_max_len)
            truncated = len(sids) > room
            if truncated:
                trunc["%s|%s" % (sp, r["qtype"])] += 1
            item.update(meta)
            item["state_tokens"] = int(len(sids))
            item["state_room"] = int(room)
            item["truncated"] = bool(truncated)
            items.append(item)
        except Exception as ex:
            skips["%s|exception:%s:%s" % (sp, type(ex).__name__, str(ex)[:100])] += 1
    return items, dict(skips), dict(trunc)


def _percentile(sorted_vals, q):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return int(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return int(sorted_vals[lo])
    val = sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)
    return int(round(val))


def summarise_items(items, split):
    rows = []
    for qt in QTYPE_ORDER:
        sub = [it for it in items if it["qtype_name"] == qt]
        if not sub:
            continue
        st = sorted(int(it["state_tokens"]) for it in sub)
        trunc = sum(1 for it in sub if it["truncated"])
        rows.append({
            "split": split, "qtype": qt, "n": len(sub),
            "soft": int(sum(1 for it in sub if it["soft_target"])),
            "hard": int(sum(1 for it in sub if not it["soft_target"])),
            "truncated": int(trunc),
            "truncated_pct": round(100.0 * trunc / len(sub), 2),
            "state_tokens_p50": _percentile(st, 0.5),
            "state_tokens_p90": _percentile(st, 0.9),
            "state_tokens_max": int(st[-1]),
            "options_min": int(min(it["k"] for it in sub)),
            "options_max": int(max(it["k"] for it in sub)),
        })
    return rows


def group_stats(items):
    c = Counter(it["group_id"] for it in items)
    sizes = Counter(c.values())
    return {
        "n_rows": len(items),
        "n_clusters": len(c),
        "n_singleton_clusters": int(sizes.get(1, 0)),
        "max_cluster_size": int(max(c.values())) if c else 0,
        "size_histogram": {str(k): int(v) for k, v in sorted(sizes.items())},
        "group_id_nonempty_all": True,
    }


# ---------------------------------------------------------------------------
# Reference arm2 artifact loading / checks
# ---------------------------------------------------------------------------

def resolve_ref_paths(ref_dir, ref_test_csv=None):
    """Locate ref/ artifacts either directly under ref_dir or ref_dir/ref."""
    if ref_dir is None:
        ref_dir = Path.cwd()
    ref_dir = Path(ref_dir)
    candidates = [ref_dir, ref_dir / "ref"]
    base = None
    for c in candidates:
        if any((c / nm).exists() for nm in REF_TEST_BASENAMES):
            base = c
            break
    if base is None:
        raise RuntimeError("arm2 test-per-baris reference not found under %s" % ref_dir)
    test_csv = Path(ref_test_csv) if ref_test_csv else None
    if test_csv is None:
        for nm in REF_TEST_BASENAMES:
            p = base / nm
            if p.exists():
                test_csv = p
                break
    if test_csv is None or not test_csv.exists():
        raise RuntimeError("arm2 test-per-baris csv(.gz/.dat) missing in %s" % base)
    refs = {"test_csv": test_csv, "base": base}
    for nm in ARM2_REF_FILES:
        p = base / nm
        refs[nm] = p if p.exists() else None
    mp = base / "metrik.csv"
    refs["metrik.csv"] = mp if mp.exists() else None
    missing = [nm for nm in ARM2_REF_FILES if refs[nm] is None]
    if missing:
        raise RuntimeError("arm2 reference files missing in %s: %s" % (base, missing))
    return refs


def load_ref_test_csv(path):
    """Read test-per-baris.csv(.gz/.dat) as strings; keeps ids strings, no NA."""
    path = Path(path)
    if is_gzip_file(path):
        f = gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    else:
        f = open(path, "rt", encoding="utf-8-sig", newline="")
    with f:
        rd = csv.DictReader(f)
        if rd.fieldnames is None:
            raise RuntimeError("empty reference csv: %s" % path)
        missing = [c for c in ALIGN_COLS if c not in rd.fieldnames]
        if missing:
            raise RuntimeError("reference csv missing columns %s: %s" % (missing, path))
        rows = []
        for row in rd:
            rows.append(row)
    if len(rows) != EXPECTED_SELECTED_TOTAL["test"]:
        raise RuntimeError("reference csv rows %d != %d" % (len(rows), EXPECTED_SELECTED_TOTAL["test"]))
    return rows


def _ref_to_align_view(row):
    return {
        "id": str(row["id"]),
        "family": str(row["family"]),
        "part": str(row["part"]),
        "qtype": str(row["qtype"]),
        "soft_target": parse_bool(row["soft_target"], "soft_target"),
        "k": int(row["k"]),
        "gold_label": int(row["gold_label"]),
    }


def _item_to_align_view(it):
    return {
        "id": str(it["id"]),
        "family": str(it["family"]),
        "part": str(it["part"]),
        "qtype": str(it.get("qtype_name", it.get("qtype"))),
        "soft_target": bool(it["soft_target"]),
        "k": int(it["k"]),
        "gold_label": int(it["label"]),
    }


def verify_test_alignment(items_test, ref_rows):
    """Strong row-by-row alignment check on tokenizer-independent columns."""
    if len(items_test) != EXPECTED_SELECTED_TOTAL["test"]:
        raise RuntimeError("test items %d != %d" % (len(items_test), EXPECTED_SELECTED_TOTAL["test"]))
    items_ids = [str(it["id"]) for it in items_test]
    if len(set(items_ids)) != len(items_ids):
        raise RuntimeError("duplicate test item ids (items)")
    ref_ids = [str(r["id"]) for r in ref_rows]
    if len(set(ref_ids)) != len(ref_ids):
        raise RuntimeError("duplicate ids in arm2 reference csv")
    for i, (it, ref) in enumerate(zip(items_test, ref_rows)):
        a = _item_to_align_view(it)
        b = _ref_to_align_view(ref)
        for col in ALIGN_COLS:
            if a[col] != b[col]:
                raise RuntimeError(
                    "test alignment mismatch at row %d field=%s: item=%r ref=%r (id_item=%r id_ref=%r)"
                    % (i, col, a[col], b[col], a["id"], b["id"]))
    arm2_state = [int(r["state_tokens"]) for r in ref_rows if "state_tokens" in r and str(r.get("state_tokens", "")) != ""]
    arm2_trunc = [parse_bool(r["truncated"], "truncated") for r in ref_rows
                  if "truncated" in r and str(r.get("truncated", "")) != ""]
    summary = {
        "status": "PASS",
        "rows": len(items_test),
        "unique_ids": len(set(items_ids)),
        "columns_checked": list(ALIGN_COLS),
        "arm2_reference_has_state_tokens": len(arm2_state) == len(ref_rows),
        "arm2_reference_truncated_total": int(sum(arm2_trunc)) if len(arm2_trunc) == len(ref_rows) else None,
        "test_id_order_sha256": sha256_json(items_ids),
    }
    return summary


def check_reference_artifacts(refs):
    """Verify arm2 reference manifests/audits match locked constants."""
    out = {}
    manifest = read_json(refs["manifest.json"])
    bi = manifest.get("baris_item") or {}
    if int(bi.get("train", -1)) != 213777 or int(bi.get("dev", -1)) != 15621 or int(bi.get("test", -1)) != 21399:
        raise RuntimeError("arm2 manifest baris_item mismatch: %r" % (bi,))
    sel = (manifest.get("dataset") or {}).get("selected_totals") or {}
    for sp, want in (("train", 213777), ("dev", 15621), ("test", 21399)):
        if int(sel.get(sp, -1)) != want:
            raise RuntimeError("arm2 manifest selected_totals.%s=%r != %d" % (sp, sel.get(sp), want))
    skips = manifest.get("skips")
    if skips not in ({}, {"train": {}, "dev": {}, "test": {}}):
        raise RuntimeError("arm2 manifest skips not empty: %r" % (skips,))
    audit = read_json(refs["data-audit.json"])
    for sp in ("train", "dev", "test"):
        if int(audit.get("selected_totals", {}).get(sp, -1)) != EXPECTED_SELECTED_TOTAL[sp]:
            raise RuntimeError("arm2 data-audit selected_totals mismatch %s" % sp)
    fams = read_json(refs["split-families.json"])
    if sorted(fams.get("test", [])) != sorted(TEST_FAMS) or sorted(fams.get("dev", [])) != sorted(DEV_FAMS):
        raise RuntimeError("arm2 split-families test/dev mismatch")
    if len(fams.get("train", [])) != 83:
        raise RuntimeError("arm2 split-families train count %d != 83" % len(fams.get("train", [])))

    # arm2 dev truncation reference totals from data-siap.csv (Nextera tokenizer reference only)
    with open(refs["data-siap.csv"], "r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        rows = list(rd)
    dev_trunc = Counter()
    for r in rows:
        if r["split"] == "dev":
            dev_trunc[r["qtype"]] = int(r["truncated"])
    dev_total = sum(dev_trunc.values())
    if dev_trunc.get("choice", 0) != ARM2_TEST_TRUNC_REF["choice"] or \
       dev_trunc.get("score", 0) != ARM2_TEST_TRUNC_REF["score"] or \
       dev_trunc.get("noul", 0) != ARM2_TEST_TRUNC_REF["noul"] or \
       dev_total != ARM2_TEST_TRUNC_REF["total"]:
        raise RuntimeError("arm2 data-siap dev truncation reference mismatch: %r (total %d)"
                           % (dict(dev_trunc), dev_total))
    out["manifest_baris_item"] = bi
    out["dev_trunc_arm2_reference"] = {"total": dev_total, **dict(dev_trunc)}
    out["files"] = {k: str(v) for k, v in refs.items() if k not in ("base",)}
    return out


# ---------------------------------------------------------------------------
# prepare: dataset download/verify, pass1+pass2, build items, alignment
# ---------------------------------------------------------------------------

def verify_dataset_snapshot(db_dir, refs):
    shards = sorted((db_dir / "data" / SUBSET).glob(SHARD_RE))
    if len(shards) != 6:
        raise RuntimeError("jumlah shard %s %d, bukan 6" % (SUBSET, len(shards)))
    expected_sum = {}
    sums_path = db_dir / "SHA256SUMS"
    if not sums_path.exists():
        raise RuntimeError("SHA256SUMS missing in %s" % db_dir)
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            expected_sum[parts[1]] = parts[0]
    shard_hash = {}
    for p in shards:
        rel = str(p.relative_to(db_dir))
        got = sha256_file(p)
        if expected_sum.get(rel) != got:
            raise RuntimeError("SHA256 mismatch untuk %s: %s vs %s" % (rel, got, expected_sum.get(rel)))
        want = SHARD_SHA256.get(p.name)
        if want is None or got != want:
            raise RuntimeError("SHA256 mismatch locked constant untuk %s: %s vs %s" % (p.name, got, want))
        shard_hash[rel] = got
    if refs is not None:
        ref_audit = read_json(refs["data-audit.json"])
        for rel, got in shard_hash.items():
            want = (ref_audit.get("shard_sha256") or {}).get(rel)
            if want is not None and want != got:
                raise RuntimeError("shard sha mismatch vs arm2 data-audit for %s" % rel)
    return shards, shard_hash


def scan_dataset(shards):
    """Pass 1 (raw order) + pass 2 (canonical selected_entries raw order)."""
    np = _np()
    total_rows = 0
    en_rows = 0
    non_en_lang = Counter()
    split_qtype = Counter()
    family_qtype = Counter()
    part_qtype = Counter()
    license_counts = Counter()
    soft_counts = Counter()
    state_json = 0
    noul_orders = Counter()
    schema_bad = Counter()
    seen_fams = set()

    for shard in shards:
        with open(shard, encoding="utf-8") as f:
            for line in f:
                total_rows += 1
                r = json.loads(line)
                if not is_english(r):
                    non_en_lang[str(r.get("language"))] += 1
                    continue
                en_rows += 1
                fam = r["family"]
                qt = r["qtype"]
                sp = FAM_SPLIT.get(fam, "train")
                seen_fams.add(fam)
                split_qtype[(sp, qt)] += 1
                part_qtype[(str(r.get("part")), qt)] += 1
                license_counts[str(r.get("source_license"))] += 1
                soft_counts[(qt, "soft" if r.get("target_distribution") is not None else "null")] += 1
                if r.get("state_is_json"):
                    state_json += 1
                if qt == "noul":
                    flags = tuple(bool(noul_flag(o)) for o in r.get("options", []))
                    noul_orders[flags] += 1
                if sp == "train":
                    family_qtype[(fam, qt)] += 1
                for issue in validate_db_row(r):
                    schema_bad[issue] += 1

    if total_rows != EXPECTED_TOTAL_ROWS or en_rows != EXPECTED_EN_ROWS:
        raise RuntimeError("jumlah baris DecisionBank berubah: total %d (harap %d), english %d (harap %d)"
                           % (total_rows, EXPECTED_TOTAL_ROWS, en_rows, EXPECTED_EN_ROWS))
    if schema_bad:
        raise RuntimeError("validasi skema DecisionBank menemukan masalah: %s" % dict(schema_bad))
    for sp in ("train", "dev", "test"):
        for qt in QTYPE_ORDER:
            got = split_qtype[(sp, qt)]
            want = EXPECTED_SPLIT_QTYPE[sp][qt]
            if got != want:
                raise RuntimeError("hitungan split %s/%s berubah: %d vs %d" % (sp, qt, got, want))
    if not TEST_FAMS.issubset(seen_fams) or not DEV_FAMS.issubset(seen_fams):
        raise RuntimeError("ada family dev/test yang tidak ditemukan di dataset: %r"
                           % sorted((TEST_FAMS | DEV_FAMS) - seen_fams))
    train_fams = sorted(seen_fams - TEST_FAMS - DEV_FAMS)
    if len(train_fams) != 83:
        raise RuntimeError("jumlah family latih %d, harap 83" % len(train_fams))

    # Pass 2: same iteration, raw order restricted to English rows; all train + dev + test
    selected_entries = []
    en_idx = 0
    for shard in shards:
        with open(shard, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if not is_english(r):
                    continue
                fam = r["family"]
                sp = FAM_SPLIT.get(fam, "train")
                if sp in ("train", "dev", "test"):
                    selected_entries.append({"en_index": en_idx, "split": sp, "row": r})
                en_idx += 1
    if en_idx != EXPECTED_EN_ROWS:
        raise RuntimeError("pass kedua berakhir di %d baris english, harap %d" % (en_idx, EXPECTED_EN_ROWS))
    cnt_sel = Counter(e["split"] for e in selected_entries)
    for sp in ("train", "dev", "test"):
        if cnt_sel[sp] != EXPECTED_SELECTED_TOTAL[sp]:
            raise RuntimeError("baris terpilih %s %d, harap %d" % (sp, cnt_sel[sp], EXPECTED_SELECTED_TOTAL[sp]))
    selected_qtype = Counter((e["split"], e["row"]["qtype"]) for e in selected_entries)
    audit = {
        "dataset": DATASET_ID, "revision": DATASET_REV, "subset": SUBSET,
        "english_filter": "language == 'en' OR (language is None AND family != 'j11_multilingual')",
        "total_rows": int(total_rows), "english_rows": int(en_rows),
        "non_english_rows": int(total_rows - en_rows),
        "non_english_languages": dict(non_en_lang),
        "split_counts": {sp: {q: int(split_qtype[(sp, q)]) for q in QTYPE_ORDER} for sp in ("train", "dev", "test")},
        "split_totals": {sp: int(EXPECTED_SPLIT_TOTAL[sp]) for sp in ("train", "dev", "test")},
        "selected_totals": {sp: int(cnt_sel[sp]) for sp in ("train", "dev", "test")},
        "selected_qtype": {sp: {q: int(selected_qtype[(sp, q)]) for q in QTYPE_ORDER}
                           for sp in ("train", "dev", "test")},
        "split_families": {"train": train_fams, "dev": sorted(DEV_FAMS), "test": sorted(TEST_FAMS)},
        "part_qtype": [{"part": k[0], "qtype": k[1], "n": int(v)} for k, v in sorted(part_qtype.items())],
        "soft_targets": [{"qtype": k[0], "kind": k[1], "n": int(v)} for k, v in sorted(soft_counts.items())],
        "state_is_json": int(state_json),
        "noul_option_orders": [{"order_yes_no": list(k), "n": int(v)} for k, v in noul_orders.items()],
        "licenses": [{"license": k, "n": int(v)} for k, v in license_counts.most_common()],
        "schema_bad": dict(schema_bad),
        "sampling": {"mode": "full_train_pool", "cap_rows": None,
                     "note": "semua 213777 baris pool train (83 family); tanpa subsampling/cap"},
    }
    return audit, selected_entries


def download_dataset(db_dir):
    from huggingface_hub import snapshot_download
    db_dir = Path(db_dir)
    try:
        snapshot_download(DATASET_ID, repo_type="dataset", revision=DATASET_REV,
                          local_dir=str(db_dir),
                          allow_patterns=["SHA256SUMS", "README.md",
                                          "data/DecisionBank-260k/*.jsonl"])
    except Exception as e:
        raise RuntimeError("gagal mengunduh DecisionBank %s @ %s: %s" % (DATASET_ID, DATASET_REV, e)) from e
    return db_dir


def download_and_check_model(model_dir):
    from huggingface_hub import snapshot_download
    model_dir = Path(model_dir)
    if not (model_dir / "model.safetensors").exists():
        try:
            snapshot_download(MODEL_ID, revision=MODEL_REV, local_dir=str(model_dir))
        except Exception as e:
            raise RuntimeError("gagal mengunduh model %s @ %s: %s" % (MODEL_ID, MODEL_REV, e)) from e
    required = ["model.safetensors", "rl_agent_config.json",
                "tokenizer/tokenizer_config.json", "tokenizer/tokenizer.json",
                "encoder/config.json"]
    missing = [f for f in required if not (model_dir / f).exists()]
    if missing:
        raise RuntimeError("snapshot model %s tidak lengkap; hilang: %s" % (model_dir, missing))
    files_sha = {}
    for rel in required:
        files_sha[rel] = sha256_file(model_dir / rel)
    return model_dir, files_sha


def load_laya_tokenizer(model_dir):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(Path(model_dir) / "tokenizer"), trust_remote_code=True)
    return tok


def cmd_prepare(args):
    t0 = time.time()
    work = Path(args.work_dir)
    out = Path(args.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    refs = resolve_ref_paths(args.ref_dir, args.ref_test_csv)
    ref_check = check_reference_artifacts(refs)
    ref_rows = load_ref_test_csv(refs["test_csv"])

    db_dir = Path(args.db_dir) if args.db_dir else work / "dataset"
    if not (db_dir / "data" / SUBSET).exists():
        download_dataset(db_dir)
    shards, shard_hash = verify_dataset_snapshot(db_dir, refs)
    audit, selected_entries = scan_dataset(shards)
    audit["shard_sha256"] = shard_hash
    audit["sampling"]["train_rows"] = int(audit["selected_totals"]["train"])
    write_json(out / "data-audit.json", audit)
    write_json(out / "split-families.json", audit["split_families"])

    model_dir = Path(args.model_dir) if args.model_dir else work / "models" / "laya"
    model_dir, model_sha = download_and_check_model(model_dir)

    tok = load_laya_tokenizer(model_dir)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    valid_splits = {"train", "dev", "test"}
    if not set(splits) <= valid_splits:
        raise RuntimeError("invalid splits: %r" % (splits,))
    if "test" not in splits or "dev" not in splits:
        raise RuntimeError("prepare must build dev and test items; got %r" % (splits,))
    by_split = {sp: [e for e in selected_entries if e["split"] == sp] for sp in splits}

    alignment = {"attempted": True, "splits_built": splits, "columns": list(ALIGN_COLS)}
    try:
        item_sets = {}
        skips_all = {}
        trunc_all = {}
        for sp in splits:
            items, skips, trunc = build_items(by_split[sp], tok, args.max_len, args.head_max_len)
            items_n = len(items)
            if item_sets.get(sp) is not None:
                raise RuntimeError("duplicate split build")
            item_sets[sp] = items
            skips_all[sp] = skips
            trunc_all[sp] = trunc
            expect_n = EXPECTED_SELECTED_TOTAL[sp]
            if items_n != expect_n:
                raise RuntimeError("built %s items %d != expected %d; skips=%r"
                                   % (sp, items_n, expect_n, skips))
            if skips:
                raise RuntimeError("item conversion skips in %s (fail loud): %r" % (sp, skips))
            ids = [str(it["id"]) for it in items]
            if len(set(ids)) != len(ids):
                raise RuntimeError("duplicate ids in built %s items" % sp)
            for qt in QTYPE_ORDER:
                got = sum(1 for it in items if it["qtype_name"] == qt)
                want = EXPECTED_SPLIT_QTYPE[sp][qt]
                if got != want:
                    raise RuntimeError("built %s/%s count %d != %d" % (sp, qt, got, want))

        items_dev = item_sets["dev"]
        items_test = item_sets["test"]
        # Strong test row-by-row alignment vs arm2
        alignment["test"] = verify_test_alignment(items_test, ref_rows)
        # Dev checks (no arm2 per-row dev file exists)
        dev_ids = [str(it["id"]) for it in items_dev]
        if len(items_dev) != 15621 or len(set(dev_ids)) != 15621:
            raise RuntimeError("dev items count/unique invalid: %d/%d" % (len(items_dev), len(set(dev_ids))))
        dev_fams = Counter(it["family"] for it in items_dev)
        if set(dev_fams) != DEV_FAMS or any(v <= 0 for v in dev_fams.values()):
            raise RuntimeError("dev family set invalid: %r" % dict(dev_fams))
        dev_hash = sha256_json([[str(it["id"]), int(it["label"])] for it in items_dev])
        alignment["dev"] = {
            "status": "PASS",
            "rows": len(items_dev),
            "unique_ids": len(set(dev_ids)),
            "qtype_counts": {qt: sum(1 for it in items_dev if it["qtype_name"] == qt) for qt in QTYPE_ORDER},
            "family_counts": dict(sorted(dev_fams.items())),
            "id_label_order_sha256": dev_hash,
            "arm2_dev_trunc_reference": ref_check["dev_trunc_arm2_reference"],
            "note": "no arm2 per-row dev artifact; deterministic shared code path + test match + exact counts",
        }
        alignment["group_stats"] = {sp: group_stats(item_sets[sp]) for sp in splits}
        alignment["laya_truncation"] = {}
        for sp in splits:
            alignment["laya_truncation"][sp] = {
                qt: {"n": sum(1 for it in item_sets[sp] if it["qtype_name"] == qt),
                     "truncated": sum(1 for it in item_sets[sp] if it["qtype_name"] == qt and it["truncated"])}
                for qt in QTYPE_ORDER}
            alignment["laya_truncation"][sp]["total"] = {
                "n": len(item_sets[sp]),
                "truncated": int(sum(1 for it in item_sets[sp] if it["truncated"])),
                "truncated_pct": round(100.0 * sum(1 for it in item_sets[sp] if it["truncated"]) / len(item_sets[sp]), 2),
            }
        if "train" in item_sets:
            items_train = item_sets["train"]
            train_ids = [str(it["id"]) for it in items_train]
            if len(items_train) != 213777 or len(set(train_ids)) != 213777:
                raise RuntimeError("train items count/unique invalid: %d/%d" % (len(items_train), len(set(train_ids))))
            if any(not str(it.get("group_id") or "").strip() for it in items_train):
                raise RuntimeError("train items contain empty group_id")
            alignment["train"] = {
                "status": "PASS",
                "rows": len(items_train),
                "unique_ids": len(set(train_ids)),
                "qtype_counts": {qt: sum(1 for it in items_train if it["qtype_name"] == qt) for qt in QTYPE_ORDER},
                "family_count": len(set(it["family"] for it in items_train)),
                "id_order_sha256": sha256_json(train_ids),
                "ddp_dropped_tail_index": DROPPED_TAIL_INDEX,
                "ddp_dropped_tail_id": str(items_train[DROPPED_TAIL_INDEX]["id"]),
                "n_trim": TRAIN_TRIM_N,
                "n_per_rank": TRAIN_TRIM_N // WORLD_SIZE_REQUIRED,
            }
        alignment["skips"] = skips_all
        alignment["alignment_status"] = "PASS"
        alignment["reference_checks"] = ref_check
        write_json(out / "alignment.json", alignment)
        write_json(work / "alignment.json", alignment)
    except Exception as e:
        alignment["alignment_status"] = "FAIL"
        alignment["error"] = "%s: %s" % (type(e).__name__, str(e))
        write_json(out / "alignment.json", alignment)
        raise

    # data-siap.csv
    ringkas = []
    for sp in splits:
        ringkas += summarise_items(item_sets[sp], sp)
    cols = ["split", "qtype", "n", "soft", "hard", "truncated", "truncated_pct",
            "state_tokens_p50", "state_tokens_p90", "state_tokens_max",
            "options_min", "options_max"]
    with open(out / "data-siap.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in ringkas:
            w.writerow(r)

    # Persist items under work dir (never in results output)
    import torch
    items_dir = work / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    eval_items = {"dev": item_sets["dev"], "test": item_sets["test"]}
    torch.save(eval_items, str(items_dir / "eval_items.pt"))
    saved = {"eval_items.pt": str(items_dir / "eval_items.pt")}
    if "train" in item_sets:
        torch.save({"train": item_sets["train"]}, str(items_dir / "train_items.pt"))
        saved["train_items.pt"] = str(items_dir / "train_items.pt")

    manifest = {
        "stage": "prepare",
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "id": DATASET_ID, "revision": DATASET_REV, "subset": SUBSET,
            "english_filter": audit["english_filter"],
            "total_rows": audit["total_rows"], "english_rows": audit["english_rows"],
            "non_english_rows": audit["non_english_rows"],
            "split_counts": audit["split_counts"], "split_totals": audit["split_totals"],
            "selected_totals": audit["selected_totals"], "selected_qtype": audit["selected_qtype"],
            "split_families": audit["split_families"],
            "shard_sha256": audit["shard_sha256"],
            "schema_bad": audit["schema_bad"],
            "licenses": audit["licenses"],
            "pass_order": "pass1 raw scan (shards sorted, lines in order) + pass2 raw order selected entries; no sort/sampling",
        },
        "model": {"repo": MODEL_ID, "revision": MODEL_REV, "files_sha256": model_sha,
                  "local_dir": str(model_dir)},
        "packages": package_versions(),
        "protocol": {
            "max_len": MAX_LEN, "head_max_len": HEAD_MAX_LEN,
            "right_truncation_preserve_state": True,
            "tokenizer": "Laya native tokenizer (not Nextera)",
            "laya_package_pin": LAYA_PKG_VERSION,
            "expected_torch_version": EXPECTED_TORCH_VERSION,
            "expected_transformers_version": EXPECTED_TRANSFORMERS_VERSION,
            "seed": SEED,
        },
        "splits_built": splits,
        "items": {"counts": {sp: len(item_sets[sp]) for sp in splits},
                  "files": saved,
                  "skips": skips_all,
                  "group_stats": alignment["group_stats"]},
        "alignment_status": alignment["alignment_status"],
        "alignment": alignment,
        "data_siap": ringkas,
        "runtime_seconds": round(time.time() - t0, 1),
        "failure": None,
        "fail_loud_no_1gpu_fallback": True,
    }
    write_json(out / "prepare-manifest.json", manifest)
    print(json.dumps({"prepare": "OK", "counts": manifest["items"]["counts"],
                      "alignment_status": alignment["alignment_status"],
                      "runtime_seconds": manifest["runtime_seconds"]}, indent=2))


# ---------------------------------------------------------------------------
# Model loading / validation (native Laya)
# ---------------------------------------------------------------------------

def _paksa_sdpa_soft(model):
    """Disable FlexAttention in any loaded module exposing HAS_FLEX_ATTENTION."""
    mods = []
    for m in model.modules():
        mod = sys.modules.get(type(m).__module__)
        if mod is not None and getattr(mod, "HAS_FLEX_ATTENTION", False):
            mod.HAS_FLEX_ATTENTION = False
            if mod.__name__ not in mods:
                mods.append(mod.__name__)
    return sorted(mods)


def validate_model(model, tok, cfg, ckpt):
    from laya.common import DecisionModel
    ckpt = Path(ckpt)
    if not isinstance(model, DecisionModel):
        raise RuntimeError("loaded model is not laya.common.DecisionModel: %r" % type(model))
    total = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.encoder.parameters()) if hasattr(model, "encoder") else 0
    head = total - enc
    if total <= 0 or enc <= 0 or head <= 0:
        raise RuntimeError("unexpected parameter split: total=%d encoder=%d head=%d" % (total, enc, head))
    try:
        head_layers = int(cfg.get("head_layers"))
    except Exception as e:
        raise RuntimeError("cfg head_layers missing/invalid: %r" % (cfg.get("head_layers"),)) from e
    if not (1 <= head_layers <= 8):
        raise RuntimeError("cfg head_layers implausible: %r" % (head_layers,))

    tok_len = int(len(tok))
    specials = {}
    alt = {"cls": ("cls_token_id", "bos_token_id"),
           "sep": ("sep_token_id", "eos_token_id"),
           "pad": ("pad_token_id",),
           "mask": ("mask_token_id",)}
    for key, names in alt.items():
        val = None
        for n in names:
            v = getattr(tok, n, None)
            if v is not None:
                val = int(v)
                break
        if val is None or not (0 <= val < max(tok_len, 1)):
            raise RuntimeError("tokenizer special %s invalid: %r (len=%d)" % (key, val, tok_len))
        specials[key] = val
    probe = tok("Decision models should be calibrated.", add_special_tokens=True)["input_ids"]
    unk = getattr(tok, "unk_token_id", None)
    if not probe or (unk is not None and all(int(i) == int(unk) for i in probe)):
        raise RuntimeError("tokenizer probe failed/unhealthy: %r" % (probe[:10],))
    temp = cfg.get("temperature")
    temp_expected = False
    try:
        temp_expected = [float(x) for x in temp] == [1.0, 1.0, 1.0]
    except Exception:
        temp_expected = False
    info = {
        "ckpt": str(ckpt),
        "model_type": type(model).__name__,
        "param_total": int(total),
        "param_encoder": int(enc),
        "param_head": int(head),
        "param_expected_approx_321_9m": 321_900_000,
        "param_total_matches_approx": bool(abs(total - 321_900_000) < 25_000_000),
        "head_layers": head_layers,
        "tokenizer_class": type(tok).__name__,
        "tokenizer_len": tok_len,
        "tokenizer_specials": specials,
        "tokenizer_probe_len": len(probe),
        "cfg_max_len": cfg.get("max_len"),
        "cfg_head_max_len": cfg.get("head_max_len"),
        "cfg_temperature": temp,
        "cfg_temperature_expected_1_1_1": bool(temp_expected),
        "temperature_primary_metrics": "raw softmax, no temperature scaling",
        "max_len_used": MAX_LEN,
        "head_max_len_used": HEAD_MAX_LEN,
    }
    return info


def load_laya_native(ckpt, validate=True):
    """Native Laya loader (mirrors fresh_compare.load_laya_checkpoint Laya branch)."""
    import torch
    from laya.train import load_checkpoint
    ckpt = Path(ckpt)
    required = ["model.safetensors", "rl_agent_config.json",
                "tokenizer/tokenizer_config.json", "encoder/config.json"]
    missing = [f for f in required if not (ckpt / f).exists()]
    if missing:
        raise RuntimeError("checkpoint %s incomplete; missing %s" % (ckpt, missing))
    cfg_path = ckpt / "rl_agent_config.json"
    _cfg_head = json.loads(cfg_path.read_text(encoding="utf-8-sig"))
    if (ckpt / "encoder" / "modeling_nexterabert_v2_hf.py").exists():
        raise RuntimeError("unexpected Nextera remote code inside Laya checkpoint: %s" % ckpt)
    try:
        model, tok, cfg = load_checkpoint(str(ckpt))
    except Exception as e:
        raise RuntimeError("laya.train.load_checkpoint failed for %s: %s: %s"
                           % (ckpt, type(e).__name__, e)) from e
    model = model.float()
    model.eval()
    flex = _paksa_sdpa_soft(model)
    info = validate_model(model, tok, cfg, ckpt) if validate else {"ckpt": str(ckpt)}
    info["flex_disabled_mods"] = flex
    info["torch_dtype_after_load"] = str(next(model.parameters()).dtype).replace("torch.", "")
    return model, tok, cfg, info


def forward_logits(model, batch, device, amp=True):
    import torch
    args = (batch["input_ids"], batch["attention_mask"], batch["marker_pos"],
            batch["marker_mask"], batch["qtype"])
    use_amp = bool(amp) and device.type == "cuda"
    if use_amp:
        with torch.autocast(device_type=device.type, dtype=torch.float16):
            logits, _ = model(*args)
    else:
        logits, _ = model(*args)
    return logits.float()


def _to_device(batch, device):
    import torch
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items() if k != "meta"}


def _encode_batch(tok, items, idxs, max_len, head_max_len):
    from laya.train import encode_item, collate_items
    enc = [encode_item(tok, items[i], max_len, head_max_len) for i in idxs]
    return collate_items([enc], tok.pad_token_id)


def _gpu_worker_gate(stage):
    """Fail-loud GPU/world gate before any model work. No 1-GPU fallback."""
    import torch
    import torch.distributed as dist
    env_world = int(os.environ.get("WORLD_SIZE", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    n_dev = int(torch.cuda.device_count())
    if n_dev < 2 or n_dev != WORLD_SIZE_REQUIRED:
        raise RuntimeError("%s requires exactly 2 GPUs (T4x2); detected device_count=%d; "
                           "no 1-GPU fallback" % (stage, n_dev))
    if env_world != WORLD_SIZE_REQUIRED:
        raise RuntimeError("%s requires WORLD_SIZE=2 via torchrun --nproc_per_node=2; got %d"
                           % (stage, env_world))
    if local_rank not in (0, 1):
        raise RuntimeError("%s invalid LOCAL_RANK=%d" % (stage, local_rank))
    names = [torch.cuda.get_device_name(i) for i in range(n_dev)]
    if names != ["Tesla T4", "Tesla T4"]:
        raise RuntimeError("%s requires both GPUs Tesla T4; got %r" % (stage, names))
    torch.cuda.set_device(local_rank)
    if int(torch.cuda.current_device()) != local_rank:
        raise RuntimeError("%s current_device %d != local_rank %d"
                           % (stage, int(torch.cuda.current_device()), local_rank))
    dist.init_process_group("nccl")
    rank = int(dist.get_rank())
    world = int(dist.get_world_size())
    if world != WORLD_SIZE_REQUIRED:
        raise RuntimeError("%s dist world_size=%d != 2" % (stage, world))
    if int(local_rank) != rank:
        raise RuntimeError("%s local_rank %d != rank %d" % (stage, local_rank, rank))
    if int(torch.cuda.current_device()) != rank:
        raise RuntimeError("%s current_device %d != rank %d" % (stage, int(torch.cuda.current_device()), rank))
    device = torch.device("cuda", local_rank)
    return {
        "rank": rank, "world_size": world, "local_rank": local_rank,
        "device": device, "device_index": int(torch.cuda.current_device()),
        "device_name": torch.cuda.get_device_name(local_rank),
        "device_count": n_dev, "device_names": names,
    }


# ---------------------------------------------------------------------------
# Reload gate: save_checkpoint -> load_checkpoint consistency
# ---------------------------------------------------------------------------

def cmd_reload_gate(args):
    import torch
    from laya.train import save_checkpoint as laya_save_checkpoint
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    model, tok, cfg, minfo = load_laya_native(args.ckpt, validate=True)
    payload = torch.load(args.items, map_location="cpu", weights_only=False)
    split = args.split
    if split not in payload:
        raise RuntimeError("split %r missing in %s" % (split, args.items))
    items = payload[split]
    idxs = [int(x) for x in args.indices.split(",")]
    batch = _to_device(_encode_batch(tok, items, idxs, args.max_len, args.head_max_len), torch.device("cpu"))
    model.eval()
    with torch.no_grad():
        logits_a = forward_logits(model, batch, torch.device("cpu"), amp=False)
    tmp_ckpt = work / "tmp_reload_gate_ckpt"
    if tmp_ckpt.exists():
        shutil.rmtree(tmp_ckpt)
    # Preserve base config keys (esp. act_costs: laya.build_model derives
    # n_act = len(act_costs)+1; dropping it builds a 1-logit act_head and strict load fails).
    cfg_ckpt = dict(cfg)
    cfg_ckpt.update({
        "encoder": MODEL_ID,
        "encoder_revisi": MODEL_REV,
        "head_layers": int(cfg.get("head_layers", minfo.get("head_layers", 2))),
        "max_len": int(args.max_len),
        "head_max_len": int(args.head_max_len),
        "option_layout": "sequential",
        "fine_tuned": False,
        "temperature": [1.0, 1.0, 1.0],
        "reload_gate": True,
    })
    laya_save_checkpoint(model, tok, cfg_ckpt, str(tmp_ckpt))
    model2, tok2, cfg2, minfo2 = load_laya_native(tmp_ckpt, validate=True)
    with torch.no_grad():
        logits_b = forward_logits(model2, batch, torch.device("cpu"), amp=False)
    max_diff = float((logits_a - logits_b).abs().max().item())
    specials_a = minfo["tokenizer_specials"]
    specials_b = minfo2["tokenizer_specials"]
    specials_eq = bool(specials_a == specials_b)
    param_eq = bool(minfo["param_total"] == minfo2["param_total"] and
                    minfo["param_encoder"] == minfo2["param_encoder"])
    ok = bool(max_diff < 5e-3 and specials_eq and param_eq)
    shutil.rmtree(tmp_ckpt, ignore_errors=True)
    out = {
        "reload_max_diff": max_diff,
        "reload_ok": ok,
        "tokenizer_specials_equal": specials_eq,
        "tokenizer_specials": specials_a,
        "param_count_equal": param_eq,
        "param_total": minfo["param_total"],
        "param_encoder": minfo["param_encoder"],
        "param_head": minfo["param_head"],
        "split": split,
        "indices": idxs,
        "max_len": int(args.max_len),
        "head_max_len": int(args.head_max_len),
        "tmp_ckpt_removed": not tmp_ckpt.exists(),
        "model_info": minfo,
    }
    write_json(args.out, out)
    print(json.dumps(out, indent=2))
    if not ok:
        raise RuntimeError("reload gate FAILED: max_diff=%r specials_eq=%r param_eq=%r"
                           % (max_diff, specials_eq, param_eq))


# ---------------------------------------------------------------------------
# Eval worker (torchrun --standalone --nproc_per_node=2)
# ---------------------------------------------------------------------------

def _collect_chunk(model, tok, items, idxs, max_len, head_max_len, device, amp):
    import torch
    batch = _to_device(_encode_batch(tok, items, idxs, max_len, head_max_len), device)
    try:
        with torch.no_grad():
            logits = forward_logits(model, batch, device, amp=amp)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(idxs) == 1:
            raise
        mid = len(idxs) // 2
        left, _ = _collect_chunk(model, tok, items, idxs[:mid], max_len, head_max_len, device, amp)
        right, _ = _collect_chunk(model, tok, items, idxs[mid:], max_len, head_max_len, device, amp)
        return left + right, True
    logits = logits.detach().cpu().numpy()
    out = []
    for row_logits, idx in zip(logits, idxs):
        k = int(items[idx]["k"])
        vals = [float(x) for x in row_logits[:k]]
        m = max(vals)
        exps = [math.exp(x - m) for x in vals]
        s = sum(exps)
        if s <= 0 or not math.isfinite(s):
            raise RuntimeError("bad softmax denominator idx=%d" % idx)
        out.append((int(idx), [x / s for x in exps]))
    return out, False


def _eval_record(it, split, idx, probs, gz_decimals=8):
    """Per-row eval record using reference notebook-02 prob_stats semantics.

    ``label``/``gold_label`` are the dataset option-order label (kept for
    alignment with the arm2 reference). The internal target order may differ
    (e.g. noul internal false/true), so gold must come from argmax(target) and
    p_gold from sum(p * target) — never probs[label].
    """
    k = int(it["k"])
    label = int(it["label"])
    target = [float(x) for x in it["target"][:k]]
    probs_r = [round(float(p), gz_decimals) for p in probs[:k]]
    pred = int(max(range(k), key=lambda i: probs_r[i]))
    gold = int(max(range(k), key=lambda i: target[i]))
    p_gold = float(sum(p * t for p, t in zip(probs_r, target)))
    conf = float(max(probs_r))
    loss = -sum(t * math.log(max(p, 1e-12)) for t, p in zip(target, probs_r))
    correct = bool(pred == gold)
    rec = {
        "id": str(it["id"]),
        "group_id": str(it["group_id"]),
        "family": str(it["family"]),
        "part": str(it["part"]),
        "qtype": str(it["qtype_name"]),
        "k": k,
        "label": label,
        "gold_label": label,
        "gold_internal": gold,
        "soft_target": bool(it["soft_target"]),
        "state_tokens": int(it["state_tokens"]),
        "state_room": int(it["state_room"]),
        "truncated": bool(it["truncated"]),
        "pred": pred,
        "p_gold": p_gold,
        "conf": conf,
        "correct": correct,
        "loss": loss,
        "probs": probs_r,
        "row_index": int(idx),
        "split": str(split),
    }
    return rec


def cmd_eval_worker(args):
    import torch
    import torch.distributed as dist
    t0 = time.time()
    gate = _gpu_worker_gate(f"eval[{args.stage}]")
    rank = gate["rank"]
    world = gate["world_size"]
    device = gate["device"]
    local_rank = gate["local_rank"]
    device_name = gate["device_name"]
    print("  [%s] rank %d/%d cuda:%d (%s) | device_count=%d"
          % (args.stage, rank, world, local_rank, device_name, gate["device_count"]), flush=True)

    model, tok, cfg, minfo = load_laya_native(args.ckpt, validate=True)
    model.to(device).eval()
    payload = torch.load(args.items, map_location="cpu", weights_only=False)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]

    ref_rows = None
    if args.arm2_ref_csv:
        if rank == 0:
            ref_rows = load_ref_test_csv(args.arm2_ref_csv)
        # all ranks validate ids for test before work
        ref_ids = [str(r["id"]) for r in load_ref_test_csv(args.arm2_ref_csv)] if "test" in splits else None
        if "test" in splits:
            test_ids = [str(it["id"]) for it in payload["test"]]
            if ref_ids != test_ids:
                raise RuntimeError("item test order != arm2 reference order (pre-eval gate)")

    rank_info = {
        "rank": int(rank), "local_rank": int(local_rank),
        "device_index": int(gate["device_index"]),
        "device_name": device_name,
        "world_size": int(world), "device_count": int(gate["device_count"]),
        "counts": {}, "truncated_counts": {}, "oom_events": 0,
    }
    all_rows = []
    metrics_meta = {"stage": args.stage, "ckpt": str(args.ckpt), "splits": splits,
                    "batch_per_gpu": int(args.batch), "amp": bool(args.amp),
                    "max_len": int(args.max_len), "head_max_len": int(args.head_max_len),
                    "model_info": minfo, "packages": package_versions(),
                    "mode": "raw softmax, no temperature scaling",
                    "sharding": "length-sorted order[rank::world_size], merge by original index"}
    eval_t0 = time.time()
    for split in splits:
        items = payload[split]
        n = len(items)
        order = sorted(range(n), key=lambda i: len(items[i]["state_ids"]) + 24 * int(items[i]["k"]))
        my_order = order[rank::world]
        if rank == 0:
            print("  [%s/%s] n=%d batch/GPU=%d amp=%s" % (args.stage, split, n, args.batch, bool(args.amp)),
                  flush=True)
        if not my_order and n > 0:
            raise RuntimeError("rank %d got zero %s rows" % (rank, split))
        local_probs = {}
        nb = 0
        t_sp = time.time()
        for start in range(0, len(my_order), args.batch):
            idxs = my_order[start:start + args.batch]
            recs, oom = _collect_chunk(model, tok, items, idxs, args.max_len,
                                       args.head_max_len, device, bool(args.amp))
            if oom:
                rank_info["oom_events"] += 1
            for idx, probs in recs:
                if idx in local_probs:
                    raise RuntimeError("duplicate local idx %d" % idx)
                local_probs[idx] = probs
            nb += 1
            if rank == 0 and (nb % 100 == 0 or start + args.batch >= len(my_order)):
                print("  [%s/%s] rank0 %d/%d (%.1fs)"
                      % (args.stage, split, min(start + args.batch, len(my_order)),
                         len(my_order), time.time() - t_sp), flush=True)
        if len(local_probs) != len(my_order):
            raise RuntimeError("rank %d processed %d != assigned %d for %s"
                               % (rank, len(local_probs), len(my_order), split))
        counts = [None] * world
        dist.all_gather_object(counts, int(len(local_probs)))
        if rank == 0:
            if any(c <= 0 for c in counts) or sum(counts) != n:
                raise RuntimeError("eval %s/%s per-rank counts invalid: %r (total %d)"
                                   % (args.stage, split, counts, n))
            print("  [%s/%s] per-rank counts: %r (total %d)" % (args.stage, split, counts, n), flush=True)
        rank_info["counts"][split] = int(len(local_probs))
        trunc_count = int(sum(1 for i in my_order if items[i]["truncated"]))
        rank_info["truncated_counts"][split] = trunc_count
        tmp_path = out_dir / ("_eval_%s_%s_rank%d.pt" % (args.stage, split, rank))
        torch.save(local_probs, str(tmp_path))
        dist.barrier()
        if rank == 0:
            merged = [None] * n
            for r in range(world):
                p = out_dir / ("_eval_%s_%s_rank%d.pt" % (args.stage, split, r))
                part = torch.load(str(p), map_location="cpu", weights_only=False)
                if not isinstance(part, dict):
                    raise RuntimeError("partial eval not a dict: %s" % p)
                for idx, probs in part.items():
                    idx = int(idx)
                    if merged[idx] is not None:
                        raise RuntimeError("duplicate idx during merge: %d" % idx)
                    merged[idx] = probs
            if any(x is None for x in merged):
                raise RuntimeError("merge eval %s/%s: missing records" % (args.stage, split))
            records = []
            for idx in range(n):
                it = items[idx]
                rec = _eval_record(it, split, idx, merged[idx])
                if split == "test" and ref_rows is not None:
                    rr = ref_rows[idx]
                    if str(rr["id"]) != rec["id"]:
                        raise RuntimeError("test output id order mismatch at %d" % idx)
                    if str(rr.get("state_tokens", "")) != "":
                        rec["arm2_state_tokens"] = int(rr["state_tokens"])
                    if str(rr.get("truncated", "")) != "":
                        rec["arm2_truncated"] = parse_bool(rr["truncated"], "truncated")
                records.append(rec)
            write_jsonl_gz(out_dir / f"pred_rows_{split}.jsonl.gz", records)
            rows_m = compute_metric_rows(records, items, split)
            all_rows.extend(rows_m)
            for r in range(world):
                p = out_dir / ("_eval_%s_%s_rank%d.pt" % (args.stage, split, r))
                if p.exists():
                    p.unlink()
            print("  [%s/%s] merged %d rows -> pred_rows_%s.jsonl.gz" % (args.stage, split, n, split), flush=True)
        dist.barrier()

    rank_info["seconds"] = round(time.time() - eval_t0, 1)
    rank_info["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated(local_rank) / 1e6, 1)
    rank_info["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved(local_rank) / 1e6, 1)
    all_infos = [None] * world
    dist.all_gather_object(all_infos, rank_info)
    if rank == 0:
        all_infos = sorted(all_infos, key=lambda x: x["rank"])
        expected_counts = {sp: len(payload[sp]) for sp in splits}
        validate_rank_proofs(all_infos, expected_counts)
        for info in all_infos:
            write_json(out_dir / ("rank_info_rank%d.json" % int(info["rank"])), info)
        write_json(out_dir / ("eval-ranks_%s.json" % args.stage), all_infos)
        write_metrics(out_dir, all_rows, metrics_meta)
        overall = [r for r in all_rows if r["group"] == "overall"]
        summary = {
            "stage": args.stage,
            "splits": splits,
            "counts": {sp: int(len(payload[sp])) for sp in splits},
            "rank_info": all_infos,
            "device_names": [x["device_name"] for x in all_infos],
            "world_size": int(world),
            "truncated": {sp: int(sum(1 for it in payload[sp] if it["truncated"])) for sp in splits},
            "overall": overall,
            "model_info": minfo,
            "packages": package_versions(),
            "runtime_seconds": round(time.time() - t0, 1),
            "metrics_file": "metrics.csv",
            "pred_files": [f"pred_rows_{sp}.jsonl.gz" for sp in splits],
            "max_len": int(args.max_len), "head_max_len": int(args.head_max_len),
            "batch_per_gpu": int(args.batch), "amp": bool(args.amp),
            "raw_probabilities_only": True,
        }
        write_json(out_dir / f"eval-summary-{args.stage}.json", summary)
        print(json.dumps({"stage": args.stage, "overall": overall,
                          "rank_devices": [(x["rank"], x["device_index"], x["device_name"],
                                            x["peak_allocated_mb"], x["counts"]) for x in all_infos]},
                         indent=2, default=str))
    dist.barrier()
    dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Rank proof + eval output verification (parent / CPU)
# ---------------------------------------------------------------------------

def validate_rank_proofs(ranks, expected_counts, require_tesla=True):
    if not isinstance(ranks, list) or len(ranks) != 2:
        raise RuntimeError("rank proof requires exactly 2 ranks; got %r" % (ranks,))
    if sorted(int(x.get("rank", -1)) for x in ranks) != [0, 1]:
        raise RuntimeError("rank proof ranks invalid: %r" % [x.get("rank") for x in ranks])
    if len({int(x.get("device_index", -1)) for x in ranks}) != 2:
        raise RuntimeError("rank proof device_index not distinct: %r" % [x.get("device_index") for x in ranks])
    if {int(x.get("device_index", -1)) for x in ranks} != {0, 1}:
        raise RuntimeError("rank proof device_index set != {0,1}: %r" % [x.get("device_index") for x in ranks])
    for x in ranks:
        if int(x.get("world_size", 0)) != 2 or int(x.get("device_count", 0)) != 2:
            raise RuntimeError("rank proof world_size/device_count != 2: %r" % x)
        if int(x.get("local_rank", -1)) != int(x.get("rank", -2)):
            raise RuntimeError("rank proof local_rank != rank: %r" % x)
        if int(x.get("device_index", -1)) != int(x.get("local_rank", -2)):
            raise RuntimeError("rank proof device_index != local_rank: %r" % x)
        if require_tesla and str(x.get("device_name")) != "Tesla T4":
            raise RuntimeError("rank proof device_name != Tesla T4: %r" % x.get("device_name"))
        if not str(x.get("device_name") or "").strip():
            raise RuntimeError("rank proof missing device_name: %r" % x)
        if float(x.get("peak_allocated_mb", 0.0)) <= 0.0:
            raise RuntimeError("rank proof peak_allocated_mb <= 0: %r" % x)
    for sp, n in expected_counts.items():
        cs = [int(x.get("counts", {}).get(sp, 0)) for x in ranks]
        if any(c <= 0 for c in cs) or sum(cs) != int(n):
            raise RuntimeError("rank proof counts invalid for %s: %r (expected total %d)" % (sp, cs, n))
    return True


def cmd_verify_eval(args):
    import torch
    out = Path(args.out)
    payload = torch.load(args.items, map_location="cpu", weights_only=False)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    r0 = read_json(out / "rank_info_rank0.json")
    r1 = read_json(out / "rank_info_rank1.json")
    combined = out / f"eval-ranks_{args.stage}.json"
    if not combined.exists():
        raise RuntimeError("missing %s" % combined)
    ranks = read_json(combined)
    validate_rank_proofs(ranks, {sp: len(payload[sp]) for sp in splits})
    validate_rank_proofs([r0, r1], {sp: len(payload[sp]) for sp in splits})
    if sorted(ranks, key=lambda x: x["rank"]) != sorted([r0, r1], key=lambda x: x["rank"]):
        raise RuntimeError("rank_info files do not match eval-ranks json")
    required_fields = ("id", "group_id", "family", "part", "qtype", "k", "label",
                       "gold_label", "gold_internal", "soft_target", "state_tokens",
                       "state_room", "truncated", "pred", "p_gold", "conf",
                       "correct", "loss", "probs")
    summary = {"stage": args.stage, "splits": {}, "rank_proof_ok": True}
    for sp in splits:
        items = payload[sp]
        p = out / f"pred_rows_{sp}.jsonl.gz"
        if not p.exists():
            raise RuntimeError("missing pred rows file: %s" % p)
        rows = read_jsonl_gz(p)
        if len(rows) != len(items):
            raise RuntimeError("%s rows %d != items %d" % (p.name, len(rows), len(items)))
        for i, (rec, it) in enumerate(zip(rows, items)):
            if str(rec.get("id")) != str(it["id"]):
                raise RuntimeError("pred row id order mismatch %s row %d: %r vs %r"
                                   % (sp, i, rec.get("id"), it["id"]))
            for f in required_fields:
                if f not in rec:
                    raise RuntimeError("pred row %s row %d missing field %s" % (sp, i, f))
            k = int(it["k"])
            if len(rec["probs"]) != k:
                raise RuntimeError("pred row %s row %d probs len %d != k %d" % (sp, i, len(rec["probs"]), k))
            if int(rec["k"]) != k or int(rec["label"]) != int(it["label"]):
                raise RuntimeError("pred row %s row %d k/label mismatch" % (sp, i))
            # Reference semantics: gold = argmax(target), p_gold = sum(p * target),
            # correct = (pred == gold). Fail loud if a row was scored by dataset label.
            tgt = [float(x) for x in it["target"][:k]]
            gold = int(max(range(k), key=lambda j: tgt[j]))
            if int(rec["gold_internal"]) != gold:
                raise RuntimeError("pred row %s row %d gold_internal %r != argmax(target) %d"
                                   % (sp, i, rec["gold_internal"], gold))
            if bool(rec["correct"]) != (int(rec["pred"]) == gold):
                raise RuntimeError("pred row %s row %d correct %r != (pred %r == gold %d)"
                                   % (sp, i, rec["correct"], rec["pred"], gold))
            p_gold_ref = float(sum(float(p) * t for p, t in zip(rec["probs"], tgt)))
            if abs(float(rec["p_gold"]) - p_gold_ref) > 1e-9:
                raise RuntimeError("pred row %s row %d p_gold %r != sum(p*target) %r"
                                   % (sp, i, rec["p_gold"], p_gold_ref))
        summary["splits"][sp] = {"rows": len(rows), "unique_ids": len({str(r["id"]) for r in rows})}
    if not (out / "metrics.csv").exists() or not (out / "metrics.json").exists():
        raise RuntimeError("metrics files missing in %s" % out)
    summ_file = out / f"eval-summary-{args.stage}.json"
    if not summ_file.exists():
        raise RuntimeError("missing %s" % summ_file)
    summary["eval_summary"] = str(summ_file)
    write_json(out / f"verify-eval-{args.stage}.json", summary)
    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# FT worker (torchrun --standalone --nproc_per_node=2, DDP, no-warmup cosine)
# ---------------------------------------------------------------------------

def _ft_progress(path, payload):
    if path is None:
        return
    try:
        write_json(path, payload)
    except Exception as e:  # best-effort diagnostics only
        print("progress write failed:", e, flush=True)


def _run_smoke_probe(ddp_model, model, tok, items, my_order, device, micro, max_len,
                     head_max_len, rank, world):
    """One smoke fwd+bwd at given micro on real first batch; returns per-rank dict."""
    import torch
    from laya.train import soft_ce_loss
    local = {"micro": int(micro), "oom": False, "error": None, "loss": None,
             "gnorm": None, "nenc": 0, "nhead": 0, "finite": False}
    try:
        torch.cuda.empty_cache()
        ddp_model.zero_grad(set_to_none=True)
        idxs = my_order[:micro]
        if not idxs:
            raise RuntimeError("smoke batch empty")
        batch = _to_device(_encode_batch(tok, items, idxs, max_len, head_max_len), device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits, _ = ddp_model(batch["input_ids"], batch["attention_mask"],
                                  batch["marker_pos"], batch["marker_mask"], batch["qtype"])
        loss = soft_ce_loss(logits.float(), batch["target"].float(), batch["marker_mask"])
        loss_val = float(loss.item())
        finite = bool(torch.isfinite(loss).item())
        loss.backward()
        enc_grads = [p.grad for n, p in model.named_parameters()
                     if n.startswith("encoder.") and p.grad is not None]
        head_grads = [p.grad for n, p in model.named_parameters()
                      if not n.startswith("encoder.") and p.grad is not None]
        grads_finite = all(bool(torch.isfinite(g).all().item()) for g in enc_grads + head_grads)
        gnorm = 0.0
        if enc_grads:
            gnorm = float(torch.sqrt(sum((g.detach().float() ** 2).sum()
                                         for g in enc_grads)).item())
        local.update({
            "loss": loss_val, "finite": finite,
            "nenc": len(enc_grads), "nhead": len(head_grads),
            "gnorm": gnorm,
            "valid": bool(finite and enc_grads and head_grads and grads_finite
                          and math.isfinite(gnorm) and gnorm > 0),
        })
    except torch.cuda.OutOfMemoryError as e:
        local["oom"] = True
        local["error"] = "OutOfMemoryError: %s" % str(e)[:200]
    except Exception as e:  # noqa: BLE001
        local["error"] = "%s: %s" % (type(e).__name__, str(e)[:300])
    finally:
        try:
            ddp_model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        except Exception:
            pass
    return local


def cmd_ft_worker(args):
    import numpy as np
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from laya.train import soft_ce_loss, save_checkpoint as laya_save_checkpoint

    cfg_in = read_json(args.config)
    config_path = Path(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_dir = Path(args.final_dir)
    result_path = Path(args.result_json)
    progress_path = Path(args.progress_json) if args.progress_json else out_dir / "train-progress.json"

    max_len = int(cfg_in.get("max_len", MAX_LEN))
    head_max_len = int(cfg_in.get("head_max_len", HEAD_MAX_LEN))
    epochs = int(cfg_in.get("epochs", 2))
    seed = int(cfg_in.get("seed", SEED))
    if max_len != MAX_LEN or head_max_len != HEAD_MAX_LEN:
        raise RuntimeError("locked MAX_LEN/HEAD_MAX_LEN violated: %r/%r" % (max_len, head_max_len))
    if epochs != 2 or seed != SEED:
        raise RuntimeError("locked epochs/seed violated: %r/%r" % (epochs, seed))
    max_seconds = float(args.max_seconds if args.max_seconds is not None
                        else cfg_in.get("max_seconds", 39600))
    t_all = time.time()
    progress = {"complete": False, "failed": False, "stage": "startup",
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "deadline_seconds": max_seconds}
    gate = _gpu_worker_gate("ft")
    rank = gate["rank"]
    world = gate["world_size"]
    local_rank = gate["local_rank"]
    device = gate["device"]
    device_name = gate["device_name"]
    if rank == 0:
        _ft_progress(progress_path, progress)
    print("ft rank %d/%d cuda:%d (%s) | device_count=%d | total_mem=%.1fGB"
          % (rank, world, local_rank, device_name, gate["device_count"],
             torch.cuda.get_device_properties(local_rank).total_memory / 1e9), flush=True)

    try:
        # Top-level seed before model load (matches notebook 02)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model, tok, cfg0, minfo = load_laya_native(args.init_ckpt, validate=True)
        model.to(device)
        model.train()

        # Gradient checkpointing: notebook-02 inner setter if exposed, else native
        # Laya/transformers encoder.gradient_checkpointing_enable(...) (laya.train uses it).
        enc = getattr(model, "encoder", None)
        inner = getattr(enc, "encoder", None)
        gc_method = None
        gc_enabled = False
        gc_note = None
        if inner is not None and hasattr(inner, "set_gradient_checkpointing"):
            try:
                inner.set_gradient_checkpointing(True)
                flag = getattr(inner, "gradient_checkpointing", True)
                if flag is False:
                    raise RuntimeError("set_gradient_checkpointing(True) did not set flag")
                gc_enabled = True
                gc_method = "inner.set_gradient_checkpointing(True)"
            except Exception as e:
                raise RuntimeError("gradient checkpointing setup failed: %s: %s"
                                   % (type(e).__name__, e)) from e
        elif enc is not None and hasattr(enc, "gradient_checkpointing_enable"):
            try:
                enc.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
                gc_enabled = True
                gc_method = "encoder.gradient_checkpointing_enable(use_reentrant=False)"
            except Exception as e:
                raise RuntimeError("gradient checkpointing setup failed: %s: %s"
                                   % (type(e).__name__, e)) from e
        else:
            gc_note = ("encoder exposes neither inner.set_gradient_checkpointing nor "
                       "encoder.gradient_checkpointing_enable; recorded; rely on micro fallback")
            if rank == 0:
                print("WARN:", gc_note, flush=True)
        try:
            model.head_checkpointing = True
        except Exception as e:
            raise RuntimeError("head_checkpointing setup failed: %s: %s" % (type(e).__name__, e)) from e
        head_cp = bool(getattr(model, "head_checkpointing", False))
        if not head_cp:
            raise RuntimeError("head_checkpointing did not stick")
        gc_info = {
            "inner_available": bool(inner is not None and hasattr(inner, "set_gradient_checkpointing")),
            "encoder_enable_available": bool(enc is not None and hasattr(enc, "gradient_checkpointing_enable")),
            "enabled": bool(gc_enabled), "method": gc_method,
            "inner_note": gc_note, "head_checkpointing": bool(head_cp),
            "inner_flag": getattr(inner, "gradient_checkpointing", None) if inner is not None else None,
            "encoder_flag": getattr(enc, "is_gradient_checkpointing",
                                    getattr(enc, "gradient_checkpointing", None)) if enc is not None else None,
        }
        if rank == 0:
            print("gradient checkpointing:", gc_info, flush=True)

        ddp_model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)
        payload = torch.load(args.items, map_location="cpu", weights_only=False)
        all_items = payload["train"]
        n_trim = (len(all_items) // world) * world
        if n_trim <= 0:
            raise RuntimeError("empty train items: %d" % len(all_items))
        if n_trim != TRAIN_TRIM_N or len(all_items) != N_TRAIN_FULL:
            raise RuntimeError("train items count mismatch: all=%d trim=%d (expected 213777/213776)"
                               % (len(all_items), n_trim))
        items = all_items[:n_trim]
        dropped = len(all_items) - n_trim
        dropped_tail_id = str(all_items[TRAIN_TRIM_N]["id"])
        my_len = n_trim // world

        def epoch_order(ep):
            order = list(range(len(items)))
            random.Random(seed + ep).shuffle(order)
            return order[rank::world]

        # Probe candidates (configured micro/accum first, then memory fallbacks)
        cfg_micro = int(cfg_in.get("micro_batch", 8))
        cfg_accum = int(cfg_in.get("grad_accum", 4))
        candidates = []
        for m, a in [(cfg_micro, cfg_accum)] + list(MICRO_FALLBACKS):
            if (m, a) not in candidates:
                candidates.append((m, a))
        probe_order0 = epoch_order(0)
        attempts = []
        chosen = None
        smoke_local = None
        for micro, accum in candidates:
            if micro * world * accum != EFFECTIVE_BATCH:
                raise RuntimeError("candidate micro %d world %d accum %d != effective batch 64"
                                   % (micro, world, accum))
            # Candidate memory probe on unwrapped model avoids DDP collective deadlock
            # if one rank OOMs before backward; DDP smoke is run after choosing micro.
            local = _run_smoke_probe(model, model, tok, items, probe_order0, device,
                                     micro, max_len, head_max_len, rank, world)
            gathered = [None] * world
            dist.all_gather_object(gathered, local)
            ooms = [bool(g.get("oom")) for g in gathered]
            errs = [g.get("error") for g in gathered if g.get("error") and not g.get("oom")]
            attempts.append({"micro": micro, "accum": accum,
                             "ooms": ooms,
                             "errors": errs,
                             "losses": [g.get("loss") for g in gathered],
                             "gmin": [g.get("gnorm") for g in gathered]})
            if any(ooms):
                if rank == 0:
                    print("smoke micro=%d OOM ranks=%r -> trying next fallback" % (micro, ooms), flush=True)
                continue
            if errs:
                raise RuntimeError("smoke fwd+bwd failed (non-OOM) micro=%d: %r" % (micro, errs))
            if not all(bool(g.get("valid")) for g in gathered):
                raise RuntimeError("smoke validation failed micro=%d: %r" % (micro, gathered))
            chosen = (micro, accum)
            smoke_local = gathered
            break
        if chosen is None:
            raise RuntimeError("smoke failed at all micro candidates (OOM); memory insufficient: %r"
                               % (attempts,))
        micro_batch, grad_accum = chosen
        # DDP smoke forward+backward on real first micro batch at chosen micro
        ddp_local = _run_smoke_probe(ddp_model, model, tok, items, probe_order0, device,
                                     micro_batch, max_len, head_max_len, rank, world)
        ddp_all = [None] * world
        dist.all_gather_object(ddp_all, ddp_local)
        if any(bool(g.get("oom")) for g in ddp_all):
            raise RuntimeError("DDP smoke OOM at chosen micro=%d (plain probe passed): %r"
                               % (micro_batch, ddp_all))
        if any(g.get("error") or not g.get("valid") for g in ddp_all):
            raise RuntimeError("DDP smoke failed at micro=%d: %r" % (micro_batch, ddp_all))
        smoke_local = ddp_all
        fallback_used = bool((micro_batch, grad_accum) != (cfg_micro, cfg_accum))
        fallback_reason = None
        if fallback_used:
            oom_attempts = [a for a in attempts if any(a["ooms"])]
            fallback_reason = ("T4 memory OOM at micro=%d (ooms=%r); fallback micro=%d accum=%d "
                               "keeping effective batch 64 (world 2)"
                               % (cfg_micro, [a["ooms"] for a in oom_attempts],
                                  micro_batch, grad_accum))
            if rank == 0:
                print("MICRO FALLBACK:", fallback_reason, flush=True)
        # Allreduce bad flag smoke gate (must be 0 on all ranks)
        bad = torch.tensor([0], device=device, dtype=torch.int64)
        dist.all_reduce(bad, op=dist.ReduceOp.SUM)
        if int(bad.item()) != 0:
            raise RuntimeError("smoke allreduce bad flag != 0: %d" % int(bad.item()))
        smoke_loss = float(np.mean([float(g["loss"]) for g in smoke_local]))
        smoke_gnorm = float(np.mean([float(g["gnorm"]) for g in smoke_local]))
        smoke_enc_n = int(smoke_local[0]["nenc"])
        smoke_head_n = int(smoke_local[0]["nhead"])
        if rank == 0:
            print("smoke fwd+bwd DDP OK | micro %d accum %d | loss %.4f | enc gnorm %.4f | %d enc grads | %d head grads | %d GPU"
                  % (micro_batch, grad_accum, smoke_loss, smoke_gnorm,
                     smoke_enc_n, smoke_head_n, world), flush=True)
            print("smoke per-rank losses=%r gnorm=%r"
                  % ([g["loss"] for g in smoke_local], [g["gnorm"] for g in smoke_local]), flush=True)

        steps_per_epoch = int(math.ceil(my_len / micro_batch))
        updates_per_epoch = int(math.ceil(steps_per_epoch / grad_accum))
        total_updates = updates_per_epoch * epochs
        if total_updates != 6682:
            raise RuntimeError("unexpected total_updates=%d (expected 6682 with locked recipe)"
                               % total_updates)
        cfg = dict(cfg_in)
        cfg.update({
            "encoder": MODEL_ID,
            "encoder_revisi": MODEL_REV,
            "head_layers": int(cfg0.get("head_layers", cfg_in.get("head_layers", 2))),
            "data_scope": "full_train_pool_213777",
            "train_rows_expected": N_TRAIN_FULL,
            "max_len": max_len,
            "head_max_len": head_max_len,
            "epochs": epochs,
            "micro_batch": int(micro_batch),
            "grad_accum": int(grad_accum),
            "world_size": int(world),
            "effective_batch": int(micro_batch * world * grad_accum),
            "effective_batch_formula": "micro_batch %d/GPU x world_size %d x grad_accum %d"
                                       % (micro_batch, world, grad_accum),
            "micro_fallback_used": fallback_used,
            "micro_fallback_reason": fallback_reason,
            "micro_probe_attempts": attempts,
            "encoder_lr": float(cfg_in.get("encoder_lr", 2.5e-5)),
            "head_lr": float(cfg_in.get("head_lr", 1e-4)),
            "min_lr": float(cfg_in.get("min_lr", 1e-6)),
            "weight_decay": float(cfg_in.get("weight_decay", 0.01)),
            "grad_clip": float(cfg_in.get("grad_clip", 1.0)),
            "seed": seed,
            "amp": True,
            "loss": "soft_ce",
            "shuffle_options": [],
            "optimizer": "AdamW",
            "scheduler": {
                "name": "CosineAnnealingLR",
                "warmup": False,
                "T_max": int(total_updates),
                "eta_min": float(cfg_in.get("min_lr", 1e-6)),
                "step": "scheduler.step() after each optimizer update",
                "oracle_amendment": "2026-12-28 pre-run Oracle decision: no-warmup cosine "
                                    "matches arm2-FT notebook 02; docs/06 §4 literal 'warmup 3%' amended",
            },
            "gradient_checkpointing": gc_info,
            "option_layout": "sequential",
            "parallel": "DDP torchrun 2 GPU; find_unused_parameters=True",
            "find_unused_parameters": True,
            "n_per_rank": int(my_len),
            "dropped_tail": int(dropped),
            "dropped_tail_id": dropped_tail_id,
            "steps_per_epoch_per_rank": steps_per_epoch,
            "updates_per_epoch": updates_per_epoch,
            "total_updates": total_updates,
            "deadline_seconds": max_seconds,
            "shuffle": "random.Random(seed + ep).shuffle(range(213776)) then order[rank::2]",
        })
        if cfg["effective_batch"] != EFFECTIVE_BATCH:
            raise RuntimeError("effective batch != 64")
        for key, want in (("encoder_lr", 2.5e-5), ("head_lr", 1e-4), ("min_lr", 1e-6),
                          ("weight_decay", 0.01), ("grad_clip", 1.0)):
            if abs(float(cfg[key]) - want) > 1e-12:
                raise RuntimeError("locked hyperparam %s=%r != %r" % (key, cfg[key], want))
        if rank == 0:
            write_json(out_dir / "train-config.json", cfg)
            progress.update({"stage": "train", "config": cfg,
                             "complete": False, "failed": False})
            _ft_progress(progress_path, progress)

        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(local_rank)

        # Per-rank seeding before training loop (matches notebook 02)
        torch.manual_seed(seed + 1000 + rank)
        random.seed(seed + 1000 + rank)
        np.random.seed(seed + 1000 + rank)
        torch.cuda.manual_seed_all(seed + 1000 + rank)
        model.train()

        enc_params = [p for n, p in model.named_parameters()
                      if n.startswith("encoder.") and p.requires_grad]
        head_params = [p for n, p in model.named_parameters()
                       if not n.startswith("encoder.") and p.requires_grad]
        params = enc_params + head_params
        if not enc_params or not head_params:
            raise RuntimeError("empty parameter group: enc=%d head=%d" % (len(enc_params), len(head_params)))
        optimizer = torch.optim.AdamW([
            {"params": enc_params, "lr": float(cfg["encoder_lr"])},
            {"params": head_params, "lr": float(cfg["head_lr"])},
        ], weight_decay=float(cfg["weight_decay"]))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, int(total_updates)), eta_min=float(cfg["min_lr"]))
        scaler = torch.amp.GradScaler("cuda")
        if rank == 0:
            print("optimizer budget: %d train items (%d/rank, drop %d id=%s) | effective batch %d "
                  "(micro %d/GPU x world %d x accum %d) | %d step/rank/epoch | %d update/epoch | %d epoch | %d updates | deadline %.0fs"
                  % (len(items), my_len, dropped, dropped_tail_id, cfg["effective_batch"],
                     micro_batch, world, grad_accum, steps_per_epoch, updates_per_epoch,
                     epochs, total_updates, max_seconds), flush=True)
            print("scheduler: CosineAnnealingLR(T_max=%d, eta_min=%g) step per update, NO warmup"
                  % (total_updates, float(cfg["min_lr"])), flush=True)

        history = []
        lr_first_update = None
        lr_last_update = None
        n_updates_done = 0
        t_train_start = time.time()
        for ep in range(epochs):
            if time.time() - t_all > max_seconds:
                raise RuntimeError("internal deadline exceeded before epoch %d (elapsed %.1fs > %.0fs)"
                                   % (ep + 1, time.time() - t_all, max_seconds))
            my_idxs = epoch_order(ep)
            optimizer.zero_grad(set_to_none=True)
            ep_loss_sum = 0.0
            n_steps = 0
            t_ep = time.time()
            for start in range(0, len(my_idxs), micro_batch):
                if time.time() - t_all > max_seconds:
                    raise RuntimeError("internal deadline exceeded epoch %d step %d/%d (elapsed %.1fs > %.0fs); incomplete"
                                       % (ep + 1, n_steps, steps_per_epoch, time.time() - t_all, max_seconds))
                idxs = my_idxs[start:start + micro_batch]
                batch = _to_device(_encode_batch(tok, items, idxs, max_len, head_max_len), device)
                will_update = ((n_steps + 1) % grad_accum == 0
                               or start + micro_batch >= len(my_idxs))
                window_start = (n_steps // grad_accum) * grad_accum
                window_size = min(grad_accum, steps_per_epoch - window_start)
                sync_ctx = (contextlib.nullcontext() if will_update else ddp_model.no_sync())
                with sync_ctx:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        logits, _ = ddp_model(batch["input_ids"], batch["attention_mask"],
                                              batch["marker_pos"], batch["marker_mask"], batch["qtype"])
                    logits = logits.float()
                    loss = soft_ce_loss(logits, batch["target"].float(), batch["marker_mask"])
                    if not torch.isfinite(loss):
                        raise RuntimeError("non-finite loss epoch %d step %d rank %d"
                                           % (ep + 1, n_steps + 1, rank))
                    scaler.scale(loss / window_size).backward()
                n_steps += 1
                ep_loss_sum += float(loss.detach().item())
                if will_update:
                    if n_updates_done == 0:
                        lr_first_update = [float(pg["lr"]) for pg in optimizer.param_groups]
                    if n_updates_done == total_updates - 1:
                        lr_last_update = [float(pg["lr"]) for pg in optimizer.param_groups]
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, float(cfg["grad_clip"]))
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    n_updates_done += 1
                if rank == 0 and (n_steps % 300 == 0 or n_steps == steps_per_epoch):
                    el = time.time() - t_ep
                    rate = n_steps * micro_batch * world / max(el, 1e-6)
                    print("epoch %d/%d step %d/%d loss %.4f lr %.2e %.1f samples/s global (%.1fm, elapsed %.0fs)"
                          % (ep + 1, epochs, n_steps, steps_per_epoch, float(loss.detach().item()),
                             float(optimizer.param_groups[0]["lr"]), rate, el / 60.0,
                             time.time() - t_all), flush=True)
                    progress.update({"stage": "train", "epoch": ep + 1, "step": n_steps,
                                     "steps_per_epoch": steps_per_epoch,
                                     "global_step": (ep * steps_per_epoch + n_steps),
                                     "total_steps": steps_per_epoch * epochs,
                                     "loss": float(loss.detach().item()),
                                     "elapsed_seconds": round(time.time() - t_all, 1),
                                     "micro_batch": micro_batch, "grad_accum": grad_accum,
                                     "complete": False, "failed": False})
                    _ft_progress(progress_path, progress)
            loss_t = torch.tensor(ep_loss_sum, device=device, dtype=torch.float64)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            mean_loss = float(loss_t.item() / max(1, n_steps * world))
            rec = {"epoch": ep + 1, "mean_loss": round(mean_loss, 4),
                   "seconds": round(time.time() - t_ep, 1), "steps": int(n_steps),
                   "updates": int(updates_per_epoch), "world_size": int(world),
                   "micro_batch": int(micro_batch), "grad_accum": int(grad_accum)}
            history.append(rec)
            model.eval()
            dist.barrier()
            # Save ONLY final checkpoint (no epoch-1 checkpoint in normal run)
            is_last = (ep == epochs - 1)
            rec["ckpt"] = final_dir.name if is_last else None
            if rank == 0:
                if is_last:
                    # Preserve base config keys (esp. act_costs) so load_checkpoint
                    # rebuilds the same 2-logit act_head; training: holds run hyperparams.
                    cfg_ckpt = dict(cfg0)
                    cfg_ckpt.update({
                        "encoder": MODEL_ID,
                        "encoder_revisi": MODEL_REV,
                        "head_layers": int(cfg["head_layers"]),
                        "max_len": max_len,
                        "head_max_len": head_max_len,
                        "option_layout": "sequential",
                        "fine_tuned": True,
                        "temperature": [1.0, 1.0, 1.0],
                        "training": dict(cfg, history=history, epoch_selesai=ep + 1),
                    })
                    if final_dir.exists():
                        shutil.rmtree(final_dir)
                    laya_save_checkpoint(model, tok, cfg_ckpt, str(final_dir))
                    for req in ("model.safetensors", "rl_agent_config.json",
                                "tokenizer/tokenizer_config.json"):
                        if not (final_dir / req).exists():
                            raise RuntimeError("saved checkpoint missing %s in %s" % (req, final_dir))
                hist_payload = {
                    "config": cfg, "history": history,
                    "elapsed_seconds": round(time.time() - t_all, 1),
                    "ddp": {"world_size": int(world), "dropped_tail": int(dropped),
                            "dropped_tail_id": dropped_tail_id,
                            "n_per_rank": int(my_len), "smoke_ok": True,
                            "smoke_loss": smoke_loss,
                            "smoke_encoder_grad_norm": smoke_gnorm,
                            "smoke_per_rank": smoke_local},
                    "complete": bool(is_last),
                }
                write_json(out_dir / "training-history.json", hist_payload)
                print("epoch %d/%d selesai | mean loss %.4f | %.1fs | ckpt %s"
                      % (ep + 1, epochs, mean_loss, rec["seconds"], rec["ckpt"]), flush=True)
                progress.update({"stage": "train" if not is_last else "epoch_done",
                                 "epoch": ep + 1, "elapsed_seconds": round(time.time() - t_all, 1),
                                 "history": history, "complete": False, "failed": False})
                _ft_progress(progress_path, progress)
            dist.barrier()
            model.train()

        if n_updates_done != total_updates:
            raise RuntimeError("updates done %d != total_updates %d" % (n_updates_done, total_updates))
        elapsed = time.time() - t_all
        lr_final = [float(pg["lr"]) for pg in optimizer.param_groups]
        dev_entry = {
            "rank": int(rank), "local_rank": int(local_rank),
            "device_index": int(gate["device_index"]),
            "device_name": device_name,
            "device_count": int(gate["device_count"]),
            "world_size": int(world),
            "total_memory_mb": round(torch.cuda.get_device_properties(local_rank).total_memory / 1e6, 1),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(local_rank) / 1e6, 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved(local_rank) / 1e6, 1),
        }
        all_dev = [None] * world
        dist.all_gather_object(all_dev, dev_entry)
        all_dev = sorted(all_dev, key=lambda x: x["rank"])
        if rank == 0:
            result = {
                "complete": True,
                "world_size": int(world),
                "device_count": int(gate["device_count"]),
                "device_names": [x["device_name"] for x in all_dev],
                "rank_devices": all_dev,
                "n_train_items": int(len(all_items)),
                "n_trim": int(n_trim),
                "dropped": int(dropped),
                "dropped_tail_id": dropped_tail_id,
                "n_per_rank": int(my_len),
                "steps_per_epoch": int(steps_per_epoch),
                "updates_per_epoch": int(updates_per_epoch),
                "total_updates": int(total_updates),
                "updates_done": int(n_updates_done),
                "epochs_completed": int(len(history)),
                "smoke_ok": True,
                "smoke_loss": smoke_loss,
                "smoke_encoder_grad_norm": smoke_gnorm,
                "smoke_encoder_grad_count": smoke_enc_n,
                "smoke_head_grad_count": smoke_head_n,
                "smoke_per_rank": smoke_local,
                "smoke_allreduce_bad": 0,
                "micro_batch": int(micro_batch),
                "grad_accum": int(grad_accum),
                "micro_fallback_used": bool(fallback_used),
                "micro_fallback_reason": fallback_reason,
                "scheduler": cfg["scheduler"],
                "lr_first_update": lr_first_update,
                "lr_last_update": lr_last_update,
                "lr_final_after_last_step": lr_final,
                "gradient_checkpointing": gc_info,
                "config": cfg,
                "history": history,
                "elapsed_seconds": round(elapsed, 1),
                "elapsed_detik": round(elapsed, 1),
                "deadline_seconds": max_seconds,
                "final_dir": str(final_dir),
                "epoch1_checkpoint_saved": False,
                "model_info": minfo,
                "packages": package_versions(),
                "torchrun": "torchrun --standalone --nproc_per_node=2",
                "fail_loud_no_1gpu_fallback": True,
            }
            write_json(result_path, result)
            write_json(out_dir / "train-result.json", result)
            progress.update({"complete": True, "failed": False, "stage": "done",
                             "elapsed_seconds": round(elapsed, 1),
                             "result": str(result_path)})
            _ft_progress(progress_path, progress)
            print("training DDP complete total %.1fs | final: %s" % (elapsed, final_dir), flush=True)
        dist.barrier()
    except Exception as e:
        if rank == 0:
            progress.update({"complete": False, "failed": True,
                             "error": "%s: %s" % (type(e).__name__, str(e)),
                             "elapsed_seconds": round(time.time() - t_all, 1)})
            _ft_progress(progress_path, progress)
            try:
                write_json(out_dir / "train-failure.json", {
                    "complete": False, "failed": True,
                    "error": "%s: %s" % (type(e).__name__, str(e)),
                    "elapsed_seconds": round(time.time() - t_all, 1),
                })
            except Exception:
                pass
            print("TRAINING FAILED:", type(e).__name__, e, flush=True)
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError("ft DDP failed: %s: %s" % (type(e).__name__, e)) from e
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Analyze: pre-registered DecisionBank statistics (CPU, pure numpy)
# ---------------------------------------------------------------------------

def _write_csv(path, rows, cols):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _pred_rows_path(out_dir, split):
    out_dir = Path(out_dir)
    for nm in (f"pred_rows_{split}.jsonl.gz", f"pred_rows_{split}.csv.gz"):
        p = out_dir / nm
        if p.exists():
            return p
    return None


def _load_pred_rows(out_dir, split):
    out_dir = Path(out_dir)
    p = _pred_rows_path(out_dir, split)
    if p is None:
        raise RuntimeError("pred rows missing: %s" % (out_dir / f"pred_rows_{split}.jsonl.gz"))
    if p.name.endswith(".jsonl.gz") or p.name.endswith(".jsonl"):
        rows = read_jsonl_gz(p)
    else:
        _op = gzip.open if is_gzip_file(p) else open
        with _op(p, "rt", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return rows


def _load_arm2_dev_file(path):
    """Load arm2 per-row dev correctness.

    Accepted formats (documented in analyze summary):
      - JSONL / JSONL.GZ with each row containing ``id`` and ``correct`` or
        ``correct_after_raw``;
      - CSV / CSV.GZ with header row containing ``id`` and either correctness column.
    Duplicate ids are rejected loudly.
    """
    if path is None:
        return None
    path = Path(path)
    if not path.exists():
        return None
    if path.suffix == ".jsonl" or path.name.endswith(".jsonl.gz"):
        rows = read_jsonl_gz(path)
    else:
        _f = gzip.open(path, "rt", encoding="utf-8-sig") if is_gzip_file(path) else open(path, "rt", encoding="utf-8-sig")
        with _f:
            rows = list(csv.DictReader(_f))
    out = {}
    for i, r in enumerate(rows):
        if "id" not in r:
            raise RuntimeError("arm2 dev file row %d missing id" % i)
        rid = str(r["id"])
        if rid in out:
            raise RuntimeError("arm2 dev file duplicate id: %r (row %d)" % (rid, i))
        if "correct" in r:
            ok = parse_bool(r["correct"], "correct")
        elif "correct_after_raw" in r:
            ok = parse_bool(r["correct_after_raw"], "correct_after_raw")
        else:
            raise RuntimeError("arm2 dev file missing correct field")
        out[rid] = ok
    return out


def _slice_defs_test(records):
    defs = [("overall", "all", list(range(len(records))))]
    for qt in QTYPE_ORDER:
        idx = [i for i, r in enumerate(records) if r["qtype"] == qt]
        if idx:
            defs.append(("qtype", qt, idx))
    for fam in sorted(TEST_FAMS):
        idx = [i for i, r in enumerate(records) if r["family"] == fam]
        if idx:
            defs.append(("family", fam, idx))
    return defs


def _slice_defs_dev(records):
    defs = [("overall", "all", list(range(len(records))))]
    for qt in QTYPE_ORDER:
        idx = [i for i, r in enumerate(records) if r["qtype"] == qt]
        if idx:
            defs.append(("qtype", qt, idx))
    for fam in sorted(DEV_FAMS):
        idx = [i for i, r in enumerate(records) if r["family"] == fam]
        if idx:
            defs.append(("family", fam, idx))
    return defs


# Analyze-only schema/validation helpers (CPU, no GPU-path behavior).
CORE_KEY_FIELDS = ("id", "family", "part", "qtype", "k", "gold_label", "soft_target")
PRED_ROW_REQUIRED_FIELDS = ("id", "family", "part", "qtype", "k", "gold_label",
                            "soft_target", "correct", "truncated")
PRED_ROW_OPTIONAL_FIELDS = ("group_id", "label", "gold_internal", "state_tokens", "state_room",
                            "pred", "p_gold", "conf", "loss", "probs",
                            "row_index", "split", "arm2_state_tokens",
                            "arm2_truncated")
PRED_ROW_KNOWN_FIELDS = frozenset(PRED_ROW_REQUIRED_FIELDS + PRED_ROW_OPTIONAL_FIELDS)
CLUSTER_MISSING_TOKENS = frozenset(("", "na", "n/a", "nan", "none", "null"))


def _normalize_cluster_value(value):
    if value is None:
        return None
    s = str(value).strip()
    if s.lower() in CLUSTER_MISSING_TOKENS:
        return None
    return s


def _expect_exact_rows(rows, expected, label):
    if len(rows) != int(expected):
        raise RuntimeError("%s rows %d != expected %d" % (label, len(rows), int(expected)))


def _validate_unique_ids(rows, label):
    ids = []
    seen = set()
    dup = []
    for i, rec in enumerate(rows):
        if not isinstance(rec, dict) or "id" not in rec:
            raise RuntimeError("%s row %d missing id" % (label, i))
        rid = str(rec["id"])
        if rid == "":
            raise RuntimeError("%s row %d has empty id" % (label, i))
        if rid in seen:
            dup.append(rid)
        seen.add(rid)
        ids.append(rid)
    if dup:
        raise RuntimeError("%s duplicate ids: count=%d examples=%r" % (label, len(dup), dup[:10]))
    return ids


def _validate_pred_rows_schema(rows, label):
    if not rows:
        raise RuntimeError("%s pred rows empty" % label)
    colset = None
    for i, rec in enumerate(rows):
        if not isinstance(rec, dict):
            raise RuntimeError("%s row %d is not an object" % (label, i))
        keys = set(rec.keys())
        if colset is None:
            colset = keys
        elif keys != colset:
            raise RuntimeError("%s schema column set inconsistent at row %d: missing=%r extra=%r"
                               % (label, i, sorted(colset - keys), sorted(keys - colset)))
    missing = [f for f in PRED_ROW_REQUIRED_FIELDS if f not in colset]
    unknown = sorted(colset - PRED_ROW_KNOWN_FIELDS)
    if missing:
        raise RuntimeError("%s schema missing required columns: %r" % (label, missing))
    if unknown:
        raise RuntimeError("%s schema has unknown columns: %r" % (label, unknown))
    for i, rec in enumerate(rows):
        if not isinstance(rec.get("id"), str) or not rec["id"].strip():
            raise RuntimeError("%s row %d id must be non-empty string" % (label, i))
        for f in ("family", "part", "qtype"):
            if not isinstance(rec.get(f), str) or not rec[f].strip():
                raise RuntimeError("%s row %d field %s must be non-empty string" % (label, i, f))
        if rec["qtype"] not in QTYPE_ORDER:
            raise RuntimeError("%s row %d invalid qtype=%r" % (label, i, rec["qtype"]))
        for f in ("k", "gold_label"):
            try:
                v = int(rec[f])
            except Exception:
                raise RuntimeError("%s row %d field %s must be int-like: %r" % (label, i, f, rec[f]))
            if isinstance(rec[f], bool):
                raise RuntimeError("%s row %d field %s must not be bool" % (label, i, f))
            if v < 0:
                raise RuntimeError("%s row %d field %s negative" % (label, i, f))
        for f in ("soft_target", "correct", "truncated"):
            parse_bool(rec[f], "%s.%s" % (label, f))
        if "label" in rec:
            try:
                int(rec["label"])
            except Exception:
                raise RuntimeError("%s row %d field label must be int-like: %r" % (label, i, rec["label"]))
    return sorted(colset)


def _validate_ref_rows(ref_rows, label="ref test"):
    ids = _validate_unique_ids(ref_rows, label)
    _expect_exact_rows(ref_rows, EXPECTED_SPLIT_TOTAL["test"], label)
    if not ref_rows:
        raise RuntimeError("%s empty" % label)
    first = ref_rows[0]
    missing_align = [c for c in ALIGN_COLS if c not in first]
    if missing_align:
        raise RuntimeError("%s missing alignment columns: %r" % (label, missing_align))
    if "correct_after_raw" not in first:
        raise RuntimeError("%s lacks correct_after_raw column" % label)
    return ids


def _compare_row_keys(rows_a, rows_b, label_a, label_b, fields=CORE_KEY_FIELDS):
    if len(rows_a) != len(rows_b):
        raise RuntimeError("%s rows %d != %s rows %d" % (label_a, len(rows_a), label_b, len(rows_b)))
    ids_a = [str(r["id"]) for r in rows_a]
    ids_b = [str(r["id"]) for r in rows_b]
    if set(ids_a) != set(ids_b):
        only_a = sorted(set(ids_a) - set(ids_b))
        only_b = sorted(set(ids_b) - set(ids_a))
        raise RuntimeError("%s vs %s id-set mismatch: only_%s=%r only_%s=%r"
                           % (label_a, label_b, label_a, only_a[:10], label_b, only_b[:10]))
    for i, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        if str(ra["id"]) != str(rb["id"]):
            raise RuntimeError("%s vs %s row-order id mismatch at row %d: %r vs %r"
                               % (label_a, label_b, i, ra["id"], rb["id"]))
        for f in fields:
            if f == "id":
                continue
            if f in ("k", "gold_label"):
                va, vb = int(ra[f]), int(rb[f])
            elif f == "soft_target":
                va = parse_bool(ra[f], "%s.%s" % (label_a, f))
                vb = parse_bool(rb[f], "%s.%s" % (label_b, f))
            else:
                va, vb = str(ra[f]), str(rb[f])
            if va != vb:
                raise RuntimeError("%s vs %s field mismatch at row %d field=%s: %r vs %r"
                                   % (label_a, label_b, i, f, ra[f], rb[f]))
    return True


def _manifest_failure_markers(doc):
    problems = []
    if doc.get("gagal") not in (None, {}, [], ""):
        problems.append("gagal=%r" % (doc.get("gagal"),))
    if doc.get("failure") is not None:
        problems.append("failure=%r" % (doc.get("failure"),))
    if doc.get("error") not in (None, "", [], {}):
        problems.append("error=%r" % (doc.get("error"),))
    if doc.get("failed") is True:
        problems.append("failed=true")
    if doc.get("partial") is True:
        problems.append("partial=true")
    if doc.get("complete") is False:
        problems.append("complete=false")
    if isinstance(doc.get("failed_stage"), str) and doc.get("failed_stage").strip():
        problems.append("failed_stage=%r" % (doc.get("failed_stage"),))
    return problems


def _validate_manifest_completion(path, label, allow_unverified, expected_run=None):
    path = Path(path)
    entry = {
        "label": label, "path": str(path), "present": path.exists(),
        "verified": False, "completion_ok": False, "status": None,
        "complete": None, "run": None, "problems": [],
        "allow_unverified": bool(allow_unverified),
    }
    doc = None
    if not path.exists():
        entry["problems"].append("manifest.json missing")
    else:
        try:
            doc = read_json(path)
        except Exception as e:
            entry["problems"].append("manifest unreadable: %s" % e)
    if doc is not None and not isinstance(doc, dict):
        entry["problems"].append("manifest root not object")
        doc = None
    if doc is not None:
        status = doc.get("status")
        complete = doc.get("complete")
        entry["status"] = status
        entry["complete"] = complete
        entry["run"] = doc.get("run")
        problems = entry["problems"]
        if label == "A2":
            if status is None:
                problems.append("status missing (A2 requires status=COMPLETE)")
            elif str(status).upper() != "COMPLETE":
                problems.append("status=%r (A2 requires COMPLETE)" % (status,))
            if complete is not True:
                problems.append("complete=%r (A2 requires complete=true)" % (complete,))
        else:
            if status is not None and str(status).upper() not in ("COMPLETE", "COMPLETED", "SUCCESS"):
                problems.append("status=%r (A1 requires COMPLETE if present)" % (status,))
            if "complete" in doc and complete is not True:
                problems.append("complete=%r (A1 requires complete=true if present)" % (complete,))
            if status is None and "complete" not in doc:
                if not doc.get("run"):
                    problems.append("no status/complete marker and run missing")
                if doc.get("alignment_status") not in (None, "PASS"):
                    problems.append("alignment_status=%r" % (doc.get("alignment_status"),))
        problems.extend(_manifest_failure_markers(doc))
        if expected_run and doc.get("run") not in (None, expected_run):
            problems.append("run=%r != expected %r" % (doc.get("run"), expected_run))
    if entry["problems"]:
        if not allow_unverified:
            raise RuntimeError("%s manifest not verified complete at %s: %s"
                               % (label, path, "; ".join(entry["problems"])))
        entry["waived_with_allow_unverified"] = True
    else:
        entry["verified"] = True
        entry["completion_ok"] = True
    return doc, entry


def _apply_family_multiplicity(rows, pkey, groups=("qtype", "family")):
    """BH + Holm separately within each secondary slice group; overall stays raw."""
    for grp in groups:
        idxs = [i for i, r in enumerate(rows) if r.get("slice_group") == grp]
        if not idxs:
            continue
        if any(rows[i].get(pkey) is None for i in idxs):
            for i in idxs:
                rows[i].update({"family_size": len(idxs), "q_bh": None,
                                "p_holm": None, "sig_bh_0_05": None,
                                "sig_holm_0_05": None})
            continue
        pvals = [float(rows[i][pkey]) for i in idxs]
        qbh = bh_adjust(pvals)
        pholm = holm_adjust(pvals)
        for i, qb, ph in zip(idxs, qbh, pholm):
            row = rows[i]
            row["family_size"] = len(idxs)
            row["q_bh"] = float(qb)
            row["p_holm"] = float(ph)
            row["sig_bh_0_05"] = bool(qb < 0.05)
            row["sig_holm_0_05"] = bool(ph < 0.05)
    for row in rows:
        if row.get("slice_group") not in groups:
            row["family_size"] = None
            row["q_bh"] = None
            row["p_holm"] = None
            row["sig_bh_0_05"] = None
            row["sig_holm_0_05"] = None
    return rows


def _safe_dist_version(name):
    try:
        from importlib import metadata as importlib_metadata
        return importlib_metadata.version(name)
    except Exception:
        return None


def _analyze_package_versions():
    names = ("numpy", "scipy", "pandas", "torch", "transformers", "laya",
             "safetensors", "huggingface_hub", "pyarrow", "scikit-learn")
    out = {name: _safe_dist_version(name) for name in names}
    out["python"] = sys.version.split()[0]
    return out


def _file_sha_or_none(path):
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    return sha256_file(p)


def _md_escape(value):
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value:
            return "nan"
        return format(value, ".8g")
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(_md_escape(row.get(h)) for h in headers) + " |")
    return "\n".join(lines)


def _render_decisionbank_summary_md(summary):
    L = []
    L.append("# DecisionBank Laya donor A1/A2 analysis summary")
    L.append("")
    prov = summary.get("provenance", {})
    L.append("- Dataset: `%s` @ `%s`" % (summary.get("dataset"), summary.get("revision")))
    L.append("- Generated by: `%s`" % summary.get("generated_by"))
    L.append("- Script sha256: `%s`" % prov.get("script", {}).get("sha256"))
    L.append("- A2 complete: `%s` | Claim allowed: `%s`"
             % (str(bool(summary.get("a2_complete"))).lower(),
                str(bool(summary.get("claim_allowed"))).lower()))
    L.append("- Seed: `%s` | N_BOOT: `%s` | N_PERM: `%s`"
             % (summary.get("seed_stat"), summary.get("n_boot"), summary.get("n_perm")))
    L.append("")
    L.append("## Primary endpoint (test, single comparison)")
    L.append("")
    prim = summary.get("primary_endpoint", {})
    L.append("Multiplicity: %s" % (prim.get("multiplicity") or "none"))
    L.append("")
    L.append(_md_table(["comparison", "n_test", "acc_a", "acc_b", "delta_pp",
                        "b_arm2_only", "c_laya_only", "p_exact", "ci_low_pp",
                        "ci_high_pp", "mcnemar"], [prim]))
    L.append("")
    for grp, title in (("qtype", "Secondary test — qtype family"),
                       ("family", "Secondary test — test-family family")):
        rows = [r for r in summary.get("secondary_test", {}).get("rows", [])
                if r.get("slice_group") == grp]
        fsize = rows[0].get("family_size") if rows else None
        L.append("## %s (family_size=%s)" % (title, _md_escape(fsize)))
        L.append("")
        L.append("BH `q_bh` and Holm `p_holm` computed within this family only; overall is outside multiplicity.")
        L.append("")
        L.append(_md_table(["slice", "n", "acc_arm2", "acc_laya", "delta_pp",
                            "b_arm2_only", "c_laya_only", "p_exact", "ci_low_pp",
                            "ci_high_pp", "family_size", "q_bh", "p_holm",
                            "sig_bh_0_05", "sig_holm_0_05"], rows))
        L.append("")
    if summary.get("secondary_test", {}).get("sensitivity_combined_10_only"):
        L.append("- Combined-10 BH/Holm is included in `analysis-summary.json` as sensitivity only; "
                 "it is NOT the pre-registered family-specific correction.")
        L.append("")
    L.append("## Dev replication")
    L.append("")
    dev = summary.get("dev_replication", {})
    L.append("- Status: `%s`" % dev.get("status"))
    if dev.get("status") == "computed":
        L.append("- Note: %s" % dev.get("note", "exact two-sided paired McNemar; BH/Holm split within qtype and dev-family families"))
        L.append("")
        L.append(_md_table(["slice_group", "slice", "n", "acc_arm2", "acc_laya",
                            "delta_pp", "b_arm2_only", "c_laya_only", "p_exact",
                            "ci_low_pp", "ci_high_pp", "family_size", "q_bh",
                            "p_holm"], dev.get("rows", [])))
    else:
        if dev.get("n") is not None:
            L.append("- Descriptive n: `%s` | acc_laya: `%s`"
                     % (dev.get("n"), _md_escape(dev.get("acc_laya"))))
        if dev.get("arm2_published_dev_raw") is not None:
            L.append("- Arm2 published dev raw scalar (descriptive, not paired): `%s`"
                     % json.dumps(dev.get("arm2_published_dev_raw"), sort_keys=True))
        L.append("- Note: %s" % dev.get("note"))
        L.append("- No dev p-values are emitted for this status.")
    L.append("")
    L.append("## Cluster sensitivity (sensitivity; not replacement for primary exact McNemar)")
    L.append("")
    cl = summary.get("cluster_sensitivity", {})
    L.append("- cluster_key_used: `%s` | fallback_used: `%s` | n_missing_group_id: `%s`"
             % (cl.get("cluster_key_used"), cl.get("fallback_used"), cl.get("n_missing_group_id")))
    L.append("- A2 rows carry group_id field: `%s` | ref rows carry group_id field: `%s`"
             % (cl.get("a2_has_group_id_field"), cl.get("ref_has_group_id_field")))
    L.append("- Normalization: %s" % cl.get("group_id_normalization"))
    if cl.get("fallback_used"):
        idxs = cl.get("missing_group_id_row_indices") or []
        preview = idxs[:20]
        L.append("- Fallback explicit: all rows use `family` cluster key because %s row(s) had "
                 "missing/normalized-empty group_id; affected row indices (first 20 of %s): %s"
                 % (cl.get("n_missing_group_id"), len(idxs), preview))
    L.append("- Method: %s" % cl.get("method"))
    L.append("- Multiplicity: %s" % cl.get("multiplicity"))
    L.append("")
    L.append(_md_table(["slice_group", "slice", "family_size", "n", "n_clusters",
                        "delta_pp", "ci_low_pp", "ci_high_pp", "p_perm", "p_method",
                        "q_bh", "p_holm"], cl.get("rows", [])))
    L.append("")
    L.append("## Truncation sensitivity")
    L.append("")
    tr = summary.get("truncation_sensitivity", {})
    L.append("- Status: `%s` | available: `%s`" % (tr.get("status"), tr.get("available")))
    if not tr.get("available"):
        L.append("- Unavailable reason: %s" % tr.get("unavailable_reason"))
        L.append("- Missing truncation is NOT treated as zero truncation.")
    else:
        L.append("- Complete-case definition: %s" % tr.get("complete_case_definition"))
        L.append("- Crosstab test: `%s`" % json.dumps(tr.get("crosstab_test"), sort_keys=True))
        L.append("")
        L.append(_md_table(["slice_group", "slice", "n_orig",
                            "n_excluded_trunc_either", "n_complete_case",
                            "arm2_trunc_pct", "laya_trunc_pct", "delta_pp_cc",
                            "p_exact_cc"], tr.get("rows", [])))
    L.append("")
    L.append("## A1 descriptive (zero-shot; descriptive only, no significance vs fine-tuned)")
    L.append("")
    a1 = summary.get("a1_descriptive", {})
    L.append("- Status: `%s`" % a1.get("status"))
    L.append("- Note: %s" % a1.get("note"))
    if a1.get("rows"):
        L.append("")
        L.append(_md_table(["split", "slice_group", "slice", "n", "acc_a1_zero_shot",
                            "acc_a2_laya_ft", "acc_arm2_ft",
                            "delta_laya_ft_minus_a1_pp",
                            "delta_arm2_ft_minus_a1_pp", "label"], a1.get("rows", [])))
    L.append("")
    a1_dev = a1.get("a1_dev") or {}
    L.append("- A1 dev status: `%s` | a1_dev_unavailable: `%s`"
             % (a1_dev.get("status"), summary.get("a1_dev_unavailable")))
    L.append("")
    L.append("## Validation status")
    L.append("")
    val = summary.get("validation", {})
    for label in ("a2_manifest", "a1_manifest"):
        ent = val.get(label, {})
        L.append("- %s: present=`%s` verified=`%s` status=`%s` complete=`%s` problems=%s"
                 % (label, ent.get("present"), ent.get("verified"), ent.get("status"),
                    ent.get("complete"), ent.get("problems")))
    L.append("- A2 test rows: `%s` | ref test rows: `%s` | a2 dev present: `%s`"
             % (val.get("a2_test", {}).get("rows"),
                val.get("ref_test", {}).get("rows"),
                val.get("a2_dev", {}).get("present")))
    L.append("- A1 test present: `%s` | A1 dev present: `%s`"
             % (val.get("a1_test", {}).get("present"),
                val.get("a1_dev", {}).get("present")))
    L.append("")
    L.append("## Caveats")
    L.append("")
    for c in summary.get("caveats", []):
        L.append("- %s" % c)
    L.append("")
    return "\n".join(L)


def cmd_analyze(args):
    np = _np()
    a2_dir = Path(args.a2_dir)
    a1_dir = Path(args.a1_dir) if args.a1_dir else None
    allow_unverified = bool(getattr(args, "allow_unverified", False))
    validation = {}
    waived_manifest_problems = []

    # --- manifest completion / claim gate (fail loud unless --allow-unverified) ---
    a2_manifest_doc, a2_manifest_val = _validate_manifest_completion(
        a2_dir / "manifest.json", "A2", allow_unverified,
        expected_run="A2-laya-donor-full-ft")
    validation["a2_manifest"] = a2_manifest_val
    if a2_manifest_val.get("waived_with_allow_unverified"):
        waived_manifest_problems.append("A2 manifest")
    a1_manifest_val = None
    if a1_dir is not None:
        a1_manifest_doc, a1_manifest_val = _validate_manifest_completion(
            a1_dir / "manifest.json", "A1", allow_unverified,
            expected_run="A1-laya-donor-zero-shot")
        validation["a1_manifest"] = a1_manifest_val
        if a1_manifest_val.get("waived_with_allow_unverified"):
            waived_manifest_problems.append("A1 manifest")
    else:
        validation["a1_manifest"] = {
            "label": "A1", "path": None, "present": None, "verified": None,
            "completion_ok": None, "status": None, "complete": None,
            "run": None, "problems": ["A1 dir not provided"], "allow_unverified": allow_unverified,
        }
    a2_complete = bool(a2_manifest_val.get("completion_ok") is True)
    manifest_waiver_used = bool(waived_manifest_problems)
    claim_allowed = bool(a2_complete and not manifest_waiver_used)

    # --- load and validate A2 rows ---
    a2_test_path = _pred_rows_path(a2_dir, "test")
    if a2_test_path is None:
        raise RuntimeError("A2 test pred rows missing: %s" % (a2_dir / "pred_rows_test.jsonl.gz"))
    a2_test = _load_pred_rows(a2_dir, "test")
    _expect_exact_rows(a2_test, EXPECTED_SPLIT_TOTAL["test"], "A2 test")
    a2_test_cols = _validate_pred_rows_schema(a2_test, "A2 test")
    a2_test_ids = _validate_unique_ids(a2_test, "A2 test")
    validation["a2_test"] = {
        "present": True, "path": str(a2_test_path), "rows": len(a2_test),
        "expected_rows": EXPECTED_SPLIT_TOTAL["test"],
        "unique_ids": len(set(a2_test_ids)) == len(a2_test_ids),
        "columns": a2_test_cols, "schema_exact": True,
        "has_group_id_field": all("group_id" in r for r in a2_test),
    }

    a2_dev_path = _pred_rows_path(a2_dir, "dev")
    a2_dev = []
    if a2_dev_path is not None:
        a2_dev = _load_pred_rows(a2_dir, "dev")
        _expect_exact_rows(a2_dev, EXPECTED_SPLIT_TOTAL["dev"], "A2 dev")
        a2_dev_cols = _validate_pred_rows_schema(a2_dev, "A2 dev")
        a2_dev_ids = _validate_unique_ids(a2_dev, "A2 dev")
        validation["a2_dev"] = {
            "present": True, "path": str(a2_dev_path), "rows": len(a2_dev),
            "expected_rows": EXPECTED_SPLIT_TOTAL["dev"],
            "unique_ids": len(set(a2_dev_ids)) == len(a2_dev_ids),
            "columns": a2_dev_cols, "schema_exact": True,
        }
    else:
        validation["a2_dev"] = {
            "present": False, "path": None, "rows": 0,
            "expected_rows": EXPECTED_SPLIT_TOTAL["dev"],
            "unique_ids": None, "columns": None, "schema_exact": None,
        }
    if args.arm2_dev_file is not None:
        _arm2_dev_early = Path(args.arm2_dev_file)
        if not _arm2_dev_early.exists():
            raise RuntimeError("--arm2-dev-file provided but missing: %s" % _arm2_dev_early)
        if not a2_dev:
            raise RuntimeError("--arm2-dev-file provided but A2 pred_rows_dev is missing; cannot validate dev ids")

    # --- reference rows + A2 positional/field alignment ---
    refs = resolve_ref_paths(args.ref_dir, args.ref_test_csv)
    ref_rows = load_ref_test_csv(refs["test_csv"])
    ref_ids = _validate_ref_rows(ref_rows, "ref test")
    _compare_row_keys(a2_test, ref_rows, "A2 test", "ref test", CORE_KEY_FIELDS)
    for i, rec in enumerate(ref_rows):
        if "correct_after_raw" not in rec:
            raise RuntimeError("reference csv lacks correct_after_raw column at row %d" % i)
    validation["ref_test"] = {
        "rows": len(ref_rows), "expected_rows": EXPECTED_SPLIT_TOTAL["test"],
        "unique_ids": len(set(ref_ids)) == len(ref_ids),
        "columns": sorted(ref_rows[0].keys()),
        "has_correct_after_raw": True,
        "has_truncated_column": all("truncated" in rr for rr in ref_rows),
        "has_group_id_field": all("group_id" in rr for rr in ref_rows),
    }
    validation["a2_ref_alignment"] = {
        "verified": True, "rows": len(a2_test),
        "fields": list(CORE_KEY_FIELDS),
        "key": "positional row order + id/family/part/qtype/k/gold_label/soft_target",
    }

    ok_arm2 = np.asarray([parse_bool(rr["correct_after_raw"], "correct_after_raw")
                         for rr in ref_rows], dtype=bool)
    ok_laya = np.asarray([parse_bool(rec["correct"], "A2 test.correct")
                         for rec in a2_test], dtype=bool)
    n = len(ok_arm2)

    # Primary endpoint: exact two-sided paired McNemar arm2-FT - Laya-FT + paired bootstrap
    primary = paired_mcnemar(ok_arm2, ok_laya, do_ci=True)
    primary.update({
        "comparison": "arm2-FT minus Laya-FT",
        "split": "test", "dataset": DATASET_ID, "revision": DATASET_REV, "n_test": int(n),
        "b_arm2_only": primary["b_a_only"], "c_laya_only": primary["c_b_only"],
        "mcnemar": "exact two-sided paired McNemar (scipy binomtest; p=1 if b+c==0)",
        "bootstrap": "paired row bootstrap 4000 resamples seed 20261228 percentile 2.5/97.5",
        "multiplicity": "none for primary (single comparison)",
    })

    # Secondary slices on test (pre-registered 3 qtypes + 7 test families = 10)
    slice_defs = _slice_defs_test(a2_test)
    secondary = [d for d in slice_defs if d[0] != "overall"]
    sec_rows = []
    for idx_i, (grp, name, idx) in enumerate(secondary):
        res = paired_mcnemar(ok_arm2[idx], ok_laya[idx], do_ci=True)
        sec_rows.append({
            "slice_group": grp, "slice": name, "n": res["n"],
            "acc_arm2": res["acc_a"], "acc_laya": res["acc_b"],
            "delta_pp": res["delta_pp"], "b_arm2_only": res["b_a_only"],
            "c_laya_only": res["c_b_only"], "p_exact": res["p_exact"],
            "ci_low_pp": res["ci_low_pp"], "ci_high_pp": res["ci_high_pp"],
        })
    if len(sec_rows) != 10:
        raise RuntimeError("pre-registered secondary family must have 10 slices; got %d" % len(sec_rows))
    if sum(1 for r in sec_rows if r["slice_group"] == "qtype") != 3:
        raise RuntimeError("pre-registered secondary qtype family must have 3 slices")
    if sum(1 for r in sec_rows if r["slice_group"] == "family") != 7:
        raise RuntimeError("pre-registered secondary test-family family must have 7 slices")
    _apply_family_multiplicity(sec_rows, "p_exact")
    # Clearly labelled sensitivity only: pooled 10-slice adjusted values.
    pvals_all = [r["p_exact"] for r in sec_rows]
    qbh_all = bh_adjust(pvals_all)
    pholm_all = holm_adjust(pvals_all)
    combined_sens = [{
        "slice_group": r["slice_group"], "slice": r["slice"], "p_exact": r["p_exact"],
        "q_bh_combined10_sensitivity": float(qb),
        "p_holm_combined10_sensitivity": float(ph),
        "label": "sensitivity only; NOT pre-registered family-specific correction",
    } for r, qb, ph in zip(sec_rows, qbh_all, pholm_all)]

    # Truncation sensitivity (complete-case excluding truncated in either model)
    trunc_rows = []
    crosstab = None
    trunc_reason = None
    ref_missing_trunc = sum(1 for rr in ref_rows if "truncated" not in rr or str(rr.get("truncated", "")).strip() == "")
    if ref_missing_trunc == len(ref_rows):
        trunc_reason = "reference test CSV lacks truncated column"
    elif ref_missing_trunc > 0:
        trunc_reason = "reference truncated column has %d missing/empty values" % ref_missing_trunc
    have_trunc = trunc_reason is None
    if have_trunc:
        try:
            arm2_trunc = np.asarray([parse_bool(rr["truncated"], "truncated") for rr in ref_rows], dtype=bool)
            laya_trunc = np.asarray([parse_bool(r["truncated"], "A2 test.truncated") for r in a2_test], dtype=bool)
        except Exception as e:
            have_trunc = False
            trunc_reason = "truncated field invalid: %s" % e
    if have_trunc:
        crosstab = {
            "both": int(np.sum(arm2_trunc & laya_trunc)),
            "arm2_only": int(np.sum(arm2_trunc & ~laya_trunc)),
            "laya_only": int(np.sum(~arm2_trunc & laya_trunc)),
            "neither": int(np.sum(~arm2_trunc & ~laya_trunc)),
        }
        cc_mask = ~arm2_trunc & ~laya_trunc
        slices_cc = [("overall", "all", np.arange(n))] + [
            (g, nm, np.asarray(ix)) for g, nm, ix in secondary]
        for grp, name, idx in slices_cc:
            sel = idx[cc_mask[idx]]
            n_excl = int(len(idx) - len(sel))
            res = paired_mcnemar(ok_arm2[sel], ok_laya[sel], do_ci=True)
            trunc_rows.append({
                "slice_group": grp, "slice": name,
                "n_orig": int(len(idx)), "n_excluded_trunc_either": n_excl,
                "n_complete_case": int(len(sel)),
                "arm2_trunc_pct": round(100.0 * float(arm2_trunc[idx].mean()), 3) if len(idx) else None,
                "laya_trunc_pct": round(100.0 * float(laya_trunc[idx].mean()), 3) if len(idx) else None,
                "acc_arm2_cc": res["acc_a"], "acc_laya_cc": res["acc_b"],
                "delta_pp_cc": res["delta_pp"], "b_arm2_only_cc": res["b_a_only"],
                "c_laya_only_cc": res["c_b_only"], "p_exact_cc": res["p_exact"],
                "ci_low_pp_cc": res["ci_low_pp"], "ci_high_pp_cc": res["ci_high_pp"],
                "both": int(np.sum(arm2_trunc[idx] & laya_trunc[idx])),
                "arm2_only": int(np.sum(arm2_trunc[idx] & ~laya_trunc[idx])),
                "laya_only": int(np.sum(~arm2_trunc[idx] & laya_trunc[idx])),
                "neither": int(np.sum(~arm2_trunc[idx] & ~laya_trunc[idx])),
            })
    trunc_summary = {
        "status": "available" if have_trunc else "unavailable",
        "available": bool(have_trunc),
        "unavailable_reason": trunc_reason,
        "n_ref_truncated_missing_or_empty": int(ref_missing_trunc),
        "crosstab_test": crosstab,
        "complete_case_definition": "neither model truncated" if have_trunc else None,
        "rows": trunc_rows,
        "arm2_truncated_reference_from": "test-per-baris reference truncated column (Nextera tokenizer)",
        "laya_truncated_from": "A2 pred rows truncated column (Laya tokenizer)",
        "missing_truncation_treated_as_zero": False,
    }

    # Cluster-robust sensitivity (primary key group_id; explicit fallback family if any normalized-missing)
    raw_group_values = [r.get("group_id") for r in a2_test]
    a2_has_group_id_field = all("group_id" in r for r in a2_test)
    norm_group_keys = []
    missing_group_rows = []
    for i, (rec, raw_g) in enumerate(zip(a2_test, raw_group_values)):
        norm = _normalize_cluster_value(raw_g)
        norm_group_keys.append(norm)
        if norm is None:
            missing_group_rows.append({
                "row_index": int(i), "id": str(rec.get("id")),
                "raw_group_id": None if raw_g is None else str(raw_g),
            })
    n_missing_group_id = len(missing_group_rows)
    fallback_used = n_missing_group_id > 0
    cluster_key_used = "family" if fallback_used else "group_id"
    keys = [str(r["family"]) for r in a2_test] if fallback_used else [str(x) for x in norm_group_keys]
    ref_has_group_id_field = bool(ref_rows) and all("group_id" in rr for rr in ref_rows)
    missing_indices = [r["row_index"] for r in missing_group_rows]
    fallback_report = {
        "source_field": "group_id",
        "normalization": "str.strip(); missing if None/empty/'NA'/'n/a'/'nan'/'None'/'null' (case-insensitive)",
        "missing_tokens": sorted(CLUSTER_MISSING_TOKENS),
        "strip_whitespace": True,
        "n_rows": int(n),
        "n_missing_group_id": int(n_missing_group_id),
        "missing_group_id_row_indices": missing_indices,
        "missing_group_id_row_ids_sample": [r["id"] for r in missing_group_rows[:20]],
        "missing_group_id_rows_sample": missing_group_rows[:20],
        "missing_rows_sample_truncated": n_missing_group_id > 20,
        "cluster_key_used": cluster_key_used,
        "fallback_used": bool(fallback_used),
        "fallback_scope": ("all rows use family (global fallback because at least one group_id is missing)"
                           if fallback_used else "none"),
        "rows_using_fallback_key": int(n) if fallback_used else 0,
    }
    if fallback_used:
        print("CLUSTER FALLBACK group_id -> family: n_missing_group_id=%d/%d row_indices(first 20)=%s"
              % (n_missing_group_id, n, missing_indices[:20]), flush=True)
    else:
        print("CLUSTER KEY group_id: n_missing_group_id=0/%d" % n, flush=True)

    cluster_slices = [("overall", "all", list(range(n)))] + [
        (g, nm, ix) for g, nm, ix in secondary]
    cluster_rows = []
    for ci, (grp, name, idx) in enumerate(cluster_slices):
        res = cluster_sensitivity(ok_arm2[idx], ok_laya[idx], [keys[i] for i in idx],
                                  slice_index=ci, baseline_index=0)
        cluster_rows.append({
            "slice_group": grp, "slice": name, "n": res["n"],
            "cluster_key": cluster_key_used, "fallback_used": bool(fallback_used),
            "n_missing_group_id": int(n_missing_group_id),
            "n_clusters": res["n_clusters"],
            "n_nonzero_clusters": res["n_nonzero_clusters"],
            "max_cluster_size": res["max_cluster_size"],
            "delta_pp": res["delta_pp"], "ci_low_pp": res["ci_low_pp"],
            "ci_high_pp": res["ci_high_pp"], "p_perm": res["p_perm"],
            "p_method": res["p_method"],
            "cluster_size_histogram": json.dumps(res["cluster_size_histogram"], sort_keys=True),
            "label": "sensitivity not replacement for primary exact McNemar",
        })
    _apply_family_multiplicity(cluster_rows, "p_perm")
    cluster_summary = {
        "status": "computed",
        "primary_key_pre_registered": "group_id",
        "cluster_key_used": cluster_key_used,
        "fallback_used": bool(fallback_used),
        "a2_has_group_id_field": bool(a2_has_group_id_field),
        "ref_has_group_id_field": bool(ref_has_group_id_field),
        "group_id_normalization": fallback_report["normalization"],
        "n_missing_group_id": int(n_missing_group_id),
        "missing_group_id_row_indices": missing_indices,
        "missing_group_id_rows_sample": fallback_report["missing_group_id_rows_sample"],
        "fallback": fallback_report,
        "method": ("cluster sign-flip permutation matching scripts/stat_robustness.py: "
                   "k==n exact McNemar; k<=16 exact 2^k; else 20000 MC default_rng([20261228,101,slice,0]) "
                   "correction (count+1)/(n_perm+1); cluster bootstrap 4000 default_rng([20261228,102,slice,0]); "
                   "sensitivity not replacement"),
        "multiplicity": ("BH q_bh and Holm p_holm computed within qtype family (3) and "
                         "test-family family (7); overall stays raw and outside multiplicity"),
        "rows": cluster_rows,
    }

    # Dev replication (pre-registered; requires genuine arm2 per-row dev artifact)
    arm2_dev = None
    arm2_dev_path = None
    arm2_dev_validation = {
        "provided": args.arm2_dev_file is not None,
        "path": None if args.arm2_dev_file is None else str(Path(args.arm2_dev_file)),
        "exists": None, "rows": None, "format": None,
        "accepted_formats": ("JSONL/JSONL.GZ rows with id + correct|correct_after_raw; "
                             "CSV/CSV.GZ header id + correct|correct_after_raw"),
        "validated_against_a2_dev_ids": False,
        "row_count": None, "unique_ids": None,
    }
    if args.arm2_dev_file is not None:
        arm2_dev_path = Path(args.arm2_dev_file)
        arm2_dev_validation["exists"] = arm2_dev_path.exists()
        if not arm2_dev_path.exists():
            raise RuntimeError("--arm2-dev-file provided but missing: %s" % arm2_dev_path)
        if not a2_dev:
            raise RuntimeError("--arm2-dev-file provided but A2 pred_rows_dev is missing; cannot validate dev ids")
        arm2_dev = _load_arm2_dev_file(arm2_dev_path)
        if arm2_dev is None:
            raise RuntimeError("--arm2-dev-file could not be loaded: %s" % arm2_dev_path)
        _expect_exact_rows(list(arm2_dev.keys()), EXPECTED_SPLIT_TOTAL["dev"], "arm2 dev file")
        arm2_ids = list(arm2_dev.keys())
        a2_dev_ids_list = [str(r["id"]) for r in a2_dev]
        if len(set(arm2_ids)) != len(arm2_ids):
            raise RuntimeError("arm2 dev file duplicate ids")
        missing_dev_ids = sorted(set(a2_dev_ids_list) - set(arm2_ids))
        extra_dev_ids = sorted(set(arm2_ids) - set(a2_dev_ids_list))
        if missing_dev_ids or extra_dev_ids:
            raise RuntimeError("arm2 dev file id mismatch vs A2 dev: missing=%r extra=%r"
                               % (missing_dev_ids[:10], extra_dev_ids[:10]))
        arm2_dev_validation.update({
            "format": "jsonl" if (arm2_dev_path.suffix == ".jsonl" or arm2_dev_path.name.endswith(".jsonl.gz")) else "csv",
            "rows": len(arm2_dev), "row_count": len(arm2_dev), "unique_ids": True,
            "validated_against_a2_dev_ids": True,
        })
    validation["arm2_dev_file"] = arm2_dev_validation

    dev_rows = []
    if a2_dev:
        if arm2_dev is not None:
            dev_ok_a = np.asarray([arm2_dev[str(r["id"])] for r in a2_dev], dtype=bool)
            dev_ok_l = np.asarray([parse_bool(r["correct"], "A2 dev.correct") for r in a2_dev], dtype=bool)
            dev_defs = _slice_defs_dev(a2_dev)
            for grp, name, idx in dev_defs:
                res = paired_mcnemar(dev_ok_a[idx], dev_ok_l[idx], do_ci=True)
                dev_rows.append({
                    "slice_group": grp, "slice": name, "n": res["n"],
                    "acc_arm2": res["acc_a"], "acc_laya": res["acc_b"],
                    "delta_pp": res["delta_pp"], "b_arm2_only": res["b_a_only"],
                    "c_laya_only": res["c_b_only"], "p_exact": res["p_exact"],
                    "ci_low_pp": res["ci_low_pp"], "ci_high_pp": res["ci_high_pp"],
                })
            dev_q = sum(1 for r in dev_rows if r["slice_group"] == "qtype")
            dev_f = sum(1 for r in dev_rows if r["slice_group"] == "family")
            if dev_q != 3 or dev_f != 7:
                raise RuntimeError("dev replication must have 3 qtype + 7 dev-family slices; got qtype=%d family=%d"
                                   % (dev_q, dev_f))
            _apply_family_multiplicity(dev_rows, "p_exact")
            dev_out = {
                "status": "computed", "slices": len(dev_rows),
                "test": "exact two-sided paired McNemar; BH/Holm split within qtype (3) and dev-family (7) families",
                "multiplicity": "family-specific BH/Holm within qtype and dev-family; overall raw",
                "arm2_dev_file_format": arm2_dev_validation["accepted_formats"],
                "family_sizes": {
                    "qtype": sum(1 for r in dev_rows if r["slice_group"] == "qtype"),
                    "family": sum(1 for r in dev_rows if r["slice_group"] == "family"),
                },
                "rows": dev_rows,
            }
        else:
            # Honest handling: no arm2 per-row dev artifact -> no dev p-values; optional descriptive only.
            ok_l = np.asarray([parse_bool(r["correct"], "A2 dev.correct") for r in a2_dev], dtype=bool)
            base = {
                "status": "unavailable_no_arm2_dev_per_row",
                "no_p_values": True,
                "n": len(a2_dev), "acc_laya": float(ok_l.mean()),
                "descriptive_only": True,
                "descriptive_status": "descriptive_only_no_arm2_dev_per_row",
                "note": ("no arm2 per-row dev artifact; McNemar dev replication not computable; "
                         "no p-values emitted; missing arm2 dev per-row is not evidence of zero effect"),
                "caveat": "Dev replication unavailable; descriptive Laya dev accuracy only, no inferential claim",
                "arm2_dev_file_format": arm2_dev_validation["accepted_formats"],
            }
            arm2_pub = None
            metrik = refs.get("metrik.csv")
            if metrik and Path(metrik).exists():
                with open(metrik, "r", encoding="utf-8", newline="") as f:
                    for rr in csv.DictReader(f):
                        if (rr.get("split") == "dev" and rr.get("group") == "overall"
                                and rr.get("cal") == "raw" and rr.get("stage") == "after"):
                            arm2_pub = {"n": int(rr["n"]), "accuracy": float(rr["accuracy"]),
                                        "loss": float(rr["loss"]), "ece": float(rr["ece"]),
                                        "brier": float(rr["brier"])}
                            break
            if arm2_pub:
                base["arm2_published_dev_raw"] = arm2_pub
                base["descriptive_delta_pp"] = 100.0 * (arm2_pub["accuracy"] - base["acc_laya"])
            dev_out = base
    else:
        dev_out = {
            "status": "unavailable_no_arm2_dev_per_row",
            "no_p_values": True,
            "n": 0,
            "note": ("A2 pred_rows_dev absent and no arm2 per-row dev artifact; dev replication not computable; "
                     "no p-values emitted; missing dev is not evidence of zero effect"),
            "caveat": "Dev replication unavailable (no A2 dev rows, no arm2 dev per-row artifact)",
            "arm2_dev_file_format": arm2_dev_validation["accepted_formats"],
        }
        arm2_pub = None
        metrik = refs.get("metrik.csv")
        if metrik and Path(metrik).exists():
            with open(metrik, "r", encoding="utf-8", newline="") as f:
                for rr in csv.DictReader(f):
                    if (rr.get("split") == "dev" and rr.get("group") == "overall"
                            and rr.get("cal") == "raw" and rr.get("stage") == "after"):
                        arm2_pub = {"n": int(rr["n"]), "accuracy": float(rr["accuracy"]),
                                    "loss": float(rr["loss"]), "ece": float(rr["ece"]),
                                    "brier": float(rr["brier"])}
                        break
        if arm2_pub:
            dev_out["arm2_published_dev_raw"] = arm2_pub
            dev_out["arm2_published_dev_note"] = "published scalar only (not paired; no p-value)"
    validation["dev_replication"] = {
        "status": dev_out.get("status"),
        "p_values_emitted": dev_out.get("status") == "computed",
        "arm2_dev_file": arm2_dev_validation,
        "a2_dev_present": bool(a2_dev),
    }

    # A1 descriptive only (never inferential vs arm2-FT)
    a1_dev_unavailable = True
    a1_rows = []
    a1_dev_rows = []
    a1_test_cols = None
    a1_dev_cols = None
    if a1_dir is not None:
        a1_test_path = _pred_rows_path(a1_dir, "test")
        if a1_test_path is None:
            raise RuntimeError("A1 test pred rows missing: %s" % (a1_dir / "pred_rows_test.jsonl.gz"))
        a1_test_rows = _load_pred_rows(a1_dir, "test")
        _expect_exact_rows(a1_test_rows, EXPECTED_SPLIT_TOTAL["test"], "A1 test")
        a1_test_cols = _validate_pred_rows_schema(a1_test_rows, "A1 test")
        a1_test_ids = _validate_unique_ids(a1_test_rows, "A1 test")
        _compare_row_keys(a1_test_rows, a2_test, "A1 test", "A2 test", CORE_KEY_FIELDS)
        _compare_row_keys(a1_test_rows, ref_rows, "A1 test", "ref test", CORE_KEY_FIELDS)
        validation["a1_test"] = {
            "present": True, "path": str(a1_test_path), "rows": len(a1_test_rows),
            "expected_rows": EXPECTED_SPLIT_TOTAL["test"],
            "unique_ids": len(set(a1_test_ids)) == len(a1_test_ids),
            "columns": a1_test_cols, "schema_exact": True,
            "id_set_match_a2_ref": True, "row_order_fields_match_a2_ref": True,
        }
        ok_a1 = np.asarray([parse_bool(r["correct"], "A1 test.correct") for r in a1_test_rows], dtype=bool)
        defs = [("overall", "all", list(range(n)))] + secondary
        for grp, name, idx in defs:
            a1_rows.append({
                "split": "test", "slice_group": grp, "slice": name, "n": int(len(idx)),
                "acc_a1_zero_shot": float(ok_a1[idx].mean()),
                "acc_a2_laya_ft": float(ok_laya[idx].mean()),
                "acc_arm2_ft": float(ok_arm2[idx].mean()),
                "delta_laya_ft_minus_a1_pp": float(100.0 * (ok_laya[idx].mean() - ok_a1[idx].mean())),
                "delta_arm2_ft_minus_a1_pp": float(100.0 * (ok_arm2[idx].mean() - ok_a1[idx].mean())),
                "label": "descriptive only; A1 zero-shot vs fine-tuned regimes; no significance claim",
            })

        a1_dev_path = _pred_rows_path(a1_dir, "dev")
        if a1_dev_path is not None:
            a1_dev_rows_raw = _load_pred_rows(a1_dir, "dev")
            _expect_exact_rows(a1_dev_rows_raw, EXPECTED_SPLIT_TOTAL["dev"], "A1 dev")
            a1_dev_cols = _validate_pred_rows_schema(a1_dev_rows_raw, "A1 dev")
            a1_dev_ids = _validate_unique_ids(a1_dev_rows_raw, "A1 dev")
            if a2_dev:
                _compare_row_keys(a1_dev_rows_raw, a2_dev, "A1 dev", "A2 dev", CORE_KEY_FIELDS)
            validation["a1_dev"] = {
                "present": True, "path": str(a1_dev_path), "rows": len(a1_dev_rows_raw),
                "expected_rows": EXPECTED_SPLIT_TOTAL["dev"],
                "unique_ids": len(set(a1_dev_ids)) == len(a1_dev_ids),
                "columns": a1_dev_cols, "schema_exact": True,
                "rows_match_a2_dev": bool(a2_dev),
            }
            ok_a1_dev = np.asarray([parse_bool(r["correct"], "A1 dev.correct")
                                    for r in a1_dev_rows_raw], dtype=bool)
            if a2_dev:
                ok_laya_dev = np.asarray([parse_bool(r["correct"], "A2 dev.correct")
                                          for r in a2_dev], dtype=bool)
                delta_laya_dev = 100.0 * (float(ok_laya_dev.mean()) - float(ok_a1_dev.mean()))
            else:
                ok_laya_dev = None
                delta_laya_dev = None
            if arm2_dev is not None:
                ok_arm2_dev = np.asarray([arm2_dev[str(r["id"])] for r in a1_dev_rows_raw], dtype=bool)
            else:
                ok_arm2_dev = None
            for grp, name, idx in _slice_defs_dev(a1_dev_rows_raw):
                idxs = idx
                n_s = len(idxs)
                acc_a1 = float(ok_a1_dev[idxs].mean())
                acc_a2 = float(ok_laya_dev[idxs].mean()) if ok_laya_dev is not None else None
                acc_arm2 = float(ok_arm2_dev[idxs].mean()) if ok_arm2_dev is not None else None
                a1_dev_rows.append({
                    "split": "dev", "slice_group": grp, "slice": name, "n": n_s,
                    "acc_a1_zero_shot": acc_a1,
                    "acc_a2_laya_ft": acc_a2,
                    "acc_arm2_ft": acc_arm2,
                    "delta_laya_ft_minus_a1_pp": (float(100.0 * (acc_a2 - acc_a1))
                                                 if acc_a2 is not None else None),
                    "delta_arm2_ft_minus_a1_pp": (float(100.0 * (acc_arm2 - acc_a1))
                                                 if acc_arm2 is not None else None),
                    "label": "descriptive only; A1 zero-shot dev; no significance test vs fine-tuned",
                })
            a1_rows.extend(a1_dev_rows)
            a1_dev_unavailable = False
            a1_dev_out = {
                "status": "computed", "rows": len(a1_dev_rows),
                "note": "descriptive dev rows only; no significance test vs arm2-FT/A2",
            }
        else:
            validation["a1_dev"] = {
                "present": False, "path": None, "rows": 0,
                "expected_rows": EXPECTED_SPLIT_TOTAL["dev"],
                "unique_ids": None, "columns": None, "schema_exact": None,
            }
            a1_dev_out = {
                "status": "unavailable_no_a1_pred_dev",
                "a1_dev_unavailable": True,
                "note": "A1 pred_rows_dev absent; A1 dev descriptive unavailable",
            }
        a1_desc = {
            "status": "descriptive_only", "rows": a1_rows,
            "test_rows": len(a1_rows) - len(a1_dev_rows),
            "dev_rows": len(a1_dev_rows),
            "a1_dev_unavailable": bool(a1_dev_unavailable),
            "a1_dev": a1_dev_out,
            "note": "A1 is zero-shot; arm2-FT is fine-tuned; no McNemar/claim for A1",
        }
    else:
        validation["a1_test"] = {"present": False, "path": None, "rows": 0,
                                 "expected_rows": EXPECTED_SPLIT_TOTAL["test"],
                                 "unique_ids": None, "columns": None,
                                 "schema_exact": None}
        validation["a1_dev"] = {"present": False, "path": None, "rows": 0,
                                "expected_rows": EXPECTED_SPLIT_TOTAL["dev"],
                                "unique_ids": None, "columns": None,
                                "schema_exact": None}
        a1_desc = {
            "status": "not_provided", "rows": [],
            "a1_dev_unavailable": True,
            "a1_dev": {"status": "unavailable_no_a1_dir", "a1_dev_unavailable": True},
            "note": "A1 dir not provided (--a1-dir absent); A1 descriptive unavailable",
        }
    validation["a1_cross_row_consistency"] = {
        "a1_test_vs_a2_ref_id_set_and_order_fields": bool(args.a1_dir),
        "a1_dev_vs_a2_dev_fields": bool(args.a1_dir and validation.get("a1_dev", {}).get("present") and a2_dev),
        "inferential_a1_vs_a2": False,
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    script_path = Path(__file__).resolve()
    input_dirs = {
        "a2": str(a2_dir),
        "a1": str(a1_dir) if a1_dir is not None else None,
        "ref": str(args.ref_dir) if args.ref_dir is not None else None,
    }
    ref_file_hashes = {}
    for key in ("manifest.json", "data-audit.json", "split-families.json",
                "data-siap.csv", "metrik.csv", "test_csv"):
        val = refs.get(key)
        if val is not None and Path(val).exists():
            ref_file_hashes[key] = _file_sha_or_none(val)
    provenance = {
        "command": "analyze",
        "generated_by": "scripts/laya_decisionbank_donor.py analyze (CPU-only)",
        "input_dirs": input_dirs,
        "ref_test_csv": str(refs["test_csv"]),
        "seeds": {
            "seed_stat": STAT_SEED, "n_boot": N_BOOT, "n_perm": N_PERM,
        },
        "script": {"path": str(script_path), "sha256": sha256_file(script_path)},
        "package_versions": _analyze_package_versions(),
        "files_sha256": {
            "a2_manifest": _file_sha_or_none(a2_dir / "manifest.json"),
            "a2_pred_rows_test": _file_sha_or_none(a2_test_path),
            "a2_pred_rows_dev": _file_sha_or_none(a2_dev_path) if a2_dev_path else None,
            "a1_manifest": _file_sha_or_none(a1_dir / "manifest.json") if a1_dir else None,
            "a1_pred_rows_test": (_file_sha_or_none(_pred_rows_path(a1_dir, "test")) if a1_dir else None),
            "a1_pred_rows_dev": (_file_sha_or_none(_pred_rows_path(a1_dir, "dev")) if a1_dir else None),
            "ref_files": ref_file_hashes,
            "arm2_dev_file": _file_sha_or_none(arm2_dev_path) if arm2_dev_path else None,
        },
        "allow_unverified": bool(allow_unverified),
        "waived_manifest_problems": waived_manifest_problems,
    }

    # Claim gate / methods / caveats / statuses
    claim_gate = {
        "a2_manifest_verified": bool(a2_manifest_val.get("verified") is True),
        "a2_manifest_completion_ok": bool(a2_complete),
        "a2_manifest_status": a2_manifest_val.get("status"),
        "a2_manifest_complete_field": a2_manifest_val.get("complete"),
        "waived_manifest_problems": waived_manifest_problems,
        "allow_unverified": bool(allow_unverified),
        "claim_allowed": bool(claim_allowed),
        "reason": (None if claim_allowed else
                   ("A2 manifest not verified complete" if not a2_complete else
                    ("unverified override used: %r" % (waived_manifest_problems,)))),
    }
    methods = {
        "primary": "exact two-sided paired McNemar (arm2-FT minus Laya-FT) on 21,399 test rows + paired bootstrap 4,000 seed 20261228; single comparison no multiplicity",
        "secondary_family_split": ("BH q_bh and Holm p_holm computed separately within qtype family (3 slices) "
                                   "and within test-family family (7 slices); each row carries family_size; "
                                   "combined-10 values are sensitivity only and do not replace family-specific results"),
        "dev_replication": ("same split rule when computed: overall raw, BH/Holm separately within qtype (3) "
                            "and dev-family (7); requires genuine arm2 per-row dev artifact; never fabricated"),
        "cluster_sensitivity": ("pre-registered key group_id; explicit global fallback to family if any "
                                "normalized-missing group_id; raw p_perm/p_method retained; BH/Holm per qtype "
                                "and family for secondary rows; overall raw outside multiplicity; sensitivity "
                                "not replacement for primary exact McNemar"),
        "a1": "A1 zero-shot descriptive only; no inferential A1-vs-A2/arm2-FT test (different regimes)",
        "truncation": "complete-case sensitivity when reference truncated column available; absence reported as unavailable, not zero",
        "temperature_scaling": "none; raw Laya probabilities only",
    }
    caveats = [
        "Primary endpoint is a single pre-registered comparison; no multiplicity correction.",
        "Secondary qtype (family_size=3) and test-family (family_size=7) slices use family-specific BH/Holm; combined-10 is sensitivity only.",
        "Cluster sensitivity is not a replacement for primary exact McNemar; raw p_perm/p_method are retained and overall stays outside multiplicity.",
        "No temperature scaling applied; probabilities are raw.",
        "A1 zero-shot comparisons are descriptive only and are not an inferential test against fine-tuned A2/arm2-FT.",
    ]
    if fallback_used:
        caveats.append("Cluster fallback used: group_id -> family globally because %d/%d row(s) had missing/normalized-empty group_id; affected row indices recorded." % (n_missing_group_id, n))
    if not trunc_summary["available"]:
        caveats.append("Truncation sensitivity unavailable: %s; missing truncation is NOT treated as zero truncation." % trunc_reason)
    if dev_out.get("status") != "computed":
        caveats.append("Dev replication status %s: no dev p-values emitted; absence of arm2 dev per-row artifact is not evidence of zero effect." % dev_out.get("status"))
    if a1_desc.get("status") != "descriptive_only":
        caveats.append("A1 descriptive not provided.")
    if a1_dev_unavailable:
        caveats.append("A1 dev descriptive unavailable (a1_dev_unavailable=true).")
    if not claim_allowed:
        caveats.append("Claim gate: claim_allowed=false (%s); do not claim A2 superiority." % claim_gate["reason"])
    if waived_manifest_problems:
        caveats.append("Unverified manifest override used via --allow-unverified: %r." % (waived_manifest_problems,))

    slice_statuses = {
        "primary_endpoint": {
            "status": "computed" if claim_allowed else "computed_unverified_no_claim",
            "rows": 1, "multiplicity": "none",
        },
        "secondary_qtype": {
            "status": "computed", "family_size": 3,
            "n_slices": sum(1 for r in sec_rows if r["slice_group"] == "qtype"),
            "multiplicity": "BH/Holm within qtype family",
        },
        "secondary_test_family": {
            "status": "computed", "family_size": 7,
            "n_slices": sum(1 for r in sec_rows if r["slice_group"] == "family"),
            "multiplicity": "BH/Holm within test-family family",
        },
        "truncation_sensitivity": {
            "status": trunc_summary["status"],
            "available": trunc_summary["available"],
            "unavailable_reason": trunc_summary["unavailable_reason"],
        },
        "cluster_sensitivity": {
            "status": "computed", "cluster_key_used": cluster_key_used,
            "fallback_used": bool(fallback_used),
            "n_missing_group_id": int(n_missing_group_id),
        },
        "dev_replication": {
            "status": dev_out.get("status"),
            "p_values_emitted": dev_out.get("status") == "computed",
            "slices": len(dev_rows) if dev_out.get("status") == "computed" else 0,
        },
        "a1_descriptive": {
            "status": a1_desc.get("status"),
            "test_rows": a1_desc.get("test_rows", 0),
            "dev_status": (a1_desc.get("a1_dev") or {}).get("status"),
        },
        "a1_dev": {
            "status": (a1_desc.get("a1_dev") or {}).get("status"),
            "available": not a1_dev_unavailable,
        },
    }

    primary_flat = {k: v for k, v in primary.items() if k not in ("mcnemar", "bootstrap", "multiplicity")}
    primary_flat["mcnemar"] = primary["mcnemar"]
    primary_flat["bootstrap"] = primary["bootstrap"]
    primary_flat["multiplicity"] = primary["multiplicity"]
    _write_csv(out / "primary_endpoint.csv", [primary_flat], list(primary_flat.keys()))
    sec_cols = ["slice_group", "slice", "family_size", "n", "acc_arm2", "acc_laya",
                "delta_pp", "b_arm2_only", "c_laya_only", "p_exact", "ci_low_pp",
                "ci_high_pp", "q_bh", "p_holm", "sig_bh_0_05", "sig_holm_0_05"]
    _write_csv(out / "secondary_slices.csv", sec_rows, sec_cols)
    if trunc_rows:
        _write_csv(out / "truncation_sensitivity.csv", trunc_rows, list(trunc_rows[0].keys()))
    cluster_cols = ["slice_group", "slice", "family_size", "n", "cluster_key",
                    "fallback_used", "n_missing_group_id", "n_clusters",
                    "n_nonzero_clusters", "max_cluster_size", "delta_pp",
                    "ci_low_pp", "ci_high_pp", "p_perm", "p_method",
                    "q_bh", "p_holm", "sig_bh_0_05", "sig_holm_0_05",
                    "cluster_size_histogram", "label"]
    _write_csv(out / "cluster_sensitivity.csv", cluster_rows, cluster_cols)
    if dev_rows:
        dev_cols = ["slice_group", "slice", "family_size", "n", "acc_arm2",
                    "acc_laya", "delta_pp", "b_arm2_only", "c_laya_only",
                    "p_exact", "ci_low_pp", "ci_high_pp", "q_bh", "p_holm",
                    "sig_bh_0_05", "sig_holm_0_05"]
        _write_csv(out / "dev_replication.csv", dev_rows, dev_cols)
    else:
        _write_csv(out / "dev_replication.csv", [{
            "status": dev_out.get("status"), "n": dev_out.get("n"),
            "acc_laya": dev_out.get("acc_laya"),
            "arm2_published_dev_raw_json": json.dumps(dev_out.get("arm2_published_dev_raw"), sort_keys=True),
            "descriptive_delta_pp": dev_out.get("descriptive_delta_pp"),
            "note": dev_out.get("note"),
        }], ["status", "n", "acc_laya", "arm2_published_dev_raw_json",
             "descriptive_delta_pp", "note"])
    if a1_desc.get("rows"):
        a1_cols = ["split", "slice_group", "slice", "n", "acc_a1_zero_shot",
                   "acc_a2_laya_ft", "acc_arm2_ft",
                   "delta_laya_ft_minus_a1_pp", "delta_arm2_ft_minus_a1_pp", "label"]
        _write_csv(out / "a1_descriptive.csv", a1_desc["rows"], a1_cols)

    summary = {
        "generated_by": "scripts/laya_decisionbank_donor.py analyze (CPU-only)",
        "dataset": DATASET_ID, "revision": DATASET_REV,
        "seed_stat": STAT_SEED, "n_boot": N_BOOT, "n_perm": N_PERM,
        "a2_complete": bool(a2_complete),
        "claim_allowed": bool(claim_allowed),
        "claim_gate": claim_gate,
        "provenance": provenance,
        "validation": validation,
        "methods": methods,
        "caveats": caveats,
        "slice_statuses": slice_statuses,
        "primary_endpoint": primary_flat,
        "secondary_test": {
            "n_slices": len(sec_rows), "family": "3 qtypes + 7 test families",
            "family_sizes": {"qtype": 3, "family": 7},
            "multiplicity": ("BH q_bh and Holm p_holm computed separately within qtype family (3) "
                             "and test-family family (7); overall outside multiplicity"),
            "rows": sec_rows,
            "sensitivity_combined_10_only": combined_sens,
        },
        "truncation_sensitivity": trunc_summary,
        "cluster_sensitivity": cluster_summary,
        "dev_replication": dev_out,
        "a1_descriptive": a1_desc,
        "a1_dev_unavailable": bool(a1_dev_unavailable),
        "join": {
            "key": "id + positional row order",
            "verified": True, "test_rows": int(n),
            "fields_checked": list(CORE_KEY_FIELDS),
            "a1_test_vs_a2_ref_verified": bool(args.a1_dir),
            "unique_ids_verified": True,
        },
        "notes": [
            "primary endpoint: arm2-FT minus Laya-FT on 21,399 test rows (single comparison)",
            "secondary test qtype (3) and family (7) BH/Holm computed within each family",
            "cluster sensitivity BH/Holm per qtype/family; overall raw; sensitivity not replacement",
            "A1 vs arm2-FT descriptive only (zero-shot vs fine-tuned regimes); no inferential test",
            "dev replication requires genuine arm2 per-row dev artifact; otherwise no dev p-values",
            "truncation unavailable is not zero truncation",
        ],
    }
    write_json(out / "analysis-summary.json", summary)
    (out / "summary.md").write_text(_render_decisionbank_summary_md(summary), encoding="utf-8")
    print(json.dumps({
        "a2_complete": bool(a2_complete),
        "claim_allowed": bool(claim_allowed),
        "primary": primary_flat,
        "secondary_n": len(sec_rows),
        "dev_status": dev_out.get("status"),
        "cluster_key_used": cluster_key_used,
        "n_missing_group_id": int(n_missing_group_id),
        "truncation_status": trunc_summary["status"],
        "a1_status": a1_desc.get("status"),
    }, indent=2, default=str))


# ---------------------------------------------------------------------------
# Pure-CPU self tests
# ---------------------------------------------------------------------------

def cmd_selftest(args):
    failures = []

    def check(name, cond, detail=""):
        if not cond:
            failures.append("%s: %s" % (name, detail))
            print("FAIL", name, detail)
        else:
            print("PASS", name)

    # Constants vs locked protocol
    check("split_qtype_sums", all(sum(EXPECTED_SPLIT_QTYPE[sp].values()) == EXPECTED_SPLIT_TOTAL[sp]
                                  for sp in EXPECTED_SPLIT_QTYPE))
    check("split_totals", EXPECTED_SPLIT_TOTAL == {"train": 213777, "dev": 15621, "test": 21399})
    check("test_fams_7", len(TEST_FAMS) == 7 and len(DEV_FAMS) == 7 and not (TEST_FAMS & DEV_FAMS))
    check("locked_lens", MAX_LEN == 512 and HEAD_MAX_LEN == 256)
    check("locked_seed", SEED == 20261224 and STAT_SEED == 20261228)
    check("batch64", all(m * 2 * a == 64 for m, a in MICRO_FALLBACKS))
    check("train_trim", TRAIN_TRIM_N == 213776 and TRAIN_TRIM_N // 2 == 106888 and
          math.ceil(106888 / 8) == 13361 and math.ceil(13361 / 4) == 3341 and 3341 * 2 == 6682)

    # Scheduler policy static check: NO warmup cosine only (inspect ft worker source only)
    src = Path(__file__).read_text(encoding="utf-8")
    _ft_start = src.index("def cmd_ft_worker(")
    _ft_end = src.index("def cmd_selftest(")
    ft_src = src[_ft_start:_ft_end]
    check("scheduler_no_set_lr", "set_lr(" not in ft_src, "set_lr found in ft worker")
    check("scheduler_cosine_present", "CosineAnnealingLR(" in ft_src)
    check("scheduler_step_present", "scheduler.step()" in ft_src)
    check("no_warmup_frac", "warmup_frac" not in ft_src)
    check("no_warmup_scheduler_loop", "warm = max(1" not in ft_src)
    check("no_train_warmup", "warmup=True" not in ft_src)
    check("laya_pin_0_7_0", LAYA_PKG_VERSION == "0.7.0")
    check("torch_pin", EXPECTED_TORCH_VERSION == "2.11.0+cu130")

    # Reference prob_stats semantics: gold = argmax(target), p_gold = sum(p * target)
    it_noul = {"id": "x1", "group_id": "g", "family": "boolq", "part": "decider",
               "qtype_name": "noul", "k": 2, "label": 0, "gold_label": 0,
               "target": [0.0, 1.0], "soft_target": False,
               "state_tokens": 10, "state_room": 100, "truncated": False}
    rec_noul = _eval_record(it_noul, "test", 0, [0.1, 0.9])
    check("eval_record_noul_argmax_gold",
          rec_noul["gold_internal"] == 1 and rec_noul["correct"] is True
          and rec_noul["gold_label"] == 0 and abs(rec_noul["p_gold"] - 0.9) < 1e-12)
    it_choice = dict(it_noul, id="x2", family="mnli", qtype_name="choice",
                     label=1, gold_label=1, target=[0.2, 0.8], soft_target=True)
    rec_choice = _eval_record(it_choice, "test", 1, [0.25, 0.75])
    check("eval_record_soft_pgold",
          rec_choice["gold_internal"] == 1 and rec_choice["correct"] is True
          and abs(rec_choice["p_gold"] - (0.25 * 0.2 + 0.75 * 0.8)) < 1e-12)

    # ECE / metrics
    check("ece_perfect", abs(ece15([1.0, 1.0], [1, 1])) < 1e-12)
    check("ece_all_wrong_conf1", abs(ece15([1.0, 1.0], [0, 0]) - 1.0) < 1e-12)
    items = [
        {"k": 2, "label": 0, "qtype_name": "choice", "family": "mnli", "part": "decider",
         "target": [1.0, 0.0], "truncated": False},
        {"k": 2, "label": 1, "qtype_name": "noul", "family": "boolq", "part": "decider",
         "target": [0.0, 1.0], "truncated": True},
    ]
    recs = [
        {"probs": [0.9, 0.1], "correct": True},
        {"probs": [0.6, 0.4], "correct": False},
    ]
    ms = metric_summary(recs, items)
    check("metric_n", ms["n"] == 2)
    check("metric_acc", abs(ms["accuracy"] - 0.5) < 1e-12)
    check("metric_conf", abs(ms["mean_confidence"] - 0.75) < 1e-12)
    check("metric_trunc", ms["truncated"] == 1 and abs(ms["truncated_pct"] - 50.0) < 1e-12)
    brier = brier_values([0.9, 0.1], [1.0, 0.0])
    check("brier", abs(brier - 0.02) < 1e-12)
    rows = compute_metric_rows(recs, items, "dev")
    groups = {(r["group"], r["name"]) for r in rows}
    check("metric_groups", ("overall", "all") in groups and ("qtype", "choice") in groups
          and ("family", "mnli") in groups and ("part", "decider") in groups
          and ("family_qtype", "mnli||choice") in groups)

    # McNemar exact / fallback
    check("mcnemar_zero", _binom_two_sided_p(0, 0) == 1.0)
    check("mcnemar_sym", abs(_binom_two_sided_p(5, 0) - 0.0625) < 1e-12,
          str(_binom_two_sided_p(5, 0)))
    check("mcnemar_equal", abs(_binom_two_sided_p(10, 10) - 1.0) < 1e-12)
    pm = paired_mcnemar([1, 1, 0, 0], [1, 0, 1, 0], do_ci=False)
    check("paired_mcnemar", pm["b_a_only"] == 1 and pm["c_b_only"] == 1
          and abs(pm["delta_pp"]) < 1e-12 and abs(pm["p_exact"] - 1.0) < 1e-12)

    # BH / Holm
    import numpy as np
    p = [0.01, 0.04, 0.03]
    qb = bh_adjust(p)
    check("bh", np.allclose(qb, [0.03, 0.04, 0.04]), str(qb))
    qh = holm_adjust(p)
    check("holm", np.allclose(qh, [0.03, 0.06, 0.06]), str(qh))

    # Bootstrap deterministic
    okA = np.array([1, 1, 0, 0, 1, 0, 1, 0] * 10)
    okB = np.array([1, 0, 1, 0, 0, 0, 1, 1] * 10)
    c1 = paired_bootstrap_ci(okA, okB)
    c2 = paired_bootstrap_ci(okA, okB)
    check("bootstrap_det", c1 == c2 and c1[0] <= c1[1])

    # Sign flip exact / cluster methods
    d = np.array([1, 1], dtype=np.int64)
    check("signflip_2", abs(sign_flip_p(d) - 0.5) < 1e-12, str(sign_flip_p(d)))
    d0 = np.array([1, -1], dtype=np.int64)
    check("signflip_zero", abs(sign_flip_p(d0) - 1.0) < 1e-12)
    cs = cluster_sensitivity(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]),
                             ["a", "b", "c", "d"])
    check("cluster_k_eq_n", cs["p_method"] == "exact_mcnemar_k_eq_n"
          and cs["n_clusters"] == 4 and cs["p_perm"] == 1.0)
    cs2 = cluster_sensitivity(np.array([1, 1, 0, 0, 1, 0]), np.array([1, 0, 1, 0, 0, 1]),
                              ["g1", "g1", "g2", "g2", "g3", "g3"])
    check("cluster_small_k", cs2["p_method"] == "exact_enum_2k" and cs2["n_clusters"] == 3)

    # Row validation / option cleaning helpers (no laya needed)
    row = {"qtype": "choice", "question": "Q?", "state": "S", "label": 0,
           "options": [{"id": "A", "description": "A) alpha"}, {"id": "B", "description": "B) beta"}]}
    check("validate_ok", validate_db_row(row) == [])
    row_bad = dict(row, label=True)
    check("validate_bool_label", "label" in validate_db_row(row_bad))
    check("clean_opt", clean_option_text({"id": "A", "description": "A: alpha"}) == "alpha")
    check("noul_yesno", noul_flag({"id": "yes", "description": "Yes"}) is True
          and noul_flag({"id": "no", "description": "No"}) is False)

    # Rank proof validation
    good = [
        {"rank": 0, "local_rank": 0, "device_index": 0, "device_name": "Tesla T4",
         "world_size": 2, "device_count": 2, "peak_allocated_mb": 100.0,
         "counts": {"dev": 10, "test": 20}},
        {"rank": 1, "local_rank": 1, "device_index": 1, "device_name": "Tesla T4",
         "world_size": 2, "device_count": 2, "peak_allocated_mb": 101.0,
         "counts": {"dev": 5, "test": 10}},
    ]
    ok = True
    try:
        validate_rank_proofs(good, {"dev": 15, "test": 30})
    except Exception as e:
        ok = False
    check("rank_proof_valid", ok)
    bad_tests = [
        ("one_gpu", [good[0]]),
        ("same_device", [dict(good[0]), dict(good[1], device_index=0, local_rank=0, rank=0)]),
        ("zero_peak", [dict(good[0], peak_allocated_mb=0.0), good[1]]),
        ("zero_count", [dict(good[0], counts={"dev": 0, "test": 20}),
                        dict(good[1], counts={"dev": 15, "test": 10})]),
    ]
    for nm, payload in bad_tests:
        raised = False
        try:
            validate_rank_proofs(payload, {"dev": 15, "test": 30})
        except Exception:
            raised = True
        check("rank_proof_reject_" + nm, raised)

    # Reference alignment check (when reference csv is available)
    ref_csv = args.ref_test_csv
    if ref_csv is None and args.ref_dir:
        try:
            refs = resolve_ref_paths(args.ref_dir)
            ref_csv = refs["test_csv"]
            if args.check_ref_artifacts:
                rc = check_reference_artifacts(refs)
                check("ref_artifacts", rc["manifest_baris_item"]["test"] == 21399)
        except Exception as e:
            check("ref_resolve", False, str(e))
    if ref_csv:
        ref_rows = load_ref_test_csv(ref_csv)
        mock_items = []
        for r in ref_rows:
            v = _ref_to_align_view(r)
            mock_items.append({"id": v["id"], "family": v["family"], "part": v["part"],
                               "qtype_name": v["qtype"], "soft_target": v["soft_target"],
                               "k": v["k"], "label": v["gold_label"]})
        al = verify_test_alignment(mock_items, ref_rows)
        check("alignment_ref_pass", al["rows"] == 21399 and al["status"] == "PASS")
        mut = [dict(x) for x in mock_items]
        mut[12345] = dict(mut[12345], k=int(mut[12345]["k"]) + 1 if int(mut[12345]["k"]) < 16 else 2)
        raised = False
        try:
            verify_test_alignment(mut, ref_rows)
        except RuntimeError as e:
            raised = "alignment mismatch at row 12345 field=k" in str(e)
        check("alignment_ref_detects_mismatch", raised)
        # Magic-byte detection: plain .dat and a mislabeled plain .csv.gz both load as text.
        _raw = Path(ref_csv).read_bytes()
        _plain = gzip.decompress(_raw) if is_gzip_file(ref_csv) else _raw
        with tempfile.TemporaryDirectory() as _td:
            _td = Path(_td)
            _dat = _td / "test-per-baris.dat"
            _dat.write_bytes(_plain)
            _mis = _td / "test-per-baris.csv.gz"
            _mis.write_bytes(_plain)
            check("ref_dat_plain_load", len(load_ref_test_csv(_dat)) == 21399)
            check("ref_gzip_magic_not_suffix", len(load_ref_test_csv(_mis)) == 21399)
    else:
        print("SKIP alignment_ref_pass (no --ref-dir/--ref-test-csv)")

    # Check ref test csv has unique ids
    if ref_csv:
        ref_rows = load_ref_test_csv(ref_csv)
        ids = [str(r["id"]) for r in ref_rows]
        check("ref_unique_ids", len(set(ids)) == 21399)
        if "correct_after_raw" in ref_rows[0]:
            n_ok = sum(1 for r in ref_rows if parse_bool(r["correct_after_raw"], "correct_after_raw"))
            check("ref_arm2_test_acc_0.7646", abs(n_ok / 21399 - 0.7646) < 5e-4,
                  "acc=%.6f" % (n_ok / 21399))

    if failures:
        raise RuntimeError("selftest FAILED (%d): %s" % (len(failures), failures))
    print("selftest PASS")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(description="Laya donor DecisionBank A1/A2 runner")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--work-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--ref-dir", default=None)
    p.add_argument("--ref-test-csv", default=None)
    p.add_argument("--db-dir", default=None)
    p.add_argument("--model-dir", default=None)
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--head-max-len", type=int, default=HEAD_MAX_LEN)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("eval-worker")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--head-max-len", type=int, default=HEAD_MAX_LEN)
    p.add_argument("--splits", default="dev,test")
    p.add_argument("--amp", type=int, default=1)
    p.add_argument("--arm2-ref-csv", default=None)
    p.set_defaults(func=cmd_eval_worker)

    p = sub.add_parser("ft-worker")
    p.add_argument("--config", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--init-ckpt", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--final-dir", required=True)
    p.add_argument("--result-json", required=True)
    p.add_argument("--progress-json", default=None)
    p.add_argument("--max-seconds", type=float, default=None)
    p.set_defaults(func=cmd_ft_worker)

    p = sub.add_parser("reload-gate")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--indices", default="0,1")
    p.add_argument("--max-len", type=int, default=MAX_LEN)
    p.add_argument("--head-max-len", type=int, default=HEAD_MAX_LEN)
    p.set_defaults(func=cmd_reload_gate)

    p = sub.add_parser("verify-eval")
    p.add_argument("--out", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--splits", default="dev,test")
    p.set_defaults(func=cmd_verify_eval)

    p = sub.add_parser("analyze")
    p.add_argument("--a2-dir", required=True)
    p.add_argument("--a1-dir", default=None)
    p.add_argument("--ref-dir", default=None)
    p.add_argument("--ref-test-csv", default=None)
    p.add_argument("--arm2-dev-file", default=None)
    p.add_argument("--allow-unverified", action="store_true",
                   help="analyze diagnostic only: allow missing/incomplete A1/A2 manifest, "
                        "records validation problems and sets claim_allowed=false")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("selftest")
    p.add_argument("--ref-dir", default=None)
    p.add_argument("--ref-test-csv", default=None)
    p.add_argument("--check-ref-artifacts", action="store_true")
    p.set_defaults(func=cmd_selftest)
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main() or 0)
