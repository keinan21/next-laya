#!/usr/bin/env python3
"""Phase-1 statistical hardening for fresh v3 comparison (deterministic).

Implements docs/06-sota-hardening-protocol.md sections 2.1-2.3:

  2.1 Cluster-robust sensitivity per cell and baseline:
      - cluster sign-flip permutation: when k = n (all clusters singleton)
        exact two-sided paired McNemar p = binomtest(b, b+c, 0.5).pvalue,
        which equals exact enumeration over all 2^k singleton sign flips;
        when k < n, exact all 2^k patterns when k <= 16, otherwise 20,000
        Monte Carlo sign flips, seed 20261228, with (count+1)/(n_perm+1)
        correction;
      - 95% cluster bootstrap CI for delta accuracy (4,000 resamples of
        clusters with replacement, seed 20261228);
      - BH and Holm correction within each baseline's 66-cell family.

  2.2 Truncation sensitivity:
      - complete-case (neither model truncated, both predictions valid)
        recomputation of accuracy/delta + exact two-sided McNemar + BH;
      - truncation crosstab strata (neither/arm2_only/base_only/both) with
        within-stratum delta when n >= 20;
      - Spearman across cells between truncation-rate difference and delta.

  2.3 Calibration and selective risk per cell and model (labeled rows only):
      - ECE 15-bin equal-width (laya.common.ece_score semantics; empty bins
        skipped), multiclass Brier mean sum((p - y)^2) using the supplied
        target distribution y, mean top-1 confidence;
      - coverage-risk at {0.5, 0.7, 0.8, 0.9, 1.0}: sort rows by confidence
        descending, ties by uid ascending; k = ceil(c * n); risk = 1 - acc(top-k);
      - AURC: sort rows by confidence descending, ties by uid ascending.
        With errors e_j in that order, points are (c_0, r_0) = (0, 0) and
        (c_k, r_k) = (k/n, sum_{j<=k} e_j / k) for k = 1..n. AURC is the
        trapezoidal area sum_{k=1}^n 0.5 * (r_{k-1} + r_k) * (1/n).

Inputs are read-only. Outputs are written only to the robustness output dir
(default results-summary/v3-fresh-compare/stats/robustness/). No other repo
file is modified. The analysis is computed twice in-process and the bytes of
all artifacts are compared before writing; hashes are recorded in
robustness_summary.json and summary.md.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
import pandas as pd
import scipy
from scipy import stats

MODELS = ["arm2-transfer", "laya-zs", "julia-zs", "bekko-zs"]
BASELINES = ["laya-zs", "julia-zs", "bekko-zs"]
MODEL_COL = {
    "arm2-transfer": "arm2",
    "laya-zs": "laya",
    "julia-zs": "julia",
    "bekko-zs": "bekko",
}
DATASETS = [
    "decisiongator",
    "liveqa_moderation",
    "tamarillo_refusal",
    "chris0035_enterprise",
    "delvix_cyber",
    "tamarillo_routing",
]
EXPECTED_ROWS = 29284
EXPECTED_LABELED = 29194
EXPECTED_CELLS = 66
EXPECTED_N_DATASETS = 6
ACC_MATCH_TOL = 1e-6
SEED = 20261228
N_PERM = 20000
N_BOOT = 4000
COVERAGES = [0.5, 0.7, 0.8, 0.9, 1.0]

# Documented cluster keys from docs/06 §2.1.
DOC_CLUSTER_KEYS = {
    "decisiongator": "meta.group",
    "liveqa_moderation": "meta.session_id",
    "tamarillo_refusal": "meta.pair_id",
    "chris0035_enterprise": "meta.case_id",
    "delvix_cyber": "meta.case_id",
    "tamarillo_routing": "uid",
}


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def iter_pred_lines(pred_dir: str, model: str, zip_path: str | None):
    preds_dir = os.path.join(pred_dir, f"zs-{model}", "preds")
    files = sorted(glob.glob(os.path.join(preds_dir, "pred_rank*.jsonl")))
    if files:
        for f in files:
            with open(f, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        yield line
        return
    if zip_path and os.path.exists(zip_path):
        prefix = f"results/zs-{model}/preds/pred_rank"
        with zipfile.ZipFile(zip_path) as zf:
            members = sorted(
                n for n in zf.namelist()
                if n.startswith(prefix) and n.endswith(".jsonl")
            )
            if not members:
                raise FileNotFoundError(
                    f"No prediction files for {model} in {preds_dir} or {zip_path}"
                )
            for name in members:
                with zf.open(name) as fh:
                    for raw in fh:
                        line = raw.decode("utf-8").strip()
                        if line:
                            yield line
        return
    raise FileNotFoundError(
        f"Predictions for {model} not found in {preds_dir}"
        + (f" and zip fallback {zip_path} absent" if zip_path else "")
    )


def load_predictions(pred_dir: str, zip_path: str | None):
    """Mirror stat_fresh_compare.load_predictions validation and schema checks.

    Each row is reduced to (dataset, split, task, label_index, truncated,
    ok, conf, brier) after validating probs/target availability for labeled rows.
    """
    records = {}
    meta_by_model = {}
    for model in MODELS:
        recs = {}
        n_rows = 0
        n_labeled = 0
        n_skipped = 0
        n_errors = 0
        n_truncated = 0
        cells = set()
        for line in iter_pred_lines(pred_dir, model, zip_path):
            d = json.loads(line)
            n_rows += 1
            uid = d["uid"]
            if uid in recs:
                raise AssertionError(f"{model}: duplicate UID {uid}")
            ds, split, task = d["dataset"], d["split"], d["task"]
            label = d.get("label_index")
            trunc = bool(d.get("truncated"))
            if d.get("skipped"):
                n_skipped += 1
            if d.get("error") is not None:
                n_errors += 1
            if trunc:
                n_truncated += 1
            cells.add((ds, split, task))
            if label is not None:
                n_labeled += 1
                probs = d.get("probs")
                if probs is None or len(probs) == 0:
                    raise AssertionError(f"{model}: missing probs at {uid}")
                p = np.asarray(probs, dtype=float)
                if p.ndim != 1 or p.size == 0:
                    raise AssertionError(f"{model}: invalid probs shape at {uid}")
                pred = int(np.argmax(p))
                ok = 1 if pred == int(label) else 0
                conf = float(p[pred])
                tgt = d.get("target")
                if tgt is None:
                    raise AssertionError(f"{model}: missing target at {uid}")
                t = np.asarray(tgt, dtype=float)
                if t.shape != p.shape:
                    raise AssertionError(f"{model}: target/probs shape mismatch at {uid}")
                brier = float(np.sum((p - t) ** 2))
            else:
                ok = None
                conf = None
                brier = None
            recs[uid] = (ds, split, task, label, trunc, ok, conf, brier)
        if n_rows != EXPECTED_ROWS:
            raise AssertionError(f"{model}: rows={n_rows}, expected {EXPECTED_ROWS}")
        if n_labeled != EXPECTED_LABELED:
            raise AssertionError(
                f"{model}: labeled={n_labeled}, expected {EXPECTED_LABELED}"
            )
        if len(cells) != EXPECTED_CELLS:
            raise AssertionError(f"{model}: cells={len(cells)}, expected {EXPECTED_CELLS}")
        if n_skipped != 0:
            raise AssertionError(f"{model}: skipped={n_skipped}, expected 0")
        if n_errors != 0:
            raise AssertionError(f"{model}: errors={n_errors}, expected 0")
        records[model] = recs
        meta_by_model[model] = {
            "rows": int(n_rows),
            "labeled": int(n_labeled),
            "cells": int(len(cells)),
            "skipped": int(n_skipped),
            "errors": int(n_errors),
            "truncated": int(n_truncated),
        }

    ref_model = MODELS[0]
    ref = records[ref_model]
    ref_uids = set(ref)
    if len(ref_uids) != EXPECTED_ROWS:
        raise AssertionError(f"{ref_model}: unique UIDs={len(ref_uids)}")
    for model in MODELS[1:]:
        other = records[model]
        if set(other) != ref_uids:
            only_ref = len(ref_uids - set(other))
            only_other = len(set(other) - ref_uids)
            raise AssertionError(
                f"UID set mismatch {ref_model} vs {model}: "
                f"{only_ref} only in {ref_model}, {only_other} only in {model}"
            )
        for uid in ref_uids:
            a, b = ref[uid], other[uid]
            if a[3] != b[3]:
                raise AssertionError(
                    f"label_index mismatch at {uid}: {a[3]} vs {b[3]}"
                )
            if a[:3] != b[:3]:
                raise AssertionError(
                    f"cell mismatch at {uid}: {a[:3]} vs {b[:3]}"
                )
    return records, meta_by_model


def load_manifests(manifest_dir: str):
    paths = sorted(glob.glob(os.path.join(manifest_dir, "*.jsonl")))
    if not paths:
        raise FileNotFoundError(f"No manifest jsonl files in {manifest_dir}")
    rows = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                uid = d["uid"]
                if uid in rows:
                    raise AssertionError(f"duplicate manifest UID {uid}")
                meta = d.get("meta") or {}
                rows[uid] = {
                    "dataset": d["dataset"],
                    "split": d["split"],
                    "task": d["task"],
                    "label_index": d.get("label_index"),
                    "group": meta.get("group"),
                    "session_id": meta.get("session_id"),
                    "pair_id": meta.get("pair_id"),
                    "case_id": meta.get("case_id"),
                    "topic": meta.get("topic"),
                }
    if len(rows) != EXPECTED_ROWS:
        raise AssertionError(
            f"manifest rows={len(rows)}, expected {EXPECTED_ROWS}"
        )
    return rows


def _is_missing(v) -> bool:
    return v is None or (isinstance(v, str) and v == "")


def resolve_clusters(manifest_rows, records):
    """Resolve cluster values per UID and document any docs/06 discrepancy."""
    by_cell = defaultdict(list)
    for uid, m in manifest_rows.items():
        by_cell[(m["dataset"], m["split"], m["task"])].append(uid)

    cluster_value = {}
    cluster_key_label = {}
    discrepancies = []

    for cell in sorted(by_cell):
        ds, split, task = cell
        uids = sorted(by_cell[cell])
        ms = [manifest_rows[u] for u in uids]

        if ds == "decisiongator":
            vals = [m["group"] for m in ms]
            key_label = "meta.group"
        elif ds == "liveqa_moderation":
            vals = [m["session_id"] for m in ms]
            key_label = "meta.session_id"
        elif ds in ("chris0035_enterprise", "delvix_cyber"):
            vals = [m["case_id"] for m in ms]
            key_label = "meta.case_id"
        elif ds == "tamarillo_routing":
            vals = list(uids)
            key_label = "uid"
        elif ds == "tamarillo_refusal":
            pair_vals = [m["pair_id"] for m in ms]
            n_missing_pair = sum(_is_missing(v) for v in pair_vals)
            if n_missing_pair == 0:
                vals = pair_vals
                key_label = "meta.pair_id"
            elif n_missing_pair == len(ms) and split == "phi4_disclaimer_stress":
                topic_vals = [m["topic"] for m in ms]
                if any(_is_missing(v) for v in topic_vals):
                    raise AssertionError(
                        f"tamarillo_refusal {split} fallback meta.topic missing/empty"
                    )
                vals = topic_vals
                key_label = "meta.topic"
                size_dist = Counter(str(v) for v in vals)
                dist = Counter(size_dist.values())
                discrepancies.append({
                    "dataset": ds,
                    "split": split,
                    "task": task,
                    "documented_cluster_key": "meta.pair_id",
                    "issue": (
                        "meta.pair_id is null for every row in this split/cell, "
                        "contradicting docs/06 §2.1 cluster-key table"
                    ),
                    "n_rows_total": int(len(ms)),
                    "n_labeled_rows": int(sum(m["label_index"] is not None for m in ms)),
                    "n_missing_meta_pair_id": int(n_missing_pair),
                    "fallback_cluster_key": "meta.topic",
                    "n_rows_using_fallback": int(len(ms)),
                    "n_clusters_with_fallback": int(len(size_dist)),
                    "cluster_size_distribution": {
                        str(k): int(v) for k, v in sorted(dist.items())
                    },
                    "decision": (
                        "Use meta.topic (shared scenario/topic) for this cell only; "
                        "all other tamarillo_refusal cells keep meta.pair_id."
                    ),
                })
            else:
                raise AssertionError(
                    f"Missing/empty meta.pair_id in {ds} {split} {task}: "
                    f"{n_missing_pair}/{len(ms)} rows"
                )
        else:
            raise AssertionError(f"Unexpected dataset in manifests: {ds}")

        for u, v in zip(uids, vals):
            if _is_missing(v):
                raise AssertionError(
                    f"Missing/empty cluster key {key_label} in {cell} at uid={u}"
                )
            cluster_value[u] = str(v)
        cluster_key_label[cell] = key_label

    return cluster_value, cluster_key_label, discrepancies


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def bh_adjust(pvals):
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


def exact_mcnemar_p(b, c):
    """Two-sided exact paired McNemar p for discordant counts (b, c)."""
    b = int(b)
    c = int(c)
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(b, b + c, 0.5).pvalue)


def sign_flip_p(d, rng):
    """Two-sided cluster sign-flip p-value for S = sum_i d_i."""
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
    nz = d[d != 0].astype(np.int32)
    cnt = 0
    done = 0
    while done < N_PERM:
        b = min(2000, N_PERM - done)
        bits = rng.integers(0, 2, size=(b, len(nz)), dtype=np.int8)
        sums = 2 * (bits.astype(np.int32) @ nz) - int(nz.sum())
        cnt += int(np.sum(np.abs(sums) >= obs))
        done += b
    return float((cnt + 1) / (N_PERM + 1))


def cluster_bootstrap_ci(d, n_c, rng):
    """95% percentile CI for 100*sum(d)/sum(n_c) resampling clusters."""
    d = np.asarray(d, dtype=np.int64)
    n_c = np.asarray(n_c, dtype=np.int64)
    k = len(d)
    point = float(100.0 * d.sum() / n_c.sum())
    if k == 1:
        return point, point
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


def ece15(conf, correct):
    """ECE 15 equal-width bins; laya.common.ece_score / fresh_compare semantics."""
    conf = np.asarray(conf, dtype=float)
    correct = np.asarray(correct, dtype=float)
    n = len(conf)
    if n == 0:
        return float("nan")
    bins = 15
    edges = [i / bins for i in range(bins + 1)]
    e = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt:
            mc = float(conf[mask].mean())
            my = float(correct[mask].mean())
            e += (cnt / n) * abs(mc - my)
    return float(e)


def ceil_cov(c, n):
    return int(math.ceil(Fraction(str(c)) * n))


# ---------------------------------------------------------------------------
# Input assembly
# ---------------------------------------------------------------------------

def prepare_inputs(args):
    records, meta_by_model = load_predictions(args.pred_dir, args.zip)
    manifest_rows = load_manifests(args.manifests_dir)

    ref = records[MODELS[0]]
    if set(manifest_rows) != set(ref):
        raise AssertionError(
            "Manifest UID set differs from prediction UID set: "
            f"{len(manifest_rows)} vs {len(ref)}"
        )
    for uid, m in manifest_rows.items():
        r = ref[uid]
        if (m["dataset"], m["split"], m["task"]) != r[:3]:
            raise AssertionError(f"Manifest cell mismatch at {uid}")
        if m["label_index"] != r[3]:
            raise AssertionError(
                f"Manifest label mismatch at {uid}: {m['label_index']} vs {r[3]}"
            )

    cluster_value, cluster_key_label, discrepancies = resolve_clusters(
        manifest_rows, records
    )
    if len(discrepancies) == 0:
        pass

    # All-row inventory by model and dataset (all rows vs labeled rows)
    all_uids = sorted(ref.keys())
    inventory = {}
    for model in MODELS:
        recs = records[model]
        per_ds = {
            ds: {"rows": 0, "labeled": 0, "truncated_rows": 0,
                 "truncated_labeled": 0}
            for ds in DATASETS
        }
        for uid in all_uids:
            ds, split, task, label, trunc, ok, conf, brier = recs[uid]
            slot = per_ds[ds]
            slot["rows"] += 1
            if label is not None:
                slot["labeled"] += 1
            if trunc:
                slot["truncated_rows"] += 1
                if label is not None:
                    slot["truncated_labeled"] += 1
        tot_rows = sum(v["rows"] for v in per_ds.values())
        tot_lab = sum(v["labeled"] for v in per_ds.values())
        tot_tr = sum(v["truncated_rows"] for v in per_ds.values())
        tot_trl = sum(v["truncated_labeled"] for v in per_ds.values())
        inventory[model] = {
            "rows": int(tot_rows),
            "labeled": int(tot_lab),
            "unlabeled": int(tot_rows - tot_lab),
            "truncated_rows": int(tot_tr),
            "truncated_labeled": int(tot_trl),
            "truncated_rate_all_rows": float(tot_tr / tot_rows),
            "truncated_rate_labeled_rows": float(tot_trl / tot_lab),
            "by_dataset": {
                ds: {
                    "rows": int(v["rows"]),
                    "labeled": int(v["labeled"]),
                    "truncated_rows": int(v["truncated_rows"]),
                    "truncated_labeled": int(v["truncated_labeled"]),
                    "truncated_rate_all_rows": (
                        float(v["truncated_rows"] / v["rows"]) if v["rows"] else None
                    ),
                    "truncated_rate_labeled_rows": (
                        float(v["truncated_labeled"] / v["labeled"])
                        if v["labeled"] else None
                    ),
                }
                for ds, v in per_ds.items()
            },
        }

    # Build labeled-row dataframe
    cols = [
        "uid", "dataset", "split", "task", "label", "cluster_value",
    ]
    for m in MODELS:
        c = MODEL_COL[m]
        cols += [f"ok_{c}", f"conf_{c}", f"brier_{c}", f"trunc_{c}"]
    data = {c: [] for c in cols}
    for uid in all_uids:
        r = ref[uid]
        if r[3] is None:
            continue
        ds, split, task, label = r[0], r[1], r[2], r[3]
        data["uid"].append(uid)
        data["dataset"].append(ds)
        data["split"].append(split)
        data["task"].append(task)
        data["label"].append(int(label))
        data["cluster_value"].append(cluster_value[uid])
        for m in MODELS:
            c = MODEL_COL[m]
            rr = records[m][uid]
            data[f"ok_{c}"].append(int(rr[5]))
            data[f"conf_{c}"].append(float(rr[6]))
            data[f"brier_{c}"].append(float(rr[7]))
            data[f"trunc_{c}"].append(bool(rr[4]))

    df = pd.DataFrame({k: np.asarray(v) for k, v in data.items()})
    df = df.sort_values(["dataset", "split", "task", "uid"], kind="mergesort")
    df = df.reset_index(drop=True)
    if len(df) != EXPECTED_LABELED:
        raise AssertionError(f"labeled rows={len(df)}, expected {EXPECTED_LABELED}")
    cells = sorted(set(zip(df["dataset"], df["split"], df["task"])))
    if len(cells) != EXPECTED_CELLS:
        raise AssertionError(f"cells={len(cells)}, expected {EXPECTED_CELLS}")

    existing_path = os.path.join(args.stats_dir, "cell_tests.csv")
    existing_df = pd.read_csv(existing_path)
    if len(existing_df) != EXPECTED_CELLS * len(BASELINES):
        raise AssertionError(
            f"existing cell_tests rows={len(existing_df)}, expected "
            f"{EXPECTED_CELLS * len(BASELINES)}"
        )
    with open(os.path.join(args.stats_dir, "summary.json"), "r", encoding="utf-8") as fh:
        existing_summary = json.load(fh)

    # Optional calibration semantics validation against committed metrics
    metrics_dfs = {}
    metrics_roots = [args.stats_dir, os.path.dirname(os.path.abspath(args.stats_dir))]
    for m in MODELS:
        p = None
        for root in metrics_roots:
            cand = os.path.join(root, f"zs-{m}-metrics.csv")
            if os.path.exists(cand):
                p = cand
                break
        if p is not None:
            md = pd.read_csv(p)
            mode = "transfer" if m == "arm2-transfer" else "zs"
            metrics_dfs[m] = md[md["mode"] == mode].copy()
        else:
            metrics_dfs[m] = None

    return {
        "records_meta": meta_by_model,
        "manifest_rows": manifest_rows,
        "cluster_key_label": cluster_key_label,
        "discrepancies": discrepancies,
        "inventory": inventory,
        "df": df,
        "cells": cells,
        "existing_df": existing_df,
        "existing_summary": existing_summary,
        "metrics_dfs": metrics_dfs,
    }


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def sort_like_existing(df):
    base_order = {b: i for i, b in enumerate(BASELINES)}
    tmp = df.copy()
    tmp["_base_order"] = tmp["baseline"].map(base_order)
    out = tmp.sort_values(
        ["dataset", "task", "split", "_base_order"], kind="mergesort"
    ).drop(columns=["_base_order"]).reset_index(drop=True)
    return out


def compute_analysis(inputs):
    df = inputs["df"]
    cells = inputs["cells"]
    existing_df = inputs["existing_df"]
    cluster_key_label = inputs["cluster_key_label"]

    # Cell index groups
    groups = {
        k: np.asarray(v, dtype=np.int64)
        for k, v in df.groupby(["dataset", "split", "task"], sort=True).indices.items()
    }
    if sorted(groups.keys()) != cells:
        raise AssertionError("cell group keys mismatch")

    # Existing map
    existing_map = {}
    for _, row in existing_df.iterrows():
        key = (row["dataset"], row["split"], row["task"], row["baseline"])
        if key in existing_map:
            raise AssertionError(f"duplicate existing cell key {key}")
        existing_map[key] = row

    # --- Validation: recomputed accuracy and joint counts vs existing stats ---
    max_acc_diff = 0.0
    per_model_acc_diff = {m: 0.0 for m in MODELS}
    for cell in cells:
        idx = groups[cell]
        n = len(idx)
        ok = {
            m: df[f"ok_{MODEL_COL[m]}"].to_numpy()[idx].astype(bool)
            for m in MODELS
        }
        for base in BASELINES:
            key = (cell[0], cell[1], cell[2], base)
            if key not in existing_map:
                raise AssertionError(f"existing cell_tests missing {key}")
            erow = existing_map[key]
            if int(erow["n"]) != n:
                raise AssertionError(
                    f"n mismatch at {key}: existing {int(erow['n'])} vs {n}"
                )
            acc_arm = float(ok["arm2-transfer"].mean())
            acc_base = float(ok[base].mean())
            for m, acc in (("arm2-transfer", acc_arm), (base, acc_base)):
                diff = abs(acc - float(erow["acc_arm2" if m == "arm2-transfer" else "acc_base"]))
                per_model_acc_diff[m] = max(per_model_acc_diff[m], diff)
                max_acc_diff = max(max_acc_diff, diff)
                if diff > ACC_MATCH_TOL:
                    raise AssertionError(
                        f"Recomputed accuracy differs from existing stats at {key} "
                        f"model={m}: diff={diff:.3e} > {ACC_MATCH_TOL:.1e}"
                    )
            a = int(np.sum(ok["arm2-transfer"] & ok[base]))
            b = int(np.sum(ok["arm2-transfer"] & ~ok[base]))
            c = int(np.sum(~ok["arm2-transfer"] & ok[base]))
            d = int(np.sum(~ok["arm2-transfer"] & ~ok[base]))
            for name, val in (
                ("a_both_correct", a), ("b_arm2_only", b),
                ("c_base_only", c), ("d_neither", d),
            ):
                if int(erow[name]) != val:
                    raise AssertionError(
                        f"Joint count {name} mismatch at {key}: "
                        f"existing {int(erow[name])} vs {val}"
                    )
    if max_acc_diff > ACC_MATCH_TOL:
        raise AssertionError(
            f"Overall max accuracy diff {max_acc_diff:.3e} > {ACC_MATCH_TOL:.1e}"
        )

    # --- 2.1 Cluster-robust sensitivity ---
    cluster_rows = []
    for ci, cell in enumerate(cells):
        idx = groups[cell]
        n = len(idx)
        arm_ok = df["ok_arm2"].to_numpy()[idx].astype(bool)
        cvals = df["cluster_value"].to_numpy()[idx]
        uniq, inv = np.unique(cvals, return_inverse=True)
        k = len(uniq)
        n_c = np.bincount(inv, minlength=k).astype(np.int64)
        key_label = cluster_key_label[cell]
        for bi, base in enumerate(BASELINES):
            base_ok = df[f"ok_{MODEL_COL[base]}"].to_numpy()[idx].astype(bool)
            x = arm_ok.astype(np.int64) - base_ok.astype(np.int64)
            d = np.bincount(inv, weights=x, minlength=k)
            d = np.rint(d).astype(np.int64)
            obs = int(d.sum())
            delta_pp = 100.0 * obs / n
            if k == n:
                # All clusters are singletons: exact sign-flip enumeration over
                # 2^k patterns reduces to exact two-sided paired McNemar on the
                # discordant pairs (b, c).
                b_cnt = int(np.sum(arm_ok & ~base_ok))
                c_cnt = int(np.sum(~arm_ok & base_ok))
                p_perm = exact_mcnemar_p(b_cnt, c_cnt)
                p_method = "exact_mcnemar_k_eq_n"
            else:
                rng_perm = np.random.default_rng([SEED, 101, ci, bi])
                p_perm = sign_flip_p(d, rng_perm)
                p_method = "exact_enum_2k" if k <= 16 else "mc_20000_plus1"
            rng_boot = np.random.default_rng([SEED, 102, ci, bi])
            ci_lo, ci_hi = cluster_bootstrap_ci(d, n_c, rng_boot)
            cluster_rows.append({
                "dataset": cell[0],
                "split": cell[1],
                "task": cell[2],
                "baseline": base,
                "n": int(n),
                "n_clusters": int(k),
                "cluster_key": key_label,
                "delta_pp": float(delta_pp),
                "ci_low_pp": float(ci_lo),
                "ci_high_pp": float(ci_hi),
                "p_perm": float(p_perm),
                "p_method": p_method,
                "q_bh": np.nan,
                "q_holm": np.nan,
                "n_nonzero_clusters": int(np.sum(d != 0)),
            })
    cluster_df = pd.DataFrame(cluster_rows)
    bh_scipy_max_diff = 0.0
    for base in BASELINES:
        mask = (cluster_df["baseline"] == base).to_numpy()
        pvals = cluster_df.loc[mask, "p_perm"].to_numpy()
        q = bh_adjust(pvals)
        qh = holm_adjust(pvals)
        qs = np.asarray(stats.false_discovery_control(pvals, method="bh"), dtype=float)
        diff = float(np.max(np.abs(q - qs))) if len(pvals) else 0.0
        bh_scipy_max_diff = max(bh_scipy_max_diff, diff)
        if diff > 1e-12:
            raise AssertionError(
                f"bh_adjust mismatch vs scipy false_discovery_control for {base}: {diff}"
            )
        cluster_df.loc[mask, "q_bh"] = q
        cluster_df.loc[mask, "q_holm"] = qh
    cluster_df["sig_bh"] = cluster_df["q_bh"] < 0.05
    cluster_df["sig_holm"] = cluster_df["q_holm"] < 0.05
    if len(cluster_df) != EXPECTED_CELLS * len(BASELINES):
        raise AssertionError(f"cluster rows={len(cluster_df)}")
    cluster_out = sort_like_existing(
        cluster_df[[
            "dataset", "split", "task", "baseline", "n", "n_clusters",
            "cluster_key", "delta_pp", "ci_low_pp", "ci_high_pp",
            "p_perm", "p_method", "q_bh", "q_holm", "n_nonzero_clusters",
        ]]
    )

    cluster_per_baseline = {}
    for base in BASELINES:
        sub = cluster_df[cluster_df["baseline"] == base]
        sig = sub[sub["sig_bh"]]
        sig_h = sub[sub["sig_holm"]]
        ref = inputs["existing_summary"]["baseline_results"][base]
        cluster_per_baseline[base] = {
            "n_cells": int(len(sub)),
            "row_level_n_sig_bh": int(ref["n_sig_bh"]),
            "row_level_n_sig_bh_positive": int(ref["n_sig_bh_positive"]),
            "row_level_n_sig_bh_negative": int(ref["n_sig_bh_negative"]),
            "cluster_n_sig_bh": int(len(sig)),
            "cluster_n_sig_bh_positive": int((sig["delta_pp"] > 0).sum()),
            "cluster_n_sig_bh_negative": int((sig["delta_pp"] < 0).sum()),
            "cluster_n_sig_holm": int(len(sig_h)),
            "cluster_n_sig_holm_positive": int((sig_h["delta_pp"] > 0).sum()),
            "cluster_n_sig_holm_negative": int((sig_h["delta_pp"] < 0).sum()),
            "n_cells_clusters_eq_n": int((sub["n_clusters"] == sub["n"]).sum()),
            "n_cells_clusters_lt_n": int((sub["n_clusters"] < sub["n"]).sum()),
            "p_method_counts": {
                str(k): int(v)
                for k, v in sub["p_method"].value_counts().sort_index().items()
            },
            "min_clusters": int(sub["n_clusters"].min()),
            "max_clusters": int(sub["n_clusters"].max()),
        }

    # --- 2.2 Truncation sensitivity ---
    cc_rows = []
    cross_rows = []
    for ci, cell in enumerate(cells):
        idx = groups[cell]
        sub_idx = idx
        n_orig = len(sub_idx)
        arm_ok_all = df["ok_arm2"].to_numpy()[sub_idx].astype(bool)
        arm_tr_all = df["trunc_arm2"].to_numpy()[sub_idx].astype(bool)
        for bi, base in enumerate(BASELINES):
            bcol = MODEL_COL[base]
            base_ok_all = df[f"ok_{bcol}"].to_numpy()[sub_idx].astype(bool)
            base_tr_all = df[f"trunc_{bcol}"].to_numpy()[sub_idx].astype(bool)
            key = (cell[0], cell[1], cell[2], base)
            erow = existing_map[key]
            orig_delta = float(erow["delta_pp"])
            orig_q = float(erow["q_bh"])
            orig_sig = bool(erow["sig_bh"])

            # complete-case
            keep = (~arm_tr_all) & (~base_tr_all)
            n = int(keep.sum())
            arm_ok = arm_ok_all[keep]
            base_ok = base_ok_all[keep]
            a = int(np.sum(arm_ok & base_ok))
            b = int(np.sum(arm_ok & ~base_ok))
            c = int(np.sum(~arm_ok & base_ok))
            d = int(np.sum(~arm_ok & ~base_ok))
            assert a + b + c + d == n
            if n > 0:
                acc_arm = float(arm_ok.mean())
                acc_base = float(base_ok.mean())
                delta_pp = 100.0 * (b - c) / n
            else:
                acc_arm = float("nan")
                acc_base = float("nan")
                delta_pp = float("nan")
            n_disc = b + c
            p_mc = exact_mcnemar_p(b, c)
            cc_rows.append({
                "dataset": cell[0],
                "split": cell[1],
                "task": cell[2],
                "baseline": base,
                "n_orig": int(n_orig),
                "n": int(n),
                "n_excluded_trunc": int(n_orig - n),
                "acc_arm2": acc_arm,
                "acc_base": acc_base,
                "delta_pp": float(delta_pp),
                "a_both_correct": int(a),
                "b_arm2_only": int(b),
                "c_base_only": int(c),
                "d_neither": int(d),
                "mcnemar_p": float(p_mc),
                "q_bh": np.nan,
                "sig_bh": False,
                "orig_delta_pp": orig_delta,
                "orig_q_bh": orig_q,
                "orig_sig_bh": orig_sig,
            })

            # crosstab strata
            both = arm_tr_all & base_tr_all
            arm_only = arm_tr_all & ~base_tr_all
            base_only = ~arm_tr_all & base_tr_all
            neither = ~arm_tr_all & ~base_tr_all

            def stratum(mask):
                nn = int(mask.sum())
                if nn >= 20:
                    dlt = 100.0 * (
                        float(arm_ok_all[mask].sum()) - float(base_ok_all[mask].sum())
                    ) / nn
                    return nn, float(dlt)
                return nn, float("nan")

            n_nei, d_nei = stratum(neither)
            n_armo, d_armo = stratum(arm_only)
            n_baseo, d_baseo = stratum(base_only)
            n_both, d_both = stratum(both)
            assert n_nei + n_armo + n_baseo + n_both == n_orig
            trunc_arm_n = int(arm_tr_all.sum())
            trunc_base_n = int(base_tr_all.sum())
            cross_rows.append({
                "dataset": cell[0],
                "split": cell[1],
                "task": cell[2],
                "baseline": base,
                "n_labeled": int(n_orig),
                "trunc_rate_arm2": float(trunc_arm_n / n_orig),
                "trunc_rate_base": float(trunc_base_n / n_orig),
                "trunc_rate_diff": float((trunc_arm_n - trunc_base_n) / n_orig),
                "delta_pp": orig_delta,
                "n_neither": int(n_nei),
                "n_arm2_only": int(n_armo),
                "n_base_only": int(n_baseo),
                "n_both": int(n_both),
                "delta_pp_neither": d_nei,
                "delta_pp_arm2_only": d_armo,
                "delta_pp_base_only": d_baseo,
                "delta_pp_both": d_both,
            })

    cc_df = pd.DataFrame(cc_rows)
    # BH within each baseline's 66-cell family
    for base in BASELINES:
        mask = (cc_df["baseline"] == base).to_numpy()
        pvals = cc_df.loc[mask, "mcnemar_p"].to_numpy()
        cc_df.loc[mask, "q_bh"] = bh_adjust(pvals)
    cc_df["sig_bh"] = cc_df["q_bh"] < 0.05
    cc_delta_arr = cc_df["delta_pp"].to_numpy(dtype=float)
    cc_orig_arr = cc_df["orig_delta_pp"].to_numpy(dtype=float)
    cc_df["sign_changed"] = np.where(
        np.isfinite(cc_delta_arr),
        np.sign(cc_delta_arr) != np.sign(cc_orig_arr),
        False,
    )
    if len(cc_df) != EXPECTED_CELLS * len(BASELINES):
        raise AssertionError(f"complete-case rows={len(cc_df)}")
    cc_out = sort_like_existing(cc_df)

    cross_df = pd.DataFrame(cross_rows)
    if len(cross_df) != EXPECTED_CELLS * len(BASELINES):
        raise AssertionError(f"crosstab rows={len(cross_df)}")
    cross_out = sort_like_existing(cross_df)

    cc_per_baseline = {}
    spearman = {}
    for base in BASELINES:
        sub = cc_df[cc_df["baseline"] == base]
        orig_sig = sub[sub["orig_sig_bh"]]
        still = orig_sig[orig_sig["sig_bh"]]
        lost = orig_sig[~orig_sig["sig_bh"]]
        new_sig = sub[(~sub["orig_sig_bh"]) & sub["sig_bh"]]
        sig_now = sub[sub["sig_bh"]]
        orig_neg = orig_sig[orig_sig["orig_delta_pp"] < 0]
        orig_neg_still = orig_neg[orig_neg["sig_bh"]]

        def _cell_rec(r, include_status=True):
            rec = {
                "dataset": r["dataset"],
                "split": r["split"],
                "task": r["task"],
                "orig_n": int(r["n_orig"]),
                "orig_delta_pp": float(r["orig_delta_pp"]),
                "orig_q_bh": float(r["orig_q_bh"]),
                "complete_case_n": int(r["n"]),
                "complete_case_delta_pp": (
                    None if not math.isfinite(float(r["delta_pp"]))
                    else float(r["delta_pp"])
                ),
                "complete_case_q_bh": (
                    None if not math.isfinite(float(r["q_bh"]))
                    else float(r["q_bh"])
                ),
                "complete_case_sig_bh": bool(r["sig_bh"]),
                "sign_changed": bool(r["sign_changed"]),
            }
            return rec

        zero_n = sub[sub["n"] == 0]
        cc_per_baseline[base] = {
            "n_cells": int(len(sub)),
            "n_cells_complete_case_n_zero": int(len(zero_n)),
            "complete_case_zero_n_cells": [
                {
                    "dataset": r["dataset"],
                    "split": r["split"],
                    "task": r["task"],
                    "orig_n": int(r["n_orig"]),
                    "n_excluded_trunc": int(r["n_excluded_trunc"]),
                }
                for _, r in zero_n.iterrows()
            ],
            "n_original_sig_bh": int(len(orig_sig)),
            "n_original_sig_bh_positive": int((orig_sig["orig_delta_pp"] > 0).sum()),
            "n_original_sig_bh_negative": int((orig_sig["orig_delta_pp"] < 0).sum()),
            "n_still_sig_bh_among_original": int(len(still)),
            "n_still_sig_bh_among_original_positive": int(
                (still["delta_pp"] > 0).sum()
            ),
            "n_still_sig_bh_among_original_negative": int(
                (still["delta_pp"] < 0).sum()
            ),
            "n_lost_sig_bh": int(len(lost)),
            "n_newly_sig_bh": int(len(new_sig)),
            "n_total_sig_bh_complete_case": int(len(sig_now)),
            "n_total_sig_bh_complete_case_positive": int(
                (sig_now["delta_pp"] > 0).sum()
            ),
            "n_total_sig_bh_complete_case_negative": int(
                (sig_now["delta_pp"] < 0).sum()
            ),
            "n_sign_changes_all_cells": int(sub["sign_changed"].sum()),
            "n_sign_changes_originally_sig": int(orig_sig["sign_changed"].sum()),
            "n_original_sig_negative_cells": int(len(orig_neg)),
            "n_original_sig_negative_still_sig": int(len(orig_neg_still)),
            "lost_sig_cells": [_cell_rec(r) for _, r in lost.iterrows()],
            "newly_sig_cells": [_cell_rec(r) for _, r in new_sig.iterrows()],
            "sign_changed_cells": [
                _cell_rec(r) for _, r in sub[sub["sign_changed"]].iterrows()
            ],
            "originally_sig_cells": [
                _cell_rec(r) for _, r in orig_sig.iterrows()
            ],
            "originally_sig_negative_cells": [
                _cell_rec(r) for _, r in orig_neg.iterrows()
            ],
        }

        # Spearman across cells
        cross_sub = cross_df[cross_df["baseline"] == base]
        xs = cross_sub["trunc_rate_diff"].to_numpy(dtype=float)
        ys = cross_sub["delta_pp"].to_numpy(dtype=float)
        x_const = bool(np.all(xs == xs[0]))
        y_const = bool(np.all(ys == ys[0]))
        if x_const or y_const:
            rho = None
            pval = None
            note = "zero variance in " + (
                "both" if (x_const and y_const) else ("x" if x_const else "y")
            )
        else:
            res = stats.spearmanr(xs, ys)
            rho = float(res.statistic)
            pval = float(res.pvalue)
            if not math.isfinite(rho):
                rho = None
            if not math.isfinite(pval):
                pval = None
            note = "ok"
        spearman[base] = {
            "rho": rho,
            "p": pval,
            "n": int(len(cross_sub)),
            "zero_variance": bool(x_const or y_const),
            "note": note,
            "denominator": "labeled rows per cell; x = trunc_rate_arm2 - trunc_rate_baseline; y = delta_pp on all labeled rows",
        }

    # focused regression checks: Delvix recommended_action vs laya
    delvix_ra = []
    for _, r in cc_df[
        (cc_df["baseline"] == "laya-zs")
        & (cc_df["dataset"] == "delvix_cyber")
        & (cc_df["task"] == "recommended_action")
    ].sort_values("split", kind="mergesort").iterrows():
        delvix_ra.append({
            "dataset": r["dataset"],
            "split": r["split"],
            "task": r["task"],
            "baseline": r["baseline"],
            "orig_n": int(r["n_orig"]),
            "orig_delta_pp": float(r["orig_delta_pp"]),
            "orig_q_bh": float(r["orig_q_bh"]),
            "orig_sig_bh": bool(r["orig_sig_bh"]),
            "complete_case_n": int(r["n"]),
            "complete_case_acc_arm2": float(r["acc_arm2"]),
            "complete_case_acc_base": float(r["acc_base"]),
            "complete_case_delta_pp": (
                None if not math.isfinite(float(r["delta_pp"]))
                else float(r["delta_pp"])
            ),
            "complete_case_q_bh": (
                None if not math.isfinite(float(r["q_bh"]))
                else float(r["q_bh"])
            ),
            "complete_case_sig_bh": bool(r["sig_bh"]),
            "sign_changed": bool(r["sign_changed"]),
        })

    # crosstab totals per baseline (labeled rows)
    crosstab_totals = {}
    for base in BASELINES:
        sub = cross_df[cross_df["baseline"] == base]
        crosstab_totals[base] = {
            "n_labeled": int(sub["n_labeled"].sum()),
            "n_neither": int(sub["n_neither"].sum()),
            "n_arm2_only": int(sub["n_arm2_only"].sum()),
            "n_base_only": int(sub["n_base_only"].sum()),
            "n_both": int(sub["n_both"].sum()),
        }

    # --- 2.3 Calibration & selective risk ---
    cal_rows = []
    for cell in cells:
        idx = groups[cell]
        n = len(idx)
        uids = df["uid"].to_numpy()[idx]
        for model in MODELS:
            c = MODEL_COL[model]
            ok = df[f"ok_{c}"].to_numpy()[idx].astype(np.int64)
            conf = df[f"conf_{c}"].to_numpy()[idx].astype(float)
            brier = df[f"brier_{c}"].to_numpy()[idx].astype(float)
            ece = ece15(conf, ok)
            brier_mean = float(brier.mean())
            mean_conf = float(conf.mean())
            order = np.lexsort((uids, -conf))
            ok_s = ok[order]
            err = 1 - ok_s
            cum_err = np.cumsum(err)
            k_arr = np.arange(1, n + 1, dtype=np.int64)
            risk_prefix = cum_err / k_arr
            risks = {}
            for cov in COVERAGES:
                k = ceil_cov(cov, n)
                risks[cov] = float(cum_err[k - 1] / k)
            cov_full = np.concatenate(([0.0], k_arr / float(n)))
            risk_full = np.concatenate(([0.0], risk_prefix.astype(float)))
            aurc = float(np.sum(
                0.5 * (risk_full[1:] + risk_full[:-1]) *
                (cov_full[1:] - cov_full[:-1])
            ))
            row = {
                "dataset": cell[0],
                "split": cell[1],
                "task": cell[2],
                "model": model,
                "n": int(n),
                "ece_15bin": float(ece),
                "brier": brier_mean,
                "mean_confidence": mean_conf,
                "accuracy": float(ok.mean()),
                "aurc": aurc,
            }
            for cov in COVERAGES:
                row[f"risk_at_{cov}"] = risks[cov]
            cal_rows.append(row)

    cal_df = pd.DataFrame(cal_rows)
    if len(cal_df) != EXPECTED_CELLS * len(MODELS):
        raise AssertionError(f"calibration rows={len(cal_df)}")

    # Validate calibration semantics against committed per-cell metrics if present
    cal_metric_max_diff = {}
    if all(inputs["metrics_dfs"][m] is not None for m in MODELS):
        for model in MODELS:
            mdf = inputs["metrics_dfs"][model]
            if len(mdf) != EXPECTED_CELLS:
                raise AssertionError(
                    f"metrics rows for {model}={len(mdf)}, expected {EXPECTED_CELLS}"
                )
            mmap = {
                (r["dataset"], r["split"], r["task"]): r
                for _, r in mdf.iterrows()
            }
            sub = cal_df[cal_df["model"] == model]
            maxd = 0.0
            for _, r in sub.iterrows():
                key = (r["dataset"], r["split"], r["task"])
                if key not in mmap:
                    raise AssertionError(f"metrics missing cell {key} for {model}")
                mr = mmap[key]
                for col, mcol in (
                    ("ece_15bin", "ece"),
                    ("brier", "brier"),
                    ("mean_confidence", "mean_confidence"),
                    ("accuracy", "accuracy"),
                ):
                    d = abs(float(r[col]) - float(mr[mcol]))
                    maxd = max(maxd, d)
                    if d > 1e-6:
                        raise AssertionError(
                            f"Calibration {col} mismatch vs committed metrics "
                            f"{model} {key}: {r[col]} vs {mr[mcol]} (diff={d:.3e})"
                        )
            cal_metric_max_diff[model] = float(maxd)

    # Calibration summary per model (descriptive across cells, no pooled claims)
    per_model_cal = {}
    for model in MODELS:
        sub = cal_df[cal_df["model"] == model]
        rec = {
            "n_cells": int(len(sub)),
            "median_ece_15bin": float(sub["ece_15bin"].median()),
            "mean_ece_15bin": float(sub["ece_15bin"].mean()),
            "median_brier": float(sub["brier"].median()),
            "mean_brier": float(sub["brier"].mean()),
            "median_aurc": float(sub["aurc"].median()),
            "mean_aurc": float(sub["aurc"].mean()),
            "median_mean_confidence": float(sub["mean_confidence"].median()),
            "mean_accuracy_across_cells": float(sub["accuracy"].mean()),
        }
        for cov in COVERAGES:
            rec[f"median_risk_at_{cov}"] = float(sub[f"risk_at_{cov}"].median())
        per_model_cal[model] = rec

    # Per-cell W/T/L comparisons arm2 vs each baseline (lower is better)
    cal_compare = {}
    for base in BASELINES:
        a = cal_df[cal_df["model"] == "arm2-transfer"].set_index(
            ["dataset", "split", "task"]
        )
        b = cal_df[cal_df["model"] == base].set_index(
            ["dataset", "split", "task"]
        )
        order = sorted(set(a.index) & set(b.index))
        if len(order) != EXPECTED_CELLS:
            raise AssertionError(f"calibration alignment {base}: {len(order)}")
        metrics = ["ece_15bin", "brier", "aurc"] + [
            f"risk_at_{cov}" for cov in COVERAGES
        ]
        out_m = {}
        for metric in metrics:
            av = a.loc[order, metric].to_numpy(dtype=float)
            bv = b.loc[order, metric].to_numpy(dtype=float)
            diff = av - bv
            ties = int(np.sum(np.abs(diff) <= 1e-12))
            wins = int(np.sum(diff < -1e-12))
            losses = int(np.sum(diff > 1e-12))
            out_m[metric] = {
                "wins_arm2": wins,
                "ties": ties,
                "losses_arm2": losses,
                "n_cells": int(len(order)),
            }
        cal_compare[base] = out_m

    # Cross-cell Spearman: delta_pp (cell_tests) vs delta mean confidence
    # (calibration_cells), deterministic over all 66 cells per baseline.
    confidence_corr = {}
    cal_arm = cal_df[cal_df["model"] == "arm2-transfer"].set_index(
        ["dataset", "split", "task"]
    )
    for base in BASELINES:
        sub_ct = existing_df[existing_df["baseline"] == base].set_index(
            ["dataset", "split", "task"]
        )
        cal_base = cal_df[cal_df["model"] == base].set_index(
            ["dataset", "split", "task"]
        )
        order = sorted(set(sub_ct.index) & set(cal_base.index))
        if len(order) != EXPECTED_CELLS:
            raise AssertionError(
                f"confidence correlation alignment {base}: {len(order)}"
            )
        xs = sub_ct.loc[order, "delta_pp"].to_numpy(dtype=float)
        ys = (
            cal_arm.loc[order, "mean_confidence"].to_numpy(dtype=float)
            - cal_base.loc[order, "mean_confidence"].to_numpy(dtype=float)
        )
        x_const = bool(np.all(xs == xs[0]))
        y_const = bool(np.all(ys == ys[0]))
        if x_const or y_const:
            rho = None
            pval = None
            note = "zero variance in " + (
                "both" if (x_const and y_const) else ("x" if x_const else "y")
            )
        else:
            res = stats.spearmanr(xs, ys)
            rho = float(res.statistic)
            pval = float(res.pvalue)
            if not math.isfinite(rho):
                rho = None
            if not math.isfinite(pval):
                pval = None
            note = "ok"
        confidence_corr[base] = {
            "rho": rho,
            "p": pval,
            "n": int(len(order)),
            "zero_variance": bool(x_const or y_const),
            "note": note,
            "denominator": (
                "66 cells per baseline (all labeled rows per cell); "
                "x = cell_tests.csv delta_pp (arm2 - baseline); "
                "y = calibration_cells.csv mean_confidence(arm2-transfer) - "
                "mean_confidence(baseline)"
            ),
        }

    # Validation/diff records
    validation = {
        "expected_rows": EXPECTED_ROWS,
        "expected_labeled": EXPECTED_LABELED,
        "expected_cells": EXPECTED_CELLS,
        "observed_rows": int(inputs["records_meta"]["arm2-transfer"]["rows"]),
        "observed_labeled": int(len(df)),
        "observed_cells": int(len(cells)),
        "observed_cells_x_baselines": int(len(cluster_df)),
        "observed_calibration_rows": int(len(cal_df)),
        "max_abs_recomputed_accuracy_vs_existing_stats": float(max_acc_diff),
        "max_abs_recomputed_accuracy_vs_existing_stats_per_model": {
            k: float(v) for k, v in per_model_acc_diff.items()
        },
        "accuracy_match_tolerance": ACC_MATCH_TOL,
        "accuracy_match_ok": bool(max_acc_diff <= ACC_MATCH_TOL),
        "joint_counts_match_existing_stats": True,
        "bh_scipy_false_discovery_control_max_abs_diff": float(bh_scipy_max_diff),
        "calibration_metrics_vs_committed_metrics_max_abs_diff": cal_metric_max_diff,
    }

    summary_core = {
        "generated_by": "scripts/stat_robustness.py",
        "protocol": "docs/06-sota-hardening-protocol.md §2.1-2.3",
        "provenance": {
            "pred_dir": os.path.abspath(inputs.get("_pred_dir", "")) if inputs.get("_pred_dir") else None,
            "manifests_dir": os.path.abspath(inputs.get("_manifests_dir", "")) if inputs.get("_manifests_dir") else None,
            "stats_dir": os.path.abspath(inputs.get("_stats_dir", "")) if inputs.get("_stats_dir") else None,
            "out_dir": os.path.abspath(inputs.get("_out_dir", "")) if inputs.get("_out_dir") else None,
            "seed": SEED,
            "n_perm": N_PERM,
            "n_boot": N_BOOT,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "git_commit": inputs.get("_git_commit"),
        },
        "validation": validation,
        "methods": {
            "cluster_sign_flip_permutation": (
                "Per cell and baseline, d_i = cluster sum of (+1 arm2 correct / "
                "baseline wrong) minus cluster sum of (arm2 wrong / baseline "
                "correct); two-sided sign-flip on sum_i s_i d_i, s_i in {-1,+1}. "
                "When k = n (all clusters singleton), p is exact two-sided paired "
                "McNemar p = binomtest(b, b+c, 0.5).pvalue on discordant counts "
                "(b arm2 only, c baseline only), which equals exact enumeration over "
                "all 2^k singleton sign flips; p=1 if b+c=0. "
                "When k < n: all 2^k patterns exact when k <= 16; otherwise 20,000 "
                "Monte Carlo sign flips with (count+1)/(n_perm+1); p=1 if all d_i=0. "
                "Per-test RNG (used only for k < n) = default_rng([20261228, 101, "
                "cell_index, baseline_index]) with cells in lexicographic "
                "(dataset, split, task) order."
            ),
            "cluster_bootstrap_ci": (
                "Per cell and baseline: 4,000 resamples of clusters with replacement "
                "within cell; delta_pp = 100*sum(w_i*d_i)/sum(w_i*n_i), percentile "
                "2.5/97.5. Per-test RNG = default_rng([20261228, 102, cell_index, "
                "baseline_index])."
            ),
            "multiple_testing": (
                "BH q_bh and Holm q_holm within each baseline's 66-cell family. "
                "bh_adjust matches scipy.stats.false_discovery_control(method='bh')."
            ),
            "truncation_complete_case": (
                "Per cell and baseline, labeled rows where neither model truncated "
                "and both predictions valid; accuracy/delta recomputed; exact "
                "two-sided McNemar p=binomtest(b, b+c, 0.5).pvalue (p=1 if b+c=0); "
                "BH within 66-cell family per baseline. Cells with no complete-case "
                "rows have undefined accuracy/delta (blank/NA) and p=1 for family BH."
            ),
            "truncation_crosstab": (
                "Labeled rows split by truncated flags into neither, arm2_only, "
                "base_only, both. Within-stratum delta_pp = 100*(correct_arm2 - "
                "correct_base)/n; reported only when n >= 20, else blank/NA."
            ),
            "truncation_spearman": (
                "Across 66 cells per baseline: Spearman rho between "
                "(trunc_rate_arm2 - trunc_rate_baseline) on labeled rows and "
                "row-level delta_pp; zero-variance handled as null rho/p. "
                "All-row truncation inventory also reported."
            ),
            "confidence_spearman": (
                "Across 66 cells per baseline: Spearman rho between cell_tests.csv "
                "delta_pp (arm2 - baseline, all labeled rows per cell) and "
                "calibration_cells.csv mean_confidence(arm2-transfer) - "
                "mean_confidence(baseline); zero-variance handled as null rho/p."
            ),
            "ece": (
                "15 equal-width bins (laya.common.ece_score semantics; first bin "
                "[0,1/15], subsequent bins (lo,hi]; empty bins skipped); "
                "sum_bin (n_bin/n)*|mean_conf_bin - mean_acc_bin|."
            ),
            "brier": (
                "Mean over labeled rows of sum_classes (p_c - y_c)^2, where y is "
                "the supplied target distribution (one-hot for all datasets except "
                "tamarillo_routing which uses soft target labels)."
            ),
            "coverage_risk": (
                "Labeled rows sorted by confidence descending, ties by uid ascending; "
                "k = ceil(c*n); risk = 1 - accuracy among top-k; "
                "c in {0.5, 0.7, 0.8, 0.9, 1.0}."
            ),
            "aurc": (
                "Same deterministic confidence order; with cumulative errors e_k "
                "in top k, curve points (0,0) and (k/n, e_k/k) for k=1..n; "
                "AURC = trapezoidal area sum_{k=1}^n 0.5*(r_{k-1}+r_k)*(1/n)."
            ),
        },
        "cluster_robustness": {
            "documented_cluster_keys": DOC_CLUSTER_KEYS,
            "cluster_key_discrepancies": inputs["discrepancies"],
            "per_baseline": cluster_per_baseline,
        },
        "truncation_sensitivity": {
            "all_row_truncation_inventory": inputs["inventory"],
            "denominators_note": (
                "All-row inventory totals use 29,284 rows per model; crosstab and "
                "Spearman use labeled rows only (29,194 total across 66 cells)."
            ),
            "complete_case_per_baseline": cc_per_baseline,
            "crosstab_strata_totals_labeled_rows": crosstab_totals,
            "spearman_trunc_rate_diff_vs_delta": spearman,
            "delvix_recommended_action_vs_laya": delvix_ra,
        },
        "calibration_selective_risk": {
            "per_model_descriptive": per_model_cal,
            "comparisons_arm2_vs_baseline_cell_wtl_lower_is_better": cal_compare,
            "spearman_delta_pp_vs_delta_mean_confidence": confidence_corr,
            "note": (
                "Per-cell counts only; median/mean values summarize 66 cell-level "
                "metrics descriptively and are not pooled row-level claims."
            ),
        },
    }
    return {
        "cluster_df": cluster_df,
        "cluster_out": cluster_out,
        "cc_df": cc_df,
        "cc_out": cc_out,
        "cross_df": cross_df,
        "cross_out": cross_out,
        "cal_df": cal_df,
        "summary_core": summary_core,
    }


# ---------------------------------------------------------------------------
# Serialization / determinism
# ---------------------------------------------------------------------------

def json_sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_sanitize(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, np.ndarray):
        return json_sanitize(obj.tolist())
    return obj


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False, lineterminator="\n").encode("utf-8")


def output_frames(result):
    cluster_out = result["cluster_out"].copy()
    for col in ("delta_pp", "ci_low_pp", "ci_high_pp"):
        cluster_out[col] = cluster_out[col].astype(float).round(6)
    cc_out = result["cc_out"].copy()
    for col in ("acc_arm2", "acc_base", "delta_pp", "orig_delta_pp"):
        cc_out[col] = cc_out[col].astype(float).round(6)
    cross_out = result["cross_out"].copy()
    for col in (
        "trunc_rate_arm2", "trunc_rate_base", "trunc_rate_diff", "delta_pp",
        "delta_pp_neither", "delta_pp_arm2_only", "delta_pp_base_only",
        "delta_pp_both",
    ):
        cross_out[col] = cross_out[col].astype(float).round(6)
    cal_out = result["cal_df"].copy()
    for col in (
        ["ece_15bin", "brier", "mean_confidence", "accuracy", "aurc"] +
        [f"risk_at_{cov}" for cov in COVERAGES]
    ):
        cal_out[col] = cal_out[col].astype(float).round(8)
    base_order = {b: i for i, b in enumerate(BASELINES)}
    model_order = {m: i for i, m in enumerate(MODELS)}
    cal_out["_model_order"] = cal_out["model"].map(model_order)
    cal_out = cal_out.sort_values(
        ["dataset", "task", "split", "_model_order"], kind="mergesort"
    ).drop(columns=["_model_order"]).reset_index(drop=True)
    return {
        "cluster_tests.csv": cluster_out,
        "truncation_complete_case.csv": cc_out,
        "truncation_crosstab.csv": cross_out,
        "calibration_cells.csv": cal_out,
    }


def build_summary_md(core, det, output_hashes):
    v = core["validation"]
    cr = core["cluster_robustness"]
    ts = core["truncation_sensitivity"]
    cal = core["calibration_selective_risk"]
    lines = []
    lines.append("# Fresh v3 statistical hardening — robustness summary")
    lines.append("")
    lines.append(
        "Scope: sensitivity analyses per docs/06 §2.1–2.3 on the existing "
        "fresh v3 predictions/manifests. Non-confirmatory; per-cell unit; no "
        "pooled cross-dataset claims. Deterministic seed "
        f"`{SEED}`, `{N_PERM}` permutation resamples, `{N_BOOT}` bootstrap resamples."
    )
    lines.append("")
    lines.append("## Validation")
    lines.append(
        f"- Rows `{v['observed_rows']}` (expected `{v['expected_rows']}`), labeled "
        f"`{v['observed_labeled']}` (expected `{v['expected_labeled']}`), cells "
        f"`{v['observed_cells']}` (expected `{v['expected_cells']}`)."
    )
    lines.append(
        f"- 66 cells × 3 baselines = `{v['observed_cells_x_baselines']}` rows for "
        "cluster and complete-case tables; calibration rows "
        f"`{v['observed_calibration_rows']}` (66 × 4)."
    )
    lines.append(
        f"- Max |recomputed accuracy − existing stats| = "
        f"`{v['max_abs_recomputed_accuracy_vs_existing_stats']:.3e}` "
        f"(tolerance `{ACC_MATCH_TOL:.1e}`); joint counts match existing stats."
    )
    lines.append(
        f"- BH implementation vs `scipy.stats.false_discovery_control`: max diff "
        f"`{v['bh_scipy_false_discovery_control_max_abs_diff']:.3e}`."
    )
    if v["calibration_metrics_vs_committed_metrics_max_abs_diff"]:
        lines.append(
            "- Calibration semantics vs committed metrics (max abs diff): " +
            ", ".join(
                f"{k}={d:.2e}"
                for k, d in v["calibration_metrics_vs_committed_metrics_max_abs_diff"].items()
            )
        )
    lines.append("")
    lines.append("## 2.1 Cluster-robust sensitivity")
    lines.append(
        "Cluster sign-flip permutation: `k = n` (all clusters singleton) uses "
        "exact two-sided paired McNemar `binomtest(b, b+c, 0.5).pvalue`, equal to "
        "exact enumeration over all 2^k singleton sign flips; `k < n` uses exact "
        "all 2^k if k ≤ 16, else 20,000 Monte Carlo with +1 correction. 95% "
        "cluster bootstrap CI (4,000), BH/Holm within each 66-cell baseline family."
    )
    lines.append("")
    lines.append(
        "| baseline | row-level BH sig (+/−) | cluster BH sig (+/−) | cluster Holm (+/−) | cells k<n |"
    )
    lines.append("|---|---|---|---|---|")
    for b in BASELINES:
        r = cr["per_baseline"][b]
        lines.append(
            f"| {b} | {r['row_level_n_sig_bh']} "
            f"({r['row_level_n_sig_bh_positive']}+/{r['row_level_n_sig_bh_negative']}−) | "
            f"{r['cluster_n_sig_bh']} "
            f"({r['cluster_n_sig_bh_positive']}+/{r['cluster_n_sig_bh_negative']}−) | "
            f"{r['cluster_n_sig_holm']} "
            f"({r['cluster_n_sig_holm_positive']}+/{r['cluster_n_sig_holm_negative']}−) | "
            f"{r['n_cells_clusters_lt_n']} |"
        )
    lines.append("")
    if cr["cluster_key_discrepancies"]:
        lines.append("### Cluster-key discrepancy vs docs/06")
        for d in cr["cluster_key_discrepancies"]:
            lines.append(
                f"- `{d['dataset']} / {d['split']} / {d['task']}`: "
                f"documented `{d['documented_cluster_key']}` is null on "
                f"`{d['n_missing_meta_pair_id']}/{d['n_rows_total']}` rows "
                f"(`{d['n_labeled_rows']}` labeled). Used fallback "
                f"`{d['fallback_cluster_key']}` → `{d['n_clusters_with_fallback']}` "
                "clusters (" +
                ", ".join(
                    f"{val} clusters × {k} rows"
                    for k, val in d["cluster_size_distribution"].items()
                ) +
                ")."
            )
    else:
        lines.append("No cluster-key discrepancies vs docs/06.")
    lines.append("")
    lines.append("## 2.2 Truncation sensitivity")
    lines.append(
        "Complete-case excludes labeled rows truncated on either model; exact "
        "two-sided McNemar; BH within 66-cell family per baseline. Strata "
        "deltas reported only when n ≥ 20."
    )
    lines.append("")
    lines.append(
        "| baseline | original BH sig | still BH sig among original | lost sig | "
        "new sig | sign changes (all / orig sig) | orig sig negative still sig |"
    )
    lines.append("|---|---|---|---|---|---|---|")
    for b in BASELINES:
        r = ts["complete_case_per_baseline"][b]
        lines.append(
            f"| {b} | {r['n_original_sig_bh']} | "
            f"{r['n_still_sig_bh_among_original']} "
            f"({r['n_still_sig_bh_among_original_positive']}+/"
            f"{r['n_still_sig_bh_among_original_negative']}−) | "
            f"{r['n_lost_sig_bh']} | {r['n_newly_sig_bh']} | "
            f"{r['n_sign_changes_all_cells']} / {r['n_sign_changes_originally_sig']} | "
            f"{r['n_original_sig_negative_still_sig']} / "
            f"{r['n_original_sig_negative_cells']} |"
        )
    lines.append("")
    lines.append("Spearman across 66 cells (x = trunc_rate_arm2 − trunc_rate_baseline; y = row-level delta_pp; labeled rows):")
    for b in BASELINES:
        s = ts["spearman_trunc_rate_diff_vs_delta"][b]
        rho = "NA" if s["rho"] is None else f"{s['rho']:.4f}"
        p = "NA" if s["p"] is None else f"{s['p']:.4g}"
        lines.append(f"- {b}: rho={rho}, p={p}, n={s['n']} ({s['note']})")
    lines.append("")
    lines.append("Crosstab strata totals (labeled rows, all 66 cells):")
    for b in BASELINES:
        ct = ts["crosstab_strata_totals_labeled_rows"][b]
        lines.append(
            f"- {b}: neither={ct['n_neither']}, arm2_only={ct['n_arm2_only']}, "
            f"base_only={ct['n_base_only']}, both={ct['n_both']} "
            f"(total {ct['n_labeled']})"
        )
    lines.append("")
    lines.append("Delvix `recommended_action` vs laya (known regression check):")
    if ts["delvix_recommended_action_vs_laya"]:
        for r in ts["delvix_recommended_action_vs_laya"]:
            ccd = r["complete_case_delta_pp"]
            ccq = r["complete_case_q_bh"]
            ccd_s = "NA" if ccd is None else f"{ccd:.2f}pp"
            ccq_s = "NA" if ccq is None else f"{ccq:.3g}"
            lines.append(
                f"- {r['split']}: orig n={r['orig_n']} delta={r['orig_delta_pp']:.2f}pp "
                f"(q={r['orig_q_bh']:.3g}, sig={r['orig_sig_bh']}); complete-case "
                f"n={r['complete_case_n']} delta={ccd_s} "
                f"(q={ccq_s}, sig={r['complete_case_sig_bh']}), "
                f"sign_changed={r['sign_changed']}"
            )
    else:
        lines.append("- none")
    for b in BASELINES:
        z = ts["complete_case_per_baseline"][b]["complete_case_zero_n_cells"]
        if z:
            lines.append(
                f"- complete-case n=0 cells vs {b}: " + ", ".join(
                    f"{x['dataset']}/{x['split']}/{x['task']} (orig n={x['orig_n']})"
                    for x in z
                )
            )
    lines.append("Complete-case BH-sig losses and sign changes (detail):")
    for b in BASELINES:
        r = ts["complete_case_per_baseline"][b]
        lost_txt = "; ".join(
            f"{x['dataset']}/{x['split']}/{x['task']} "
            f"orig {x['orig_delta_pp']:.2f}pp -> cc "
            + ("NA" if x["complete_case_delta_pp"] is None
               else f"{x['complete_case_delta_pp']:.2f}pp")
            + f" (cc n={x['complete_case_n']})"
            for x in r["lost_sig_cells"]
        ) or "none"
        sc_txt = "; ".join(
            f"{x['dataset']}/{x['split']}/{x['task']} "
            f"orig {x['orig_delta_pp']:.2f}pp -> cc "
            + ("NA" if x["complete_case_delta_pp"] is None
               else f"{x['complete_case_delta_pp']:.2f}pp")
            + f" (cc n={x['complete_case_n']})"
            for x in r["sign_changed_cells"]
        ) or "none"
        lines.append(f"- {b} lost sig: {lost_txt}. Sign changed: {sc_txt}.")
    lines.append("")
    lines.append("All-row truncation inventory (all 29,284 rows):")
    for m in MODELS:
        inv = ts["all_row_truncation_inventory"][m]
        lines.append(
            f"- {m}: truncated rows={inv['truncated_rows']} "
            f"({inv['truncated_rate_all_rows']*100:.2f}% all; "
            f"{inv['truncated_labeled']} labeled, "
            f"{inv['truncated_rate_labeled_rows']*100:.2f}%)"
        )
    lines.append("")
    lines.append("## 2.3 Calibration & selective risk (per-cell descriptive)")
    lines.append(
        "ECE 15-bin, Brier (target distribution), mean confidence, risk at "
        "coverage {0.5,0.7,0.8,0.9,1.0}, trapezoidal AURC; labeled rows only, "
        "deterministic confidence sort ties by uid."
    )
    lines.append("")
    lines.append("| model | median ECE | median Brier | median AURC | median mean conf |")
    lines.append("|---|---|---|---|---|")
    for m in MODELS:
        pm = cal["per_model_descriptive"][m]
        lines.append(
            f"| {m} | {pm['median_ece_15bin']:.4f} | {pm['median_brier']:.4f} | "
            f"{pm['median_aurc']:.4f} | {pm['median_mean_confidence']:.4f} |"
        )
    lines.append("")
    lines.append("Per-cell arm2 vs baseline W/T/L (lower is better; 66 cells each):")
    for b in BASELINES:
        parts = []
        for metric in (
            "ece_15bin", "brier", "aurc",
            "risk_at_0.5", "risk_at_0.7", "risk_at_0.8",
            "risk_at_0.9", "risk_at_1.0",
        ):
            c = cal["comparisons_arm2_vs_baseline_cell_wtl_lower_is_better"][b][metric]
            parts.append(f"{metric}={c['wins_arm2']}/{c['ties']}/{c['losses_arm2']}")
        lines.append(f"- vs {b}: " + ", ".join(parts))
    lines.append("")
    lines.append(
        "Cross-cell Spearman (66 cells per baseline): x = `cell_tests.csv` "
        "`delta_pp` (arm2 − baseline, all labeled rows per cell); y = "
        "`calibration_cells.csv` `mean_confidence`(arm2-transfer) − "
        "`mean_confidence`(baseline):"
    )
    for b in BASELINES:
        s = cal["spearman_delta_pp_vs_delta_mean_confidence"][b]
        rho = "NA" if s["rho"] is None else f"{s['rho']:.6f}"
        p = "NA" if s["p"] is None else f"{s['p']:.6f}"
        lines.append(f"- vs {b}: rho={rho}, p={p}, n={s['n']} ({s['note']})")
    lines.append("")
    lines.append("## Determinism")
    lines.append(
        f"- Two in-process analysis runs: identical CSV bytes="
        f"`{det['identical_csv_bytes']}`, identical canonical core summary="
        f"`{det['identical_core_summary_bytes']}`, runs=`{det['in_process_runs']}`."
    )
    lines.append(f"- core summary sha256: `{det['core_summary_sha256']}`")
    for name in sorted(output_hashes):
        lines.append(f"- {name} sha256: `{output_hashes[name]}`")
    lines.append(
        "- robustness_summary.json records the summary.md sha256; summary.md "
        "cannot include its own hash."
    )
    lines.append("")
    lines.append("## Caveats")
    lines.append(
        "- Sensitivity analyses, not new confirmatory tests; row-level McNemar "
        "remains the primary reported test."
    )
    lines.append(
        "- Cluster bootstrap/permutation results are conditional on the chosen "
        "cluster keys; note the `phi4_disclaimer_stress` fallback discrepancy above."
    )
    lines.append(
        "- arm2-transfer is DecisionBank-FT (transfer); baselines are zero-shot; "
        "the contrast is transfer vs zero-shot."
    )
    lines.append(
        "- 66 cells are not a random sample; BH/Holm are within-baseline cell "
        "families, not across datasets."
    )
    lines.append(
        "- Complete-case subsets can be empty or very small (n=0 cells listed "
        "above; e.g. Delvix track4); interpret complete-case deltas only with "
        "their reported n."
    )
    lines.append(
        "- Calibration comparisons are descriptive per-cell counts; no pooled "
        "claims and no temperature fitting."
    )
    lines.append("")
    return "\n".join(lines)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default="/tmp/opencode/kernel-out2/results")
    ap.add_argument("--zip", default="/tmp/opencode/kernel-out2/next-laya-fresh-results.zip")
    ap.add_argument("--manifests-dir", default="data/manifests")
    ap.add_argument("--stats-dir", default="results-summary/v3-fresh-compare/stats")
    ap.add_argument("--out-dir",
                    default="results-summary/v3-fresh-compare/stats/robustness")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    inputs = prepare_inputs(args)
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_commit = None
    inputs["_pred_dir"] = args.pred_dir
    inputs["_manifests_dir"] = args.manifests_dir
    inputs["_stats_dir"] = args.stats_dir
    inputs["_out_dir"] = args.out_dir
    inputs["_git_commit"] = git_commit

    # Run the full analysis twice in-process; require byte-identical outputs.
    res1 = compute_analysis(inputs)
    res2 = compute_analysis(inputs)

    frames1 = output_frames(res1)
    frames2 = output_frames(res2)
    bytes1 = {name: csv_bytes(df) for name, df in frames1.items()}
    bytes2 = {name: csv_bytes(df) for name, df in frames2.items()}
    if bytes1 != bytes2:
        raise AssertionError("Non-deterministic CSV bytes between two in-process runs")

    core1_bytes = json.dumps(
        json_sanitize(res1["summary_core"]),
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    core2_bytes = json.dumps(
        json_sanitize(res2["summary_core"]),
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    if core1_bytes != core2_bytes:
        raise AssertionError("Non-deterministic core summary between two in-process runs")

    core = json_sanitize(res1["summary_core"])
    output_hashes = {
        name: hashlib.sha256(b).hexdigest() for name, b in sorted(bytes1.items())
    }
    core_sha = hashlib.sha256(core1_bytes).hexdigest()

    det = {
        "in_process_runs": 2,
        "identical_csv_bytes": True,
        "identical_core_summary_bytes": True,
        "csv_sha256": output_hashes,
        "core_summary_sha256": core_sha,
        "summary_md_sha256": None,
        "note": (
            "All analyses were computed twice in-process from loaded inputs; CSV "
            "bytes and canonical core-summary JSON bytes were compared byte-for-byte "
            "before writing. Run the script twice externally to verify on-disk "
            "artifacts are identical; this block and all outputs are deterministic."
        ),
    }
    md_content = build_summary_md(core, det, output_hashes)
    md_bytes = md_content.encode("utf-8")
    md_sha = hashlib.sha256(md_bytes).hexdigest()
    det["summary_md_sha256"] = md_sha

    for name in sorted(bytes1):
        with open(os.path.join(args.out_dir, name), "wb") as fh:
            fh.write(bytes1[name])
    with open(os.path.join(args.out_dir, "summary.md"), "wb") as fh:
        fh.write(md_bytes)

    final_summary = dict(core)
    final_summary["determinism"] = det
    summary_bytes = (
        json.dumps(json_sanitize(final_summary), indent=2, ensure_ascii=False,
                   allow_nan=False) + "\n"
    ).encode("utf-8")
    with open(os.path.join(args.out_dir, "robustness_summary.json"), "wb") as fh:
        fh.write(summary_bytes)

    # Console summary
    print("=== Validation ===")
    v = core["validation"]
    print(f"  rows={v['observed_rows']} labeled={v['observed_labeled']} cells={v['observed_cells']}")
    print(f"  cluster_rows={v['observed_cells_x_baselines']} cc_rows={v['observed_cells_x_baselines']}")
    print(f"  max |acc diff|={v['max_abs_recomputed_accuracy_vs_existing_stats']:.3e}")
    print("=== Cluster robustness (BH sig + / -) ===")
    for b in BASELINES:
        r = core["cluster_robustness"]["per_baseline"][b]
        print(
            f"  vs {b}: row={r['row_level_n_sig_bh']} "
            f"({r['row_level_n_sig_bh_positive']}+/{r['row_level_n_sig_bh_negative']}-) "
            f"cluster={r['cluster_n_sig_bh']} "
            f"({r['cluster_n_sig_bh_positive']}+/{r['cluster_n_sig_bh_negative']}-) "
            f"holm={r['cluster_n_sig_holm']}"
        )
    for d in core["cluster_robustness"]["cluster_key_discrepancies"]:
        print(
            f"  DISCREPANCY {d['dataset']}/{d['split']}/{d['task']}: "
            f"meta.pair_id null {d['n_missing_meta_pair_id']}/{d['n_rows_total']}; "
            f"fallback {d['fallback_cluster_key']} -> {d['n_clusters_with_fallback']} clusters"
        )
    print("=== Truncation complete-case ===")
    for b in BASELINES:
        r = core["truncation_sensitivity"]["complete_case_per_baseline"][b]
        print(
            f"  vs {b}: orig_sig={r['n_original_sig_bh']} "
            f"still={r['n_still_sig_bh_among_original']} "
            f"lost={r['n_lost_sig_bh']} sign_changes_all={r['n_sign_changes_all_cells']}"
        )
    print("=== Determinism ===")
    print(f"  2 in-process runs identical: {det['identical_csv_bytes'] and det['identical_core_summary_bytes']}")
    print(f"  core_sha256={det['core_summary_sha256']}")
    print("=== Outputs ===")
    for p in [
        "cluster_tests.csv", "truncation_complete_case.csv",
        "truncation_crosstab.csv", "calibration_cells.csv",
        "robustness_summary.json", "summary.md",
    ]:
        print(f"  {os.path.join(args.out_dir, p)}")


if __name__ == "__main__":
    main()
