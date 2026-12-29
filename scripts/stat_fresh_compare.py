#!/usr/bin/env python3
"""Statistik perbandingan fresh zero-shot/transfer Next-Laya (deterministik).

Input : prediksi per baris 4 model + metrics.csv committed + rank_info.
Output: cell_tests.csv, model_summary.csv, summary.json, 4 gambar (PNG+PDF).

Hanya memakai numpy, pandas, scipy, matplotlib. Tidak ada pooling lintas
dataset untuk klaim; ringkasan overall bersifat deskriptif.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import textwrap
import zipfile
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors

MODELS = ["arm2-transfer", "laya-zs", "julia-zs", "bekko-zs"]
BASELINES = ["laya-zs", "julia-zs", "bekko-zs"]
PARAMS_M = {
    "arm2-transfer": 143.72,
    "laya-zs": 321.9,
    "julia-zs": 144.29,
    "bekko-zs": 68.0,
}
MODEL_SHORT = {
    "arm2-transfer": "arm2",
    "laya-zs": "laya",
    "julia-zs": "julia",
    "bekko-zs": "bekko",
}
COLORS = {
    "arm2-transfer": "#D55E00",  # Okabe-Ito vermillion
    "laya-zs": "#0072B2",        # blue
    "julia-zs": "#009E73",       # bluish green
    "bekko-zs": "#CC79A7",       # reddish purple
}
MARKERS = {
    "arm2-transfer": "o",
    "laya-zs": "s",
    "julia-zs": "^",
    "bekko-zs": "D",
}
DATASET_ORDER = [
    "chris0035_enterprise",
    "decisiongator",
    "delvix_cyber",
    "liveqa_moderation",
    "tamarillo_refusal",
    "tamarillo_routing",
]
EXPECTED_ROWS = 29284
EXPECTED_LABELED = 29194
EXPECTED_CELLS = 66
EXPECTED_N_DATASETS = 6
ACC_MATCH_TOL = 2e-6


# ---------------------------------------------------------------------------
# Loading & validation
# ---------------------------------------------------------------------------

def _iter_pred_lines(pred_dir: str, model: str, zip_path: str | None):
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
    """Returns per-model dict uid -> record, plus counts and row metadata."""
    records = {}
    counts = {}
    meta_by_model = {}
    for model in MODELS:
        recs = {}
        n_rows = 0
        n_labeled = 0
        n_skipped = 0
        n_errors = 0
        n_truncated = 0
        n_dup = 0
        cells = set()
        for line in _iter_pred_lines(pred_dir, model, zip_path):
            d = json.loads(line)
            n_rows += 1
            uid = d["uid"]
            if uid in recs:
                n_dup += 1
            recs[uid] = d
            if d.get("label_index") is not None:
                n_labeled += 1
            if d.get("skipped"):
                n_skipped += 1
            if d.get("error") is not None:
                n_errors += 1
            if d.get("truncated"):
                n_truncated += 1
            cells.add((d["dataset"], d["split"], d["task"]))
        if n_dup:
            raise AssertionError(f"{model}: {n_dup} duplicate UID(s)")
        if n_rows != EXPECTED_ROWS:
            raise AssertionError(f"{model}: rows={n_rows}, expected {EXPECTED_ROWS}")
        if n_labeled != EXPECTED_LABELED:
            raise AssertionError(
                f"{model}: labeled={n_labeled}, expected {EXPECTED_LABELED}"
            )
        if len(cells) != EXPECTED_CELLS:
            raise AssertionError(
                f"{model}: cells={len(cells)}, expected {EXPECTED_CELLS}"
            )
        if n_skipped != 0:
            raise AssertionError(f"{model}: skipped={n_skipped}, expected 0")
        if n_errors != 0:
            raise AssertionError(f"{model}: errors={n_errors}, expected 0")
        records[model] = recs
        meta_by_model[model] = {
            "rows": n_rows,
            "labeled": n_labeled,
            "cells": len(cells),
            "skipped": n_skipped,
            "errors": n_errors,
            "truncated": n_truncated,
        }
        counts[model] = meta_by_model[model]

    # Cross-model UID / label / cell-key identity
    ref_model = MODELS[0]
    ref = records[ref_model]
    ref_uids = set(ref)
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
            if a.get("label_index") != b.get("label_index"):
                raise AssertionError(
                    f"label_index mismatch at {uid}: "
                    f"{a.get('label_index')} vs {b.get('label_index')}"
                )
            for key in ("dataset", "split", "task"):
                if a.get(key) != b.get(key):
                    raise AssertionError(
                        f"{key} mismatch at {uid}: {a.get(key)} vs {b.get(key)}"
                    )
    return records, meta_by_model


def build_cells(records):
    """Compute per-cell counts and pair joint outcomes from records."""
    ref_model = MODELS[0]
    ref = records[ref_model]
    cell_info = {}
    for uid, d in ref.items():
        key = (d["dataset"], d["split"], d["task"])
        info = cell_info.get(key)
        if info is None:
            info = {"n": 0, "correct": {m: 0 for m in MODELS},
                    "joint": {b: {"a": 0, "b": 0, "c": 0, "d": 0} for b in BASELINES}}
            cell_info[key] = info
        label = d.get("label_index")
        if label is None:
            continue
        info["n"] += 1
        preds = {}
        for m in MODELS:
            probs = records[m][uid]["probs"]
            if probs is None or len(probs) == 0:
                raise AssertionError(f"{m}: missing probs at {uid}")
            pred = int(np.argmax(np.asarray(probs, dtype=float)))
            ok = pred == int(label)
            preds[m] = ok
            if ok:
                info["correct"][m] += 1
        arm_ok = preds[ref_model]
        for b in BASELINES:
            base_ok = preds[b]
            if arm_ok and base_ok:
                info["joint"][b]["a"] += 1
            elif arm_ok and not base_ok:
                info["joint"][b]["b"] += 1
            elif not arm_ok and base_ok:
                info["joint"][b]["c"] += 1
            else:
                info["joint"][b]["d"] += 1
    # sanity: n == a+b+c+d for all
    for key, info in cell_info.items():
        for b in BASELINES:
            j = info["joint"][b]
            assert j["a"] + j["b"] + j["c"] + j["d"] == info["n"], key
    return cell_info


def validate_against_metrics(records, cell_info, metrics_dir: str):
    """Recompute accuracy from probs and assert match committed metrics."""
    diffs = []
    per_model_match = {}
    for model in MODELS:
        path = os.path.join(metrics_dir, f"zs-{model}-metrics.csv")
        df = pd.read_csv(path)
        if model == "arm2-transfer":
            df = df[df["mode"] == "transfer"].copy()
        else:
            df = df[df["mode"] == "zs"].copy()
        if len(df) != EXPECTED_CELLS:
            raise AssertionError(
                f"{model}: metrics rows after filter={len(df)}, expected {EXPECTED_CELLS}"
            )
        seen = set()
        model_max = 0.0
        for _, row in df.iterrows():
            key = (row["dataset"], row["split"], row["task"])
            if key in seen:
                raise AssertionError(f"{model}: duplicate metric cell {key}")
            seen.add(key)
            if key not in cell_info:
                raise AssertionError(f"{model}: metric cell {key} not in predictions")
            info = cell_info[key]
            if int(row["n_rows"]) != info["n"]:
                # n_rows is all rows; n_labeled is labeled rows. Chris T3 has unlabeled.
                if int(row["n_labeled"]) != info["n"]:
                    raise AssertionError(
                        f"{model}: n_labeled mismatch at {key}: "
                        f"{row['n_labeled']} vs {info['n']}"
                    )
            n_scored = int(row["n_scored"])
            if n_scored != info["n"]:
                raise AssertionError(
                    f"{model}: n_scored mismatch at {key}: {n_scored} vs {info['n']}"
                )
            if int(row["n_skipped"]) != 0 or int(row["n_errors"]) != 0:
                raise AssertionError(f"{model}: nonzero skip/error in metrics at {key}")
            recomputed = info["correct"][model] / info["n"]
            diff = abs(recomputed - float(row["accuracy"]))
            model_max = max(model_max, diff)
            diffs.append(diff)
        if seen != set(cell_info):
            raise AssertionError(
                f"{model}: metrics cell set differs from predictions "
                f"({len(seen)} vs {len(cell_info)})"
            )
        per_model_match[model] = model_max
    max_diff = max(diffs) if diffs else 0.0
    if max_diff > ACC_MATCH_TOL:
        raise AssertionError(
            f"Recomputed accuracy differs from committed metrics: "
            f"max diff {max_diff:.3e} > {ACC_MATCH_TOL:.1e}"
        )
    return max_diff, per_model_match


# ---------------------------------------------------------------------------
# Statistics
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


def paired_bootstrap_ci(counts, n, n_boot, rng):
    """counts = [a, b, c, d], delta = (b-c)/n*100."""
    p = np.asarray(counts, dtype=float) / n
    draws = rng.multinomial(n, p, size=n_boot)
    deltas = (draws[:, 1] - draws[:, 2]) / n * 100.0
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def cluster_bootstrap_ci(n_cells_arr, correct_arr, n_boot, rng):
    k = len(n_cells_arr)
    if k == 1:
        acc = float(correct_arr[0] / n_cells_arr[0])
        return acc, acc
    idx = rng.integers(0, k, size=(n_boot, k))
    w = n_cells_arr[idx].sum(axis=1)
    c = correct_arr[idx].sum(axis=1)
    acc = c / w
    lo, hi = np.percentile(acc, [2.5, 97.5])
    return float(lo), float(hi)


def compute_cell_tests(cell_info, n_boot, seed):
    datasets = sorted({k[0] for k in cell_info})
    rows = []
    # Deterministic per-cell bootstrap seeds independent of sort order noise
    for di, dataset in enumerate(datasets):
        keys_ds = sorted(k for k in cell_info if k[0] == dataset)
        for ki, (ds, split, task) in enumerate(keys_ds):
            info = cell_info[(ds, split, task)]
            n = info["n"]
            acc_arm2 = info["correct"]["arm2-transfer"] / n
            for bi, base in enumerate(BASELINES):
                j = info["joint"][base]
                a, b, c, d = j["a"], j["b"], j["c"], j["d"]
                acc_base = info["correct"][base] / n
                delta_pp = (b - c) / n * 100.0
                n_disc = b + c
                if n_disc == 0:
                    p = 1.0
                else:
                    p = float(stats.binomtest(b, n_disc, 0.5).pvalue)
                rng = np.random.default_rng([seed, 1000 + di, bi, ki])
                ci_lo, ci_hi = paired_bootstrap_ci([a, b, c, d], n, n_boot, rng)
                rows.append({
                    "pair": f"arm2-transfer_vs_{base}",
                    "baseline": base,
                    "dataset": ds,
                    "split": split,
                    "task": task,
                    "n": n,
                    "acc_arm2": acc_arm2,
                    "acc_base": acc_base,
                    "delta_pp": delta_pp,
                    "a_both_correct": a,
                    "b_arm2_only": b,
                    "c_base_only": c,
                    "d_neither": d,
                    "mcnemar_p": p,
                    "ci_low_pp": ci_lo,
                    "ci_high_pp": ci_hi,
                })
    df = pd.DataFrame(rows)
    # BH / Holm within each baseline family (66 cells)
    q_bh = np.empty(len(df))
    p_holm = np.empty(len(df))
    for base in BASELINES:
        mask = (df["baseline"] == base).values
        pvals = df.loc[mask, "mcnemar_p"].to_numpy()
        q_bh[mask] = bh_adjust(pvals)
        p_holm[mask] = holm_adjust(pvals)
    df["q_bh"] = q_bh
    df["p_holm"] = p_holm
    df["sig_bh"] = df["q_bh"] < 0.05
    df["sig_holm"] = df["p_holm"] < 0.05
    # Sort: dataset, task, split, baseline in laya/julia/bekko order
    base_order = {b: i for i, b in enumerate(BASELINES)}
    df["_base_order"] = df["baseline"].map(base_order)
    df = df.sort_values(
        ["dataset", "task", "split", "_base_order"], kind="mergesort"
    ).drop(columns=["_base_order"]).reset_index(drop=True)
    cols = [
        "pair", "baseline", "dataset", "split", "task", "n",
        "acc_arm2", "acc_base", "delta_pp",
        "a_both_correct", "b_arm2_only", "c_base_only", "d_neither",
        "mcnemar_p", "q_bh", "p_holm", "ci_low_pp", "ci_high_pp",
        "sig_bh", "sig_holm",
    ]
    df = df[cols]
    return df


def compute_wilcoxon(df):
    deltas_by_base = {}
    out = {}
    for base in BASELINES:
        deltas = df.loc[df["baseline"] == base, "delta_pp"].to_numpy()
        deltas_by_base[base] = deltas
        res = stats.wilcoxon(deltas, alternative="two-sided")
        out[base] = {
            "statistic": float(res.statistic),
            "pvalue": float(res.pvalue),
            "n_cells": int(len(deltas)),
            "n_nonzero": int(np.sum(deltas != 0)),
            "wins": int(np.sum(deltas > 0)),
            "ties": int(np.sum(deltas == 0)),
            "losses": int(np.sum(deltas < 0)),
            "median_delta_pp": float(np.median(deltas)),
            "mean_delta_pp": float(np.mean(deltas)),
        }
    pvals = [out[b]["pvalue"] for b in BASELINES]
    holm = holm_adjust(pvals)
    for b, ph in zip(BASELINES, holm):
        out[b]["p_holm_across_baselines"] = float(ph)
    return out


def compute_model_summary(cell_info, records, metrics_dir, rank_info_dir,
                          n_boot, seed):
    models_meta = {}
    for mi, model in enumerate(MODELS):
        rank_files = sorted(
            glob.glob(os.path.join(
                rank_info_dir, f"zs-{model}-rank_info_rank*.json"
            ))
        )
        if not rank_files:
            raise FileNotFoundError(
                f"rank_info files missing for {model} in {rank_info_dir}"
            )
        secs = []
        mems = []
        ranks = []
        for rf in rank_files:
            with open(rf, "r", encoding="utf-8") as fh:
                ri = json.load(fh)
            secs.append(float(ri["seconds"]))
            mems.append(float(ri["peak_allocated_mb"]))
            ranks.append(int(ri.get("rank", -1)))
        models_meta[model] = {
            "eval_seconds_max_rank": max(secs),
            "peak_alloc_mb_max_rank": max(mems),
            "seconds_per_rank": secs,
            "peak_alloc_mb_per_rank": mems,
            "ranks": ranks,
            "n_rank_files": len(rank_files),
        }

    datasets = sorted({k[0] for k in cell_info})
    rows = []
    scopes = [("overall", None)] + [(f"dataset:{d}", d) for d in datasets]
    for mi, model in enumerate(MODELS):
        for si, (scope, ds) in enumerate(scopes):
            keys = [
                k for k in cell_info
                if ds is None or k[0] == ds
            ]
            n_arr = np.array([cell_info[k]["n"] for k in keys], dtype=float)
            c_arr = np.array(
                [cell_info[k]["correct"][model] for k in keys], dtype=float
            )
            n_rows = int(n_arr.sum())
            n_cells = len(keys)
            micro = float(c_arr.sum() / n_rows)
            cell_acc = c_arr / n_arr
            macro = float(cell_acc.mean())
            rng = np.random.default_rng([seed, 50000 + mi, si])
            lo, hi = cluster_bootstrap_ci(n_arr, c_arr, n_boot, rng)
            rows.append({
                "model": model,
                "scope": scope,
                "n_rows": n_rows,
                "n_cells": n_cells,
                "micro_accuracy": micro,
                "macro_cell_accuracy": macro,
                "ci_low": lo,
                "ci_high": hi,
                "params_m": PARAMS_M[model],
                "eval_seconds_max_rank": models_meta[model]["eval_seconds_max_rank"],
                "peak_alloc_mb_max_rank": models_meta[model]["peak_alloc_mb_max_rank"],
            })
    return pd.DataFrame(rows), models_meta


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def pareto_mask(xs, ys):
    """Boolean mask of non-dominated points (min x, max y)."""
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    n = len(x)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (x[j] <= x[i] and y[j] >= y[i]) and (
                x[j] < x[i] or y[j] > y[i]
            ):
                mask[i] = False
                break
    return mask


def _save_figure(fig, fig_dir, stem):
    """Save deterministic PNG + PDF pair with tight, non-clipping bounds."""
    for ext in ("png", "pdf"):
        kwargs = {}
        if ext == "pdf":
            kwargs["metadata"] = {"CreationDate": None, "ModDate": None}
        fig.savefig(
            os.path.join(fig_dir, f"{stem}.{ext}"),
            dpi=220 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.04,
            **kwargs,
        )


def _wrap_footnote(text, width):
    return textwrap.fill(text, width=width, break_long_words=False)


def _plot_pareto_series(ax, df_sub, xcol, ycol, annotate=True,
                        offset_map=None, xscale_linear=True):
    """Generic scatter + errorbar + Pareto frontier."""
    xs = df_sub[xcol].to_numpy(dtype=float)
    ys = df_sub["micro_accuracy"].to_numpy(dtype=float)
    yerr_lo = ys - df_sub["ci_low"].to_numpy(dtype=float)
    yerr_hi = df_sub["ci_high"].to_numpy(dtype=float) - ys
    yerr = np.vstack([np.maximum(yerr_lo, 0), np.maximum(yerr_hi, 0)])

    mask = pareto_mask(xs, ys)
    order = np.argsort(xs)
    front_order = [i for i in order if mask[i]]
    if len(front_order) >= 2:
        ax.plot(
            xs[front_order], ys[front_order],
            color="#444444", lw=1.5, ls="--", zorder=1,
            label="Frontier Pareto",
        )
    elif len(front_order) == 1:
        fi = front_order[0]
        # Single non-dominated point: no frontier segment to draw; encircle it.
        ax.plot(
            [xs[fi]], [ys[fi]],
            color="#444444", marker="o", ms=15, mfc="none",
            mec="#444444", mew=1.5, ls="none", zorder=2,
        )

    for i, (_, row) in enumerate(df_sub.iterrows()):
        model = row["model"]
        on_front = bool(mask[i])
        ax.errorbar(
            xs[i], ys[i], yerr=[[yerr[0, i]], [yerr[1, i]]],
            fmt=MARKERS[model], color=COLORS[model], ecolor=COLORS[model],
            markersize=7.1 if on_front else 6.5,
            markerfacecolor=COLORS[model],
            markeredgecolor="#222222" if on_front else "white",
            markeredgewidth=1.5 if on_front else 1.0,
            elinewidth=1.1, capsize=2.5,
            zorder=4 if on_front else 3 + 0.01 * i,
            alpha=0.98,
        )
        if annotate:
            off = (offset_map or {}).get(model, (6, 6))
            ax.annotate(
                MODEL_SHORT[model],
                xy=(xs[i], ys[i]),
                xytext=(off[0], off[1]),
                textcoords="offset points",
                fontsize=8,
                color=COLORS[model],
                fontweight="bold" if on_front else "normal",
                ha=off[2] if len(off) > 2 else "left",
                va="center",
                zorder=5,
            )
    return mask


def fig_pareto_params_accuracy(summary_df, models_meta, fig_dir):
    overall = summary_df[summary_df["scope"] == "overall"].copy()
    overall = overall.set_index("model").loc[MODELS].reset_index()

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(12.6, 6.6), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 0.085, 0.17])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    leg_ax = fig.add_subplot(gs[1, :])
    leg_ax.axis("off")
    foot_ax = fig.add_subplot(gs[2, :])
    foot_ax.axis("off")

    # Panel A: params
    off_a = {
        "arm2-transfer": (-14, 0, "right"),
        "julia-zs": (14, 0, "left"),
        "laya-zs": (-14, 0, "right"),
        "bekko-zs": (14, 0, "left"),
    }
    mask_a = _plot_pareto_series(
        ax_a, overall, "params_m", "micro_accuracy", annotate=True,
        offset_map=off_a,
    )
    front_names = [MODEL_SHORT[m] for m, ok in zip(overall["model"], mask_a) if ok]
    ax_a.set_xlabel("Jumlah parameter (juta)")
    ax_a.set_ylabel("Akurasi mikro keseluruhan (deskriptif)")
    ax_a.set_title(
        "A. Parameter vs akurasi mikro keseluruhan\n"
        "Non-dominated (min parameter, maks akurasi): " + ", ".join(front_names),
        fontsize=10,
    )
    ax_a.grid(alpha=0.25, ls=":")
    xmin, xmax = overall["params_m"].min(), overall["params_m"].max()
    ax_a.set_xlim(xmin - 25, xmax + 25)

    # Panel B: eval seconds
    sec_df = overall.copy()
    sec_df["eval_seconds_max_rank"] = [
        models_meta[m]["eval_seconds_max_rank"] for m in sec_df["model"]
    ]
    off_b = {
        "arm2-transfer": (-14, 0, "right"),
        "julia-zs": (-14, 0, "right"),
        "laya-zs": (14, 0, "left"),
        "bekko-zs": (-14, 0, "right"),
    }
    mask_b = _plot_pareto_series(
        ax_b, sec_df, "eval_seconds_max_rank", "micro_accuracy", annotate=True,
        offset_map=off_b,
    )
    front_b = [MODEL_SHORT[m] for m, ok in zip(sec_df["model"], mask_b) if ok]
    ax_b.set_xlabel("Waktu loop evaluasi maks. per rank (detik)")
    ax_b.set_ylabel("Akurasi mikro keseluruhan (deskriptif)")
    ax_b.set_title(
        "B. Waktu evaluasi vs akurasi mikro keseluruhan\n"
        "Non-dominated (min waktu, maks akurasi): " + ", ".join(front_b),
        fontsize=10,
    )
    ax_b.grid(alpha=0.25, ls=":")
    xmin, xmax = (
        sec_df["eval_seconds_max_rank"].min(),
        sec_df["eval_seconds_max_rank"].max(),
    )
    ax_b.set_xlim(xmin - 55, xmax + 55)

    handles = [
        Line2D(
            [0], [0], marker=MARKERS[m], color=COLORS[m], linestyle="none",
            markersize=7, label=m,
        )
        for m in MODELS
    ] + [
        Line2D([0], [0], color="#444444", lw=1.5, ls="--",
               label="Frontier Pareto (garis putus-putus)"),
        Line2D([0], [0], marker="o", mfc="none", mec="#444444", mew=1.5, ms=10,
               linestyle="none", label="Frontier 1 titik (dilingkari)"),
    ]
    leg_ax.legend(handles=handles, loc="center", ncol=6, fontsize=8.4,
                  frameon=False, handletextpad=0.5, columnspacing=1.1)

    fig.suptitle(
        "Pareto akurasi vs ukuran dan waktu evaluasi (ringkasan deskriptif)",
        fontsize=12.5, fontweight="bold",
    )
    footnote = (
        "Catatan: akurasi mikro keseluruhan adalah ringkasan deskriptif; protokol melarang klaim pooled lintas dataset. "
        "arm2-transfer adalah model DecisionBank-FT (transfer, bukan zero-shot); laya/julia/bekko adalah zero-shot. "
        "Waktu evaluasi = satu run 2×T4 termasuk preprocessing, bukan benchmark latensi terkontrol. "
        "Batang galat = CI 95% cluster-bootstrap per sel (4000 resampel). "
        "Garis putus-putus = frontier Pareto (min parameter/waktu, maks akurasi); penanda bergaris tepi gelap = non-dominated."
    )
    foot_ax.text(
        0.5, 0.5, _wrap_footnote(footnote, 150),
        ha="center", va="center", fontsize=7.8, transform=foot_ax.transAxes,
    )
    _save_figure(fig, fig_dir, "pareto_params_accuracy")
    plt.close(fig)


def fig_pareto_per_dataset(summary_df, fig_dir):
    datasets = [d for d in DATASET_ORDER if f"dataset:{d}" in set(summary_df["scope"])]
    n = len(datasets)
    ncols = 3
    nrows = int(math.ceil(n / ncols))
    fig = plt.figure(figsize=(13.8, 4.3 * nrows + 1.0), layout="constrained")
    gs = fig.add_gridspec(
        nrows + 2, ncols,
        height_ratios=[1.0] * nrows + [0.085, 0.17],
    )
    axes = [
        fig.add_subplot(gs[r, c])
        for r in range(nrows) for c in range(ncols)
    ]
    leg_ax = fig.add_subplot(gs[nrows, :])
    leg_ax.axis("off")
    foot_ax = fig.add_subplot(gs[nrows + 1, :])
    foot_ax.axis("off")
    off_ds = {
        "arm2-transfer": (-14, 0, "right"),
        "julia-zs": (14, 0, "left"),
        "laya-zs": (-14, 0, "right"),
        "bekko-zs": (14, 0, "left"),
    }
    for idx, ds in enumerate(datasets):
        ax = axes[idx]
        sub = summary_df[summary_df["scope"] == f"dataset:{ds}"].copy()
        sub = sub.set_index("model").loc[MODELS].reset_index()
        mask = _plot_pareto_series(
            ax, sub, "params_m", "micro_accuracy", annotate=True,
            offset_map=off_ds,
        )
        front = [MODEL_SHORT[m] for m, ok in zip(sub["model"], mask) if ok]
        front_note = ", ".join(front)
        if len(front) == 1:
            front_note += " (1 titik, dilingkari)"
        ax.set_title(f"{ds}\n(frontier: {front_note})", fontsize=9.5)
        ax.set_xlabel("Parameter (juta)", fontsize=8.5)
        ax.set_ylabel("Akurasi mikro dalam dataset", fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25, ls=":")
        xmin, xmax = sub["params_m"].min(), sub["params_m"].max()
        ax.set_xlim(xmin - 32, xmax + 32)
        all_lo = min(sub["ci_low"].min(), sub["micro_accuracy"].min())
        all_hi = max(sub["ci_high"].max(), sub["micro_accuracy"].max())
        span = max(all_hi - all_lo, 0.02)
        ax.set_ylim(max(0.0, all_lo - 0.15 * span), min(1.02, all_hi + 0.15 * span))
    for j in range(len(datasets), len(axes)):
        axes[j].axis("off")

    handles = [
        Line2D(
            [0], [0], marker=MARKERS[m], color=COLORS[m], linestyle="none",
            markersize=7, label=m,
        )
        for m in MODELS
    ] + [
        Line2D([0], [0], color="#444444", lw=1.5, ls="--",
               label="Frontier Pareto (≥2 titik: garis putus-putus)"),
        Line2D([0], [0], marker="o", mfc="none", mec="#444444", mew=1.5, ms=10,
               linestyle="none", label="Frontier 1 titik (dilingkari)"),
    ]
    leg_ax.legend(
        handles=handles, loc="center", ncol=6, fontsize=8.4,
        frameon=False, handletextpad=0.5, columnspacing=1.0,
    )
    fig.suptitle(
        "Pareto per dataset: parameter vs akurasi mikro dalam dataset",
        fontsize=13, fontweight="bold",
    )
    footnote = (
        "Catatan: setiap facet memakai akurasi mikro dalam dataset itu sendiri (tanpa pooling lintas dataset); "
        "frontier = non-dominated (min parameter, maks akurasi) di dalam facet. "
        "Jika hanya 1 titik non-dominated, tidak ada garis frontier; titik dilingkari dan judul facet mencatat '(1 titik)'. "
        "arm2-transfer = DecisionBank-FT (transfer, bukan zero-shot); baseline = zero-shot. "
        "Batang galat = CI 95% cluster-bootstrap per sel (4000 resampel); penanda berdekatan digambar dengan tepi putih agar tetap terlihat."
    )
    foot_ax.text(
        0.5, 0.5, _wrap_footnote(footnote, 155),
        ha="center", va="center", fontsize=7.8, transform=foot_ax.transAxes,
    )
    _save_figure(fig, fig_dir, "pareto_per_dataset")
    plt.close(fig)


def _heatmap_row_order(cell_tests):
    key_df = cell_tests[["dataset", "split", "task"]].drop_duplicates()
    ds_rank = {d: i for i, d in enumerate(DATASET_ORDER)}
    key_df = key_df.assign(
        _ds=key_df["dataset"].map(lambda d: ds_rank.get(d, len(ds_rank))),
    ).sort_values(["_ds", "split", "task"], kind="mergesort")
    rows = [tuple(x) for x in key_df[["dataset", "split", "task"]].to_numpy()]
    return rows, key_df["dataset"].to_numpy()


def _draw_row_guides(ax, datasets, row_keys_ds):
    # horizontal separators between dataset blocks
    prev = None
    for i, ds in enumerate(row_keys_ds):
        if prev is not None and ds != prev:
            ax.axhline(i - 0.5, color="#222222", lw=0.8)
        prev = ds


def fig_heatmap_delta(cell_tests, fig_dir):
    rows, ds_per_row = _heatmap_row_order(cell_tests)
    n = len(rows)
    mat = np.full((n, len(BASELINES)), np.nan)
    ann = np.empty((n, len(BASELINES)), dtype=object)
    for i, (ds, split, task) in enumerate(rows):
        for j, base in enumerate(BASELINES):
            r = cell_tests[
                (cell_tests["dataset"] == ds)
                & (cell_tests["split"] == split)
                & (cell_tests["task"] == task)
                & (cell_tests["baseline"] == base)
            ]
            assert len(r) == 1, (ds, split, task, base, len(r))
            row = r.iloc[0]
            val = float(row["delta_pp"])
            mat[i, j] = val
            if bool(row["sig_holm"]):
                star = "**"
            elif bool(row["sig_bh"]):
                star = "*"
            else:
                star = ""
            ann[i, j] = f"{val:.1f}{star}"

    max_abs = np.nanmax(np.abs(mat))
    vmax = min(70.0, float(np.ceil(max_abs / 10.0) * 10.0))
    if vmax <= 0:
        vmax = 10.0
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    footnote = (
        "Merah = arm2-transfer lebih akurat; biru = baseline lebih akurat. Nilai = Δ akurasi (poin persen, 1 desimal). "
        "* = q_BH < 0,05 (Benjamini–Hochberg dalam keluarga 66 sel per baseline); "
        "** = p_Holm < 0,05 (Holm, lebih ketat; juga q_BH < 0,05). "
        "Uji: McNemar eksak dua sisi berpasangan per sel; CI 95% paired multinomial bootstrap ada di cell_tests.csv. "
        "arm2-transfer adalah DecisionBank-FT (transfer, bukan zero-shot); laya/julia/bekko adalah zero-shot. "
        "Baris dikelompokkan per dataset; garis horizontal memisahkan dataset."
    )
    footnote_wrapped = _wrap_footnote(footnote, 150)
    n_foot_lines = footnote_wrapped.count("\n") + 1
    foot_h = max(0.55, 0.175 * n_foot_lines + 0.25)
    fig_w = 12.5
    fig_h = max(14.0, 0.245 * n + 2.0 + foot_h)
    fig = plt.figure(figsize=(fig_w, fig_h), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[fig_h - foot_h, foot_h])
    ax = fig.add_subplot(gs[0])
    foot_ax = fig.add_subplot(gs[1])
    foot_ax.axis("off")

    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", norm=norm,
                   interpolation="nearest")
    ax.set_xticks(range(len(BASELINES)))
    ax.set_xticklabels([f"vs {b}" for b in BASELINES], fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", pad=4)

    ylabels = [f"{ds} | {split} | {task}" for ds, split, task in rows]
    ax.set_yticks(range(n))
    ax.set_yticklabels(ylabels, fontsize=7.3)
    ax.tick_params(axis="y", length=0, pad=3)
    _draw_row_guides(ax, None, ds_per_row)

    # cell borders subtle
    ax.set_xticks(np.arange(-0.5, len(BASELINES), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(n):
        for j in range(len(BASELINES)):
            val = mat[i, j]
            frac = abs(val) / vmax if vmax > 0 else 0.0
            txt_color = "white" if frac > 0.58 else "#111111"
            ax.text(j, i, ann[i, j], ha="center", va="center",
                    fontsize=7.0, color=txt_color)

    cbar = fig.colorbar(
        im, ax=ax, fraction=0.035, pad=0.015, aspect=72,
    )
    cbar.set_label("Δ akurasi (pp) = arm2-transfer − baseline", fontsize=9.5)
    cbar.ax.tick_params(labelsize=8.5)

    ax.set_title(
        "Selisih akurasi per sel: arm2-transfer vs baseline (66 sel, 3 baseline)",
        fontsize=11.5, fontweight="bold", pad=18,
    )
    foot_ax.text(
        0.5, 0.5, footnote_wrapped,
        ha="center", va="center", fontsize=7.6, transform=foot_ax.transAxes,
    )
    _save_figure(fig, fig_dir, "heatmap_delta_accuracy")
    plt.close(fig)


def fig_heatmap_accuracy(model_summary, cell_tests, cell_info, fig_dir):
    """Absolute cell accuracy for 4 models, rows as in delta heatmap."""
    rows, ds_per_row = _heatmap_row_order(cell_tests)
    n = len(rows)
    mat = np.zeros((n, len(MODELS)))
    for i, (ds, split, task) in enumerate(rows):
        info = cell_info[(ds, split, task)]
        for j, model in enumerate(MODELS):
            mat[i, j] = info["correct"][model] / info["n"]

    footnote = (
        "Nilai = akurasi sel (argmax probs vs label_index; 3 desimal). "
        "Tebal + † = model dengan akurasi tertinggi pada sel itu (seri: semua penanda). "
        "† adalah penanda peringkat baris, BUKAN signifikansi; untuk signifikansi berpasangan lihat heatmap_delta_accuracy. "
        "Kolom: arm2-transfer = DecisionBank-FT (transfer); laya/julia/bekko = zero-shot. "
        "Baris dikelompokkan per dataset; garis horizontal memisahkan dataset."
    )
    footnote_wrapped = _wrap_footnote(footnote, 150)
    n_foot_lines = footnote_wrapped.count("\n") + 1
    foot_h = max(0.55, 0.175 * n_foot_lines + 0.25)
    fig_w = 11.8
    fig_h = max(14.0, 0.245 * n + 2.0 + foot_h)
    fig = plt.figure(figsize=(fig_w, fig_h), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[fig_h - foot_h, foot_h])
    ax = fig.add_subplot(gs[0])
    foot_ax = fig.add_subplot(gs[1])
    foot_ax.axis("off")

    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0,
                   interpolation="nearest")
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(MODELS, fontsize=9.5)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", pad=4)

    ylabels = [f"{ds} | {split} | {task}" for ds, split, task in rows]
    ax.set_yticks(range(n))
    ax.set_yticklabels(ylabels, fontsize=7.3)
    ax.tick_params(axis="y", length=0, pad=3)
    _draw_row_guides(ax, None, ds_per_row)

    ax.set_xticks(np.arange(-0.5, len(MODELS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(n):
        row_max = np.max(mat[i])
        for j in range(len(MODELS)):
            val = mat[i, j]
            is_best = abs(val - row_max) < 1e-12
            txt_color = "white" if val < 0.55 else "#111111"
            label = f"{val:.3f}" + ("†" if is_best else "")
            ax.text(
                j, i, label, ha="center", va="center", fontsize=7.0,
                color=txt_color,
                fontweight="bold" if is_best else "normal",
            )

    cbar = fig.colorbar(
        im, ax=ax, fraction=0.035, pad=0.015, aspect=72,
    )
    cbar.set_label("Akurasi sel", fontsize=9.5)
    cbar.ax.tick_params(labelsize=8.5)

    ax.set_title(
        "Akurasi absolut per sel untuk 4 model (66 sel)",
        fontsize=11.5, fontweight="bold", pad=18,
    )
    foot_ax.text(
        0.5, 0.5, footnote_wrapped,
        ha="center", va="center", fontsize=7.6, transform=foot_ax.transAxes,
    )
    _save_figure(fig, fig_dir, "heatmap_model_accuracy")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default="/tmp/opencode/kernel-out2/results")
    ap.add_argument("--zip",
                    default="/tmp/opencode/kernel-out2/next-laya-fresh-results.zip")
    ap.add_argument("--metrics-dir", default="results-summary/v3-fresh-compare")
    ap.add_argument("--rank-info-dir", default="results-summary/v3-fresh-compare")
    ap.add_argument("--out-dir", default="results-summary/v3-fresh-compare/stats")
    ap.add_argument("--fig-dir", default="docs/figures")
    ap.add_argument("--bootstrap", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261228)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)

    # 1. Load & validate predictions
    records, meta_by_model = load_predictions(args.pred_dir, args.zip)
    cell_info = build_cells(records)
    if len(cell_info) != EXPECTED_CELLS:
        raise AssertionError(
            f"cells={len(cell_info)}, expected {EXPECTED_CELLS}"
        )
    datasets = sorted({k[0] for k in cell_info})
    if len(datasets) != EXPECTED_N_DATASETS:
        raise AssertionError(
            f"datasets={len(datasets)}, expected {EXPECTED_N_DATASETS}"
        )
    max_acc_diff, per_model_acc_diff = validate_against_metrics(
        records, cell_info, args.metrics_dir
    )

    # 2. Statistical tests
    cell_tests = compute_cell_tests(cell_info, args.bootstrap, args.seed)
    assert len(cell_tests) == EXPECTED_CELLS * len(BASELINES)
    wilcoxon_res = compute_wilcoxon(cell_tests)
    model_summary, models_meta = compute_model_summary(
        cell_info, records, args.metrics_dir, args.rank_info_dir,
        args.bootstrap, args.seed,
    )

    # Global multiple testing across all 198
    global_q = bh_adjust(cell_tests["mcnemar_p"].to_numpy())
    global_holm = holm_adjust(cell_tests["mcnemar_p"].to_numpy())
    sig_g_bh = global_q < 0.05
    sig_g_holm = global_holm < 0.05

    # 3. Write CSVs
    out_cell = cell_tests.copy()
    for col in ("acc_arm2", "acc_base", "delta_pp",
                "ci_low_pp", "ci_high_pp"):
        out_cell[col] = out_cell[col].astype(float).round(6)
    cell_csv = os.path.join(args.out_dir, "cell_tests.csv")
    out_cell.to_csv(cell_csv, index=False)

    out_summary = model_summary.copy()
    for col in ("micro_accuracy", "macro_cell_accuracy", "ci_low", "ci_high"):
        out_summary[col] = out_summary[col].astype(float).round(8)
    summary_csv = os.path.join(args.out_dir, "model_summary.csv")
    out_summary.to_csv(summary_csv, index=False)

    # 4. Per-baseline aggregate dict
    per_baseline = {}
    for base in BASELINES:
        sub = cell_tests[cell_tests["baseline"] == base].copy()
        wins = int((sub["delta_pp"] > 0).sum())
        ties = int((sub["delta_pp"] == 0).sum())
        losses = int((sub["delta_pp"] < 0).sum())
        sig_bh_sub = sub[sub["sig_bh"]]
        sig_holm_sub = sub[sub["sig_holm"]]

        def _cell_record(r):
            return {
                "dataset": r["dataset"],
                "split": r["split"],
                "task": r["task"],
                "n": int(r["n"]),
                "acc_arm2": float(r["acc_arm2"]),
                "acc_base": float(r["acc_base"]),
                "delta_pp": float(r["delta_pp"]),
                "a_both_correct": int(r["a_both_correct"]),
                "b_arm2_only": int(r["b_arm2_only"]),
                "c_base_only": int(r["c_base_only"]),
                "d_neither": int(r["d_neither"]),
                "mcnemar_p": float(r["mcnemar_p"]),
                "q_bh": float(r["q_bh"]),
                "p_holm": float(r["p_holm"]),
                "ci_low_pp": float(r["ci_low_pp"]),
                "ci_high_pp": float(r["ci_high_pp"]),
                "sig_bh": bool(r["sig_bh"]),
                "sig_holm": bool(r["sig_holm"]),
            }

        pos_sig = sig_bh_sub[sig_bh_sub["delta_pp"] > 0].sort_values(
            "delta_pp", ascending=False
        )
        neg_sig = sig_bh_sub[sig_bh_sub["delta_pp"] < 0].sort_values(
            "delta_pp", ascending=True
        )
        w = wilcoxon_res[base]
        per_baseline[base] = {
            "n_cells": int(len(sub)),
            "wins_arm2": wins,
            "ties": ties,
            "losses_arm2": losses,
            "median_delta_pp": float(np.median(sub["delta_pp"])),
            "mean_delta_pp": float(np.mean(sub["delta_pp"])),
            "n_sig_bh": int(len(sig_bh_sub)),
            "n_sig_bh_positive": int(
                (sig_bh_sub["delta_pp"] > 0).sum()
            ),
            "n_sig_bh_negative": int(
                (sig_bh_sub["delta_pp"] < 0).sum()
            ),
            "n_sig_holm": int(len(sig_holm_sub)),
            "n_sig_holm_positive": int(
                (sig_holm_sub["delta_pp"] > 0).sum()
            ),
            "n_sig_holm_negative": int(
                (sig_holm_sub["delta_pp"] < 0).sum()
            ),
            "wilcoxon": w,
            "top_significant_positive": [
                _cell_record(r) for _, r in pos_sig.head(5).iterrows()
            ],
            "top_significant_negative": [
                _cell_record(r) for _, r in neg_sig.head(5).iterrows()
            ],
        }

    # 5. Figure files
    fig_pareto_params_accuracy(model_summary, models_meta, args.fig_dir)
    fig_pareto_per_dataset(model_summary, args.fig_dir)
    fig_heatmap_delta(cell_tests, args.fig_dir)
    fig_heatmap_accuracy(model_summary, cell_tests, cell_info, args.fig_dir)

    # 6. summary.json
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_commit = None

    summary_obj = {
        "generated_by": "scripts/stat_fresh_compare.py",
        "provenance": {
            "pred_dir": os.path.abspath(args.pred_dir),
            "zip_fallback": os.path.abspath(args.zip) if args.zip else None,
            "metrics_dir": os.path.abspath(args.metrics_dir),
            "rank_info_dir": os.path.abspath(args.rank_info_dir),
            "out_dir": os.path.abspath(args.out_dir),
            "fig_dir": os.path.abspath(args.fig_dir),
            "git_commit": git_commit,
            "seed": args.seed,
            "bootstrap_reps": args.bootstrap,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "params_m": PARAMS_M,
        },
        "data_validation": {
            "models": MODELS,
            "expected_rows": EXPECTED_ROWS,
            "expected_labeled": EXPECTED_LABELED,
            "expected_cells": EXPECTED_CELLS,
            "expected_datasets": EXPECTED_N_DATASETS,
            "observed": meta_by_model,
            "uid_sets_identical": True,
            "labels_identical": True,
            "max_abs_metric_accuracy_diff": float(max_acc_diff),
            "max_abs_metric_accuracy_diff_per_model": {
                k: float(v) for k, v in per_model_acc_diff.items()
            },
            "metric_accuracy_match_tolerance": ACC_MATCH_TOL,
            "datasets": datasets,
        },
        "methods": {
            "cell_test": (
                "Two-sided exact McNemar per cell (paired): "
                "p = binomtest(b, b+c, 0.5).pvalue, p=1 if b+c=0. "
                "b = arm2 correct & baseline wrong; c = arm2 wrong & baseline correct. "
                "delta_pp = (b-c)/n*100."
            ),
            "paired_ci": (
                "Paired multinomial bootstrap over joint counts (a,b,c,d), "
                f"{args.bootstrap} reps, fixed seed, percentile 2.5/97.5."
            ),
            "multiple_testing": (
                "Within each baseline family of 66 cells: Benjamini-Hochberg q_bh "
                "and Holm-adjusted p_holm. Global BH/Holm over all 198 reported "
                "for summary only."
            ),
            "wilcoxon_sensitivity": (
                "Cell-level Wilcoxon signed-rank two-sided on 66 cell deltas "
                "(zero_method default); Holm across 3 baseline p-values. "
                "Secondary/descriptive only: cells are not an independent random sample."
            ),
            "cluster_bootstrap_ci": (
                "Model micro accuracy CI: resample cells with replacement "
                f"{args.bootstrap} reps, fixed seed, weight by cell n; "
                "within-dataset scope resamples cells in that dataset only."
            ),
            "pareto": (
                "Non-dominated set minimizing x (params_m or max eval seconds) "
                "and maximizing overall or within-dataset micro accuracy."
            ),
            "heatmap_stars": (
                "* = q_bh < 0.05 within 66-cell baseline family; "
                "** = p_holm < 0.05 (stricter, implies q_bh < 0.05)."
            ),
        },
        "model_summary": [
            {
                "model": r["model"],
                "scope": r["scope"],
                "n_rows": int(r["n_rows"]),
                "n_cells": int(r["n_cells"]),
                "micro_accuracy": float(r["micro_accuracy"]),
                "macro_cell_accuracy": float(r["macro_cell_accuracy"]),
                "ci_low": float(r["ci_low"]),
                "ci_high": float(r["ci_high"]),
                "params_m": float(r["params_m"]),
                "eval_seconds_max_rank": float(r["eval_seconds_max_rank"]),
                "peak_alloc_mb_max_rank": float(r["peak_alloc_mb_max_rank"]),
            }
            for _, r in model_summary.iterrows()
        ],
        "model_runtime": models_meta,
        "baseline_results": per_baseline,
        "global_multiple_testing": {
            "n_tests": int(len(cell_tests)),
            "n_sig_bh": int(sig_g_bh.sum()),
            "n_sig_bh_positive": int(
                np.sum(sig_g_bh & (cell_tests["delta_pp"] > 0).to_numpy())
            ),
            "n_sig_bh_negative": int(
                np.sum(sig_g_bh & (cell_tests["delta_pp"] < 0).to_numpy())
            ),
            "n_sig_holm": int(sig_g_holm.sum()),
            "n_sig_holm_positive": int(
                np.sum(sig_g_holm & (cell_tests["delta_pp"] > 0).to_numpy())
            ),
            "n_sig_holm_negative": int(
                np.sum(sig_g_holm & (cell_tests["delta_pp"] < 0).to_numpy())
            ),
        },
        "caveats": [
            "Overall micro/macro and Pareto plots are descriptive pooled summaries; "
            "protocol forbids pooled claims across datasets. Per-dataset facets and "
            "per-cell tests are the primary evidence.",
            "arm2-transfer is DecisionBank fine-tuned (transfer, not zero-shot); "
            "laya-zs, julia-zs, bekko-zs are true zero-shot. The comparison is "
            "transfer vs zero-shot, so it cannot isolate architecture/model quality.",
            "Rows within a cell are clustered (shared question/state variants); "
            "McNemar p-values treat rows as independent and may be anti-conservative.",
            "66 cells are not a random sample of tasks/datasets; Wilcoxon across cells "
            "is secondary/descriptive, and multiple testing is post-hoc.",
            "Eval time is one 2xT4 run including preprocessing, not a controlled "
            "latency benchmark; memory is peak allocated per rank.",
            "FT target runs (RUN_FT) and Laya donor DecisionBank baseline are not run; "
            "no protocol-level claim that Next-Laya is 'more accurate than Laya'." ,
        ],
    }
    summary_json = os.path.join(args.out_dir, "summary.json")
    with open(summary_json, "w", encoding="utf-8") as fh:
        json.dump(summary_obj, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    # 7. Console output
    print("=== Validation ===")
    for m in MODELS:
        mm = meta_by_model[m]
        print(
            f"  {m}: rows={mm['rows']} labeled={mm['labeled']} "
            f"cells={mm['cells']} skipped={mm['skipped']} errors={mm['errors']} "
            f"truncated={mm['truncated']}"
        )
    print(f"  UID sets identical: True; labels identical: True")
    print(f"  max |recomputed accuracy - committed metrics| = {max_acc_diff:.3e}")
    print("=== Per-baseline results (arm2-transfer minus baseline) ===")
    for base in BASELINES:
        r = per_baseline[base]
        print(
            f"  vs {base}: W/T/L={r['wins_arm2']}/{r['ties']}/{r['losses_arm2']} "
            f"median={r['median_delta_pp']:.2f}pp mean={r['mean_delta_pp']:.2f}pp "
            f"BH sig={r['n_sig_bh']} (+{r['n_sig_bh_positive']}/-{r['n_sig_bh_negative']}) "
            f"Holm sig={r['n_sig_holm']} (+{r['n_sig_holm_positive']}/-{r['n_sig_holm_negative']}) "
            f"Wilcoxon p={r['wilcoxon']['pvalue']:.4g} "
            f"p_holm={r['wilcoxon']['p_holm_across_baselines']:.4g}"
        )
    print("=== Outputs ===")
    for p in [
        cell_csv, summary_csv, summary_json,
        os.path.join(args.fig_dir, "pareto_params_accuracy.png"),
        os.path.join(args.fig_dir, "pareto_params_accuracy.pdf"),
        os.path.join(args.fig_dir, "pareto_per_dataset.png"),
        os.path.join(args.fig_dir, "pareto_per_dataset.pdf"),
        os.path.join(args.fig_dir, "heatmap_delta_accuracy.png"),
        os.path.join(args.fig_dir, "heatmap_delta_accuracy.pdf"),
        os.path.join(args.fig_dir, "heatmap_model_accuracy.png"),
        os.path.join(args.fig_dir, "heatmap_model_accuracy.pdf"),
    ]:
        print(f"  {p}")


if __name__ == "__main__":
    main()
