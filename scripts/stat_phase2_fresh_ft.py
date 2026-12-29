#!/usr/bin/env python3
"""Phase 2 RUN_FT statistical analysis (deterministic, CPU only).

Implements `.slim/deepwork/sota-hardening/phase2-stats-spec.md` section 2 for
the 12 locked RUN_FT runs:
  {decisiongator, routing, refusal} x {arm2, laya, julia, bekko}

Inputs: extracted results/manifest.json + per-run preds/metrics beneath
--pred-dir (or --zip fallback extracted under /tmp/opencode), locked manifests
under --manifests-dir, optional v3 cell_tests.csv for the descriptive
arm2-ft vs arm2-transfer table.

Outputs (deterministic, no timestamps):
  cell_tests.csv, run_status.csv, model_summary.csv,
  adaptation_descriptive.csv (when reference available),
  summary.json, validation.json, summary.md

Honest statuses: non-complete/invalid/unavailable inputs never get invented
metric or test numbers. No pooling across datasets or across baselines.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import fresh_compare as fc  # noqa: E402  (pure metric helpers; no torch at import)
import stat_fresh_compare as sfc  # noqa: E402  (pure bh/holm/bootstrap helpers)
import stat_robustness as srob  # noqa: E402  (pure exact_mcnemar_p helper)

SEED = 20261228
N_BOOT = 4000
ACC_MATCH_TOL = 2e-6
EXPECTED_TOTAL_EVAL_ROWS = 10612
EXPECTED_ROWS_PER_MODEL = 2653
EXPECTED_METRIC_CELLS_PER_MODEL = 9
EXPECTED_METRIC_CELL_ROWS_ALL = 36
EXPECTED_PRIMARY_TESTS = 27
EXPECTED_FAMILIES = 9

DATASET_ORDER = ("decisiongator", "routing", "refusal")
MODELS = ("arm2", "laya", "julia", "bekko")
BASELINES = ("laya", "julia", "bekko")
DS_CANONICAL = {
    "decisiongator": "decisiongator",
    "routing": "tamarillo_routing",
    "refusal": "tamarillo_refusal",
}
FT_SETS_EVAL = {
    "decisiongator": [
        "decisiongator__test__yes_no.jsonl",
        "decisiongator__test__choices.jsonl",
        "decisiongator__validation__yes_no.jsonl",
        "decisiongator__validation__choices.jsonl",
    ],
    "routing": [
        "tamarillo_routing__phi4_ood_test__routing.jsonl",
        "tamarillo_routing__val__routing.jsonl",
    ],
    "refusal": [
        "tamarillo_refusal__synth_stress_test__refusal.jsonl",
        "tamarillo_refusal__phi4_disclaimer_stress__refusal.jsonl",
        "tamarillo_refusal__synth_val__refusal.jsonl",
    ],
}
LOCKED_FILE_ROWS = {
    "decisiongator__test__yes_no.jsonl": 480,
    "decisiongator__test__choices.jsonl": 80,
    "decisiongator__validation__yes_no.jsonl": 352,
    "decisiongator__validation__choices.jsonl": 34,
    "tamarillo_routing__phi4_ood_test__routing.jsonl": 334,
    "tamarillo_routing__val__routing.jsonl": 414,
    "tamarillo_refusal__synth_stress_test__refusal.jsonl": 534,
    "tamarillo_refusal__phi4_disclaimer_stress__refusal.jsonl": 252,
    "tamarillo_refusal__synth_val__refusal.jsonl": 173,
}
EXPECTED_EVAL_ROWS = {"decisiongator": 946, "routing": 748, "refusal": 959}
EXPECTED_CELLS = {"decisiongator": 4, "routing": 2, "refusal": 3}
ACCEPTED_STATUSES = ("complete", "ft_failed", "eval_failed", "merge_failed",
                     "timeout", "not_run")
REQUIRED_PRED_FIELDS = ("uid", "dataset", "split", "task", "qtype", "k",
                        "label_index", "target", "probs", "truncated", "skipped",
                        "skip_reason", "error")
CALIBRATION_FIELDS = ("loss", "ece", "brier", "brier_top1", "mean_confidence")
MODEL_SUMMARY_COLUMNS = [
    "model", "label", "run_id", "dataset_key", "dataset", "split", "task",
    "n_rows", "n_labeled", "n_unlabeled_excluded", "n_scored", "n_skipped",
    "n_errors", "n_truncated", "truncated_pct", "accuracy", "loss", "ece",
    "brier", "brier_top1", "mean_confidence", "descriptive_only",
]
CELL_TEST_COLUMNS = [
    "pair", "baseline", "dataset", "split", "task", "n",
    "acc_arm2_ft", "acc_base_ft", "delta_pp",
    "a_both_correct", "b_arm2_only", "c_base_only", "d_neither",
    "mcnemar_p", "q_bh", "p_holm", "ci_low_pp", "ci_high_pp",
    "sig_bh", "sig_holm", "family_size_locked", "n_tests_available",
    "family_complete", "run_status_arm2", "run_status_base",
    "dataset_key", "arm2_run_id", "baseline_run_id",
]
RUN_STATUS_COLUMNS = [
    "run_id", "model", "dataset_key", "dataset", "label",
    "manifest_status", "status", "valid_output", "cells_complete",
    "cells_expected", "error", "failed_stage", "validation_error",
    "expected_rows", "observed_rows", "missing_uids", "extra_uids",
    "duplicate_uids", "n_truncated", "n_skipped", "n_errors",
]


def fatal(msg: str):
    print(f"FATAL: {msg}", file=sys.stderr)
    raise SystemExit(2)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path, what: str):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        fatal(f"{what} is not valid JSON: {path}: {type(exc).__name__}: {exc}")


def fmt_float(x, digits=6):
    if x is None:
        return ""
    return f"{float(x):.{digits}f}"


def fmt_p(x):
    if x is None:
        return ""
    return repr(float(x))


def csv_cell(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    return v


def write_csv_deterministic(path: Path, fieldnames, rows, formatters=None):
    formatters = formatters or {}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(fieldnames)
        for row in rows:
            out = []
            for k in fieldnames:
                v = row.get(k)
                if k in formatters:
                    v = formatters[k](v)
                else:
                    v = csv_cell(v)
                out.append(v)
            w.writerow(out)


# ---------------------------------------------------------------------------
# Locked manifests / input resolution
# ---------------------------------------------------------------------------

def load_locked_manifests(manifests_dir):
    base = Path(manifests_dir)
    if not base.is_dir():
        fatal(f"--manifests-dir does not exist: {base}")
    locked = {}
    for ds_key in DATASET_ORDER:
        canonical = DS_CANONICAL[ds_key]
        cells = []
        cell_rows = {}
        uid_meta = {}
        all_uids = set()
        file_rows = {}
        for fname in FT_SETS_EVAL[ds_key]:
            path = base / fname
            if not path.is_file():
                fatal(f"locked manifest missing: {path}")
            stem = fname[:-len(".jsonl")]
            parts = stem.split("__")
            if len(parts) != 3 or parts[0] != canonical:
                fatal(f"unexpected locked eval filename: {fname}")
            cell = (canonical, parts[1], parts[2])
            expected = LOCKED_FILE_ROWS[fname]
            rows = []
            file_uids = set()
            with open(path, encoding="utf-8") as fh:
                for ln, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception as exc:  # noqa: BLE001
                        fatal(f"{path}:{ln} invalid JSON: {exc}")
                    uid = r.get("uid")
                    if not uid:
                        fatal(f"{path}:{ln} missing uid")
                    if uid in file_uids or uid in all_uids:
                        fatal(f"duplicate locked manifest uid {uid} in {fname}")
                    if (r.get("dataset"), r.get("split"), r.get("task")) != cell:
                        fatal(f"{path}:{ln} cell metadata mismatch for {uid}")
                    li = r.get("label_index")
                    tgt = r.get("target")
                    opts = r.get("options") or []
                    q = r.get("question") or {}
                    if li is None or not isinstance(li, int):
                        fatal(f"{path}:{ln} row not fully labeled: {uid}")
                    if not isinstance(tgt, list) or len(tgt) != len(opts):
                        fatal(f"{path}:{ln} target/options mismatch: {uid}")
                    meta = {
                        "uid": uid,
                        "dataset": canonical,
                        "split": parts[1],
                        "task": parts[2],
                        "qtype": q.get("type"),
                        "k": len(opts),
                        "label_index": int(li),
                        "target": [float(x) for x in tgt],
                    }
                    rows.append(meta)
                    file_uids.add(uid)
                    all_uids.add(uid)
                    uid_meta[uid] = meta
            if len(rows) != expected:
                fatal(f"locked manifest {fname} rows={len(rows)} != expected {expected}")
            file_rows[fname] = len(rows)
            cells.append(cell)
            cell_rows[cell] = rows
        if len(cells) != EXPECTED_CELLS[ds_key]:
            fatal(f"{ds_key}: locked cells={len(cells)} != {EXPECTED_CELLS[ds_key]}")
        if sum(file_rows.values()) != EXPECTED_EVAL_ROWS[ds_key]:
            fatal(f"{ds_key}: locked eval rows mismatch")
        locked[ds_key] = {
            "dataset_key": ds_key,
            "dataset": canonical,
            "eval_files": list(FT_SETS_EVAL[ds_key]),
            "cells": cells,
            "cell_rows": cell_rows,
            "uid_meta": uid_meta,
            "uids": all_uids,
            "file_rows": file_rows,
        }
    return locked


def resolve_input_manifest(args):
    zip_path = Path(args.zip) if args.zip else None
    pred_dir_arg = Path(args.pred_dir) if args.pred_dir else None
    if pred_dir_arg is not None:
        mpath = pred_dir_arg / "manifest.json"
        if mpath.is_file():
            return pred_dir_arg, mpath, False, None
    if zip_path is not None and zip_path.is_file():
        tmp_base = Path("/tmp/opencode")
        if not tmp_base.is_dir():
            tmp_base = Path(tempfile.gettempdir())
        tmp_dir = Path(tempfile.mkdtemp(prefix="stat_phase2_fresh_ft_zip_", dir=str(tmp_base)))
        try:
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(tmp_dir)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp_dir, ignore_errors=True)
            fatal(f"failed to extract --zip {zip_path}: {exc}")
        candidates = [tmp_dir / "results" / "manifest.json", tmp_dir / "manifest.json"]
        for cand in candidates:
            if cand.is_file():
                return cand.parent, cand, True, tmp_dir
        shutil.rmtree(tmp_dir, ignore_errors=True)
        fatal(f"--zip {zip_path} has no results/manifest.json")
    shown = pred_dir_arg / "manifest.json" if pred_dir_arg is not None else "<no --pred-dir>"
    fatal(
        f"RUN_FT manifest.json not found: {shown}; "
        f"--zip fallback absent or invalid ({zip_path}). No outputs written."
    )


# ---------------------------------------------------------------------------
# Per-run validation
# ---------------------------------------------------------------------------

def _is_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _targets_equal(a, b, tol=1e-12):
    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if not (_is_number(x) and _is_number(y)):
            return False
        if abs(float(x) - float(y)) > tol:
            return False
    return True


def read_and_validate_preds(run_dir: Path, locked_ds, label: str):
    errors = []
    details = {
        "run_dir": str(run_dir),
        "pred_rank0_present": False,
        "pred_rank1_present": False,
        "per_rank_rows": {},
        "observed_rows": 0,
        "missing_uids": None,
        "extra_uids": None,
        "duplicate_uids": 0,
        "malformed_lines": 0,
        "missing_fields_count": 0,
        "field_mismatch_count": 0,
        "label_mismatch_count": 0,
        "target_mismatch_count": 0,
        "cell_metadata_mismatch_count": 0,
        "qtype_k_mismatch_count": 0,
        "probs_invalid_count": 0,
        "n_skipped": 0,
        "n_errors": 0,
        "n_truncated": 0,
    }
    preds_dir = run_dir / "preds"
    preds = {}
    order = []
    locked_meta = locked_ds["uid_meta"]
    locked_uids = locked_ds["uids"]
    for rank in (0, 1):
        p = preds_dir / f"pred_rank{rank}.jsonl"
        key = f"pred_rank{rank}_present"
        if not p.is_file():
            errors.append(f"missing preds/pred_rank{rank}.jsonl")
            continue
        if p.stat().st_size == 0:
            errors.append(f"empty preds/pred_rank{rank}.jsonl")
            continue
        details[key] = True
        n_rank = 0
        with open(p, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception as exc:  # noqa: BLE001
                    details["malformed_lines"] += 1
                    errors.append(f"{p.name}:{ln} invalid JSON: {exc}")
                    continue
                if not isinstance(rec, dict):
                    details["malformed_lines"] += 1
                    errors.append(f"{p.name}:{ln} not an object")
                    continue
                n_rank += 1
                details["observed_rows"] += 1
                uid = rec.get("uid")
                if not uid:
                    details["malformed_lines"] += 1
                    errors.append(f"{p.name}:{ln} missing uid")
                    continue
                missing = [k for k in REQUIRED_PRED_FIELDS if k not in rec]
                if missing:
                    details["missing_fields_count"] += 1
                    errors.append(f"{p.name}:{ln} uid={uid} missing fields {missing}")
                if uid in preds:
                    details["duplicate_uids"] += 1
                    errors.append(f"duplicate prediction uid {uid} ({p.name}:{ln})")
                    continue
                preds[uid] = rec
                order.append(uid)
                if uid not in locked_meta:
                    continue
                meta = locked_meta[uid]
                if (rec.get("dataset") != meta["dataset"]
                        or rec.get("split") != meta["split"]
                        or rec.get("task") != meta["task"]):
                    details["cell_metadata_mismatch_count"] += 1
                    errors.append(
                        f"uid={uid} metadata mismatch: "
                        f"{(rec.get('dataset'), rec.get('split'), rec.get('task'))} != "
                        f"{(meta['dataset'], meta['split'], meta['task'])}"
                    )
                if (rec.get("qtype") != meta["qtype"]
                        or rec.get("k") != meta["k"]):
                    details["qtype_k_mismatch_count"] += 1
                    errors.append(
                        f"uid={uid} qtype/k mismatch: "
                        f"{rec.get('qtype')}/{rec.get('k')} vs "
                        f"{meta['qtype']}/{meta['k']}"
                    )
                if rec.get("label_index") != meta["label_index"]:
                    details["label_mismatch_count"] += 1
                    errors.append(
                        f"uid={uid} label_index mismatch: "
                        f"{rec.get('label_index')} != {meta['label_index']}"
                    )
                if not _targets_equal(rec.get("target"), meta["target"]):
                    details["target_mismatch_count"] += 1
                    details["field_mismatch_count"] += 1
                    errors.append(f"uid={uid} target mismatch vs locked manifest")
                skipped = bool(rec.get("skipped"))
                has_error = bool(rec.get("error"))
                if skipped:
                    details["n_skipped"] += 1
                elif has_error:
                    details["n_errors"] += 1
                if rec.get("truncated"):
                    details["n_truncated"] += 1
                if not skipped and not has_error:
                    probs = rec.get("probs")
                    ok = (
                        isinstance(probs, list)
                        and len(probs) == meta["k"]
                        and all(_is_number(x) and np.isfinite(float(x)) for x in probs)
                    )
                    if not ok:
                        details["probs_invalid_count"] += 1
                        errors.append(f"uid={uid} invalid probs for k={meta['k']}")
        details["per_rank_rows"][str(rank)] = n_rank
        if n_rank == 0:
            errors.append(f"preds/pred_rank{rank}.jsonl has no rows")
    pred_uids = set(preds)
    missing = sorted(locked_uids - pred_uids)
    extra = sorted(pred_uids - locked_uids)
    details["missing_uids"] = len(missing)
    details["extra_uids"] = len(extra)
    if missing:
        errors.append(
            f"prediction uid union missing {len(missing)} locked uid(s), "
            f"e.g. {missing[:3]}"
        )
    if extra:
        errors.append(
            f"prediction uid union has {len(extra)} extra uid(s), "
            f"e.g. {extra[:3]}"
        )
    if len(pred_uids) != len(locked_uids):
        errors.append(
            f"prediction uid union size {len(pred_uids)} != locked {len(locked_uids)}"
        )
    return preds, order, errors, details


def _cmp_int(computed, committed, field, cell_key):
    if committed is None:
        return [f"{cell_key}: committed metrics missing integer field {field}"]
    try:
        cval = int(committed)
    except Exception:  # noqa: BLE001
        return [f"{cell_key}: committed {field}={committed!r} not integer"]
    if int(computed) != cval:
        return [f"{cell_key}: {field} mismatch computed={computed} committed={cval}"]
    return []


def _cmp_float(computed, committed, field, cell_key, tol, required):
    if (committed is None or committed == "") and computed is None:
        return [], None, True
    if committed is None or committed == "":
        if required:
            return [f"{cell_key}: committed metrics missing required field {field}"], None, False
        return [], None, True
    if computed is None:
        return [f"{cell_key}: computed {field}=None but committed={committed!r}"], None, False
    try:
        cval = float(committed)
    except Exception:  # noqa: BLE001
        return [f"{cell_key}: committed {field}={committed!r} not numeric"], None, False
    diff = abs(float(computed) - cval)
    if diff > tol:
        return [
            f"{cell_key}: {field} diff={diff:.3e} > tol {tol:.1e} "
            f"(computed={computed!r}, committed={cval!r})"
        ], diff, False
    return [], diff, True


def recompute_metrics_and_validate(run_dir: Path, locked_ds, label: str, preds):
    errors = []
    details = {
        "metrics_json_present": False,
        "metrics_csv_present": False,
        "metrics_max_abs_diff": None,
        "metrics_optional_missing_fields": [],
        "metrics_csv_max_abs_diff": None,
        "cells": [],
    }
    metr_dir = run_dir / "metrics"
    json_p = metr_dir / "metrics.json"
    csv_p = metr_dir / "metrics.csv"
    if not json_p.is_file():
        errors.append("missing metrics/metrics.json")
    if not csv_p.is_file():
        errors.append("missing metrics/metrics.csv")
    if errors:
        return None, errors, details
    details["metrics_json_present"] = True
    details["metrics_csv_present"] = True
    try:
        mobj = json.loads(json_p.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        errors.append(f"metrics/metrics.json invalid JSON: {exc}")
        return None, errors, details
    if not isinstance(mobj, dict):
        errors.append("metrics/metrics.json root is not an object")
        return None, errors, details
    if mobj.get("model") != label:
        errors.append(f"metrics.json model={mobj.get('model')!r} != {label!r}")
    if mobj.get("mode") != "ft":
        errors.append(f"metrics.json mode={mobj.get('mode')!r} != 'ft'")
    if mobj.get("temperature_secondary"):
        errors.append("metrics.json temperature_secondary is truthy (raw only expected)")
    rows = mobj.get("rows")
    if not isinstance(rows, list):
        errors.append("metrics.json rows missing/not list")
        return None, errors, details
    if len(rows) != len(locked_ds["cells"]):
        errors.append(
            f"metrics.json rows={len(rows)} != expected cells={len(locked_ds['cells'])}"
        )
    by_cell = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            errors.append(f"metrics.json rows[{i}] not object")
            continue
        key = (row.get("dataset"), row.get("split"), row.get("task"))
        if key in by_cell:
            errors.append(f"metrics.json duplicate cell {key}")
            continue
        by_cell[key] = row
    expected_keys = set(locked_ds["cells"])
    if set(by_cell) != expected_keys:
        errors.append(
            f"metrics.json cell set mismatch: missing={sorted(expected_keys - set(by_cell))} "
            f"extra={sorted(set(by_cell) - expected_keys)}"
        )
    computed_by_cell = {}
    overall_max = 0.0
    optional_missing_all = set()
    for cell in locked_ds["cells"]:
        label_cell = f"{cell[0]}/{cell[1]}/{cell[2]}"
        mrows = locked_ds["cell_rows"][cell]
        n_lab = 0
        n_unlab = 0
        n_skip = 0
        n_err = 0
        n_trunc = 0
        recs = []
        for meta in mrows:
            uid = meta["uid"]
            pr = preds.get(uid) if preds is not None else None
            if meta["label_index"] is not None:
                n_lab += 1
            else:
                n_unlab += 1
            if pr is None:
                continue
            if pr.get("skipped"):
                n_skip += 1
                continue
            if pr.get("error"):
                n_err += 1
                continue
            if pr.get("truncated"):
                n_trunc += 1
            if meta["label_index"] is None:
                continue
            recs.append({
                "probs": [float(x) for x in pr["probs"]],
                "target": [float(x) for x in meta["target"]],
                "label_index": int(meta["label_index"]),
            })
        m = fc.compute_metrics(recs)
        computed = {
            "model": label, "mode": "ft",
            "dataset": cell[0], "split": cell[1], "task": cell[2],
            "n_rows": len(mrows), "n_labeled": n_lab,
            "n_unlabeled_excluded": n_unlab,
            "n_scored": len(recs), "n_skipped": n_skip,
            "n_truncated": n_trunc, "n_errors": n_err,
            "n": m["n"], "accuracy": m["accuracy"], "loss": m["loss"],
            "ece": m["ece"], "brier": m["brier"],
            "brier_top1": m["brier_top1"], "mean_confidence": m["mean_confidence"],
        }
        computed_by_cell[cell] = computed
        committed = by_cell.get(cell)
        cell_detail = {
            "dataset": cell[0], "split": cell[1], "task": cell[2],
            "expected_rows": len(mrows),
            "recomputed_n_scored": computed["n_scored"],
            "recomputed_accuracy": computed["accuracy"],
            "recomputed_n_truncated": computed["n_truncated"],
            "recomputed_n_skipped": computed["n_skipped"],
            "recomputed_n_errors": computed["n_errors"],
            "committed_accuracy": None,
            "max_abs_diff": None,
            "optional_missing": [],
            "errors": [],
        }
        if committed is None:
            cell_detail["errors"].append("missing committed metrics row")
            errors.append(f"{label_cell}: missing committed metrics row")
            details["cells"].append(cell_detail)
            continue
        cell_errs = []
        if committed.get("model") != label:
            cell_errs.append(f"metrics row model={committed.get('model')!r} != {label!r}")
        if committed.get("mode") != "ft":
            cell_errs.append(f"metrics row mode={committed.get('mode')!r} != 'ft'")
        cell_detail["committed_accuracy"] = committed.get("accuracy")
        for field in ("n_rows", "n_labeled", "n_unlabeled_excluded", "n_scored",
                      "n_skipped", "n_truncated", "n_errors"):
            if field in committed or field in ("n_rows", "n_labeled", "n_scored",
                                               "n_skipped", "n_errors", "n_truncated"):
                cell_errs.extend(_cmp_int(computed[field], committed.get(field),
                                          field, label_cell))
        if "n" in committed:
            cell_errs.extend(_cmp_int(computed["n"], committed.get("n"), "n", label_cell))
        ferrs, fdiff, _ = _cmp_float(computed["accuracy"], committed.get("accuracy"),
                                     "accuracy", label_cell, ACC_MATCH_TOL, True)
        cell_errs.extend(ferrs)
        cell_max = fdiff or 0.0
        optional_missing = []
        for field in CALIBRATION_FIELDS:
            if field not in committed or committed.get(field) is None or committed.get(field) == "":
                optional_missing.append(field)
                optional_missing_all.add(field)
                continue
            ferrs, fdiff, _ = _cmp_float(computed[field], committed.get(field),
                                         field, label_cell, ACC_MATCH_TOL, False)
            cell_errs.extend(ferrs)
            if fdiff is not None:
                cell_max = max(cell_max, fdiff)
        cell_detail["optional_missing"] = optional_missing
        cell_detail["max_abs_diff"] = cell_max
        cell_detail["errors"] = cell_errs
        overall_max = max(overall_max, cell_max)
        for e in cell_errs:
            errors.append(e)
        details["cells"].append(cell_detail)
    details["metrics_max_abs_diff"] = overall_max
    details["metrics_optional_missing_fields"] = sorted(optional_missing_all)

    # metrics.csv existence/schema/value agreement with metrics.json
    try:
        with open(csv_p, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            csv_fields = reader.fieldnames or []
            csv_rows = list(reader)
        missing_cols = [c for c in fc.METRIC_FIELDS if c not in csv_fields]
        if missing_cols:
            errors.append(f"metrics.csv missing columns {missing_cols}")
        if len(csv_rows) != len(by_cell):
            errors.append(
                f"metrics.csv rows={len(csv_rows)} != metrics.json cells={len(by_cell)}"
            )
        csv_by_cell = {}
        for i, r in enumerate(csv_rows):
            key = (r.get("dataset"), r.get("split"), r.get("task"))
            if key in csv_by_cell:
                errors.append(f"metrics.csv duplicate cell {key}")
                continue
            csv_by_cell[key] = r
        if set(csv_by_cell) != set(by_cell):
            errors.append("metrics.csv cell set differs from metrics.json")
        csv_max = 0.0
        for key, jr in by_cell.items():
            cr = csv_by_cell.get(key)
            if cr is None:
                continue
            for field in fc.METRIC_FIELDS:
                jv = jr.get(field)
                cv = cr.get(field)
                if field in ("model", "mode", "dataset", "split", "task"):
                    if str(jv) != str(cv):
                        errors.append(
                            f"metrics.csv {key}: {field}={cv!r} != json {jv!r}"
                        )
                    continue
                if jv is None or jv == "":
                    if cv not in (None, ""):
                        errors.append(
                            f"metrics.csv {key}: {field}={cv!r} but json is null"
                        )
                    continue
                if cv is None or cv == "":
                    errors.append(f"metrics.csv {key}: missing {field}")
                    continue
                if isinstance(jv, (int, float)) and not isinstance(jv, bool):
                    try:
                        diff = abs(float(jv) - float(cv))
                    except Exception:  # noqa: BLE001
                        errors.append(f"metrics.csv {key}: {field}={cv!r} not numeric")
                        continue
                    csv_max = max(csv_max, diff)
                    if diff > ACC_MATCH_TOL:
                        errors.append(
                            f"metrics.csv {key}: {field} differs from json by {diff:.3e}"
                        )
        details["metrics_csv_max_abs_diff"] = csv_max
    except Exception as exc:  # noqa: BLE001
        errors.append(f"metrics/metrics.csv parse error: {exc}")

    return computed_by_cell, errors, details


def build_correctness(locked_ds, preds):
    """Per-cell uid -> 1 correct / 0 wrong / None skipped-or-error."""
    out = {}
    for cell in locked_ds["cells"]:
        cmap = {}
        for meta in locked_ds["cell_rows"][cell]:
            pr = preds.get(meta["uid"])
            if pr is None:
                cmap[meta["uid"]] = None
                continue
            if pr.get("skipped") or pr.get("error"):
                cmap[meta["uid"]] = None
                continue
            probs = [float(x) for x in pr["probs"]]
            pred = max(range(len(probs)), key=lambda i: probs[i])
            cmap[meta["uid"]] = 1 if pred == int(meta["label_index"]) else 0
        out[cell] = cmap
    return out


def validate_complete_run(run_id, entry, run_dir, locked_ds, ds_key, model, label):
    errors = []
    details = {
        "expected_rows": EXPECTED_EVAL_ROWS[ds_key],
        "eval_files_expected": list(locked_ds["eval_files"]),
        "eval_files_manifest": entry.get("eval_files") if entry else None,
        "eval_files_match": False,
        "cells_expected": len(locked_ds["cells"]),
    }
    if not entry:
        errors.append("missing manifest run entry")
    else:
        if entry.get("dataset_key") != ds_key:
            errors.append(
                f"manifest dataset_key={entry.get('dataset_key')!r} != {ds_key!r}"
            )
        if entry.get("dataset") != DS_CANONICAL[ds_key]:
            errors.append(
                f"manifest dataset={entry.get('dataset')!r} != {DS_CANONICAL[ds_key]!r}"
            )
        if entry.get("model") != model:
            errors.append(f"manifest model={entry.get('model')!r} != {model!r}")
        if entry.get("label") != label:
            errors.append(f"manifest label={entry.get('label')!r} != {label!r}")
        ev = entry.get("eval_files")
        if ev == locked_ds["eval_files"]:
            details["eval_files_match"] = True
        else:
            errors.append(
                f"manifest eval_files mismatch: {ev!r} != locked {locked_ds['eval_files']!r}"
            )
    preds, order, pred_errors, pred_details = read_and_validate_preds(run_dir, locked_ds, label)
    details.update(pred_details)
    errors.extend(pred_errors)
    result = {
        "run_id": run_id,
        "model": model,
        "dataset_key": ds_key,
        "dataset": DS_CANONICAL[ds_key],
        "label": label,
        "valid": False,
        "errors": errors,
        "details": details,
        "preds": None,
        "order": order,
        "correctness": None,
        "metrics_rows_by_cell": None,
        "label_target_sig": None,
    }
    if errors:
        details["metrics_validation_skipped"] = "pred/structural validation failed"
        return result
    computed_by_cell, metric_errors, metric_details = recompute_metrics_and_validate(
        run_dir, locked_ds, label, preds
    )
    details["metrics"] = metric_details
    errors.extend(metric_errors)
    if errors:
        return result
    # Keep committed validated rows (same values as recomputed within tolerance).
    metrics_rows_by_cell = {}
    metr_json = run_dir / "metrics" / "metrics.json"
    try:
        mobj = json.loads(metr_json.read_text(encoding="utf-8"))
        for r in mobj.get("rows", []):
            key = (r.get("dataset"), r.get("split"), r.get("task"))
            metrics_rows_by_cell[key] = r
    except Exception as exc:  # noqa: BLE001
        result["errors"].append(f"metrics.json re-read failed: {exc}")
        return result
    correctness = build_correctness(locked_ds, preds)
    cells_complete = sum(
        1 for cell in locked_ds["cells"]
        if any(v is not None for v in correctness[cell].values())
    )
    label_sig = {}
    for uid, pr in preds.items():
        tgt = pr.get("target")
        label_sig[uid] = (
            pr.get("label_index"),
            tuple(float(x) for x in tgt) if isinstance(tgt, list) else None,
        )
    result.update({
        "valid": True,
        "preds": preds,
        "correctness": correctness,
        "metrics_rows_by_cell": metrics_rows_by_cell,
        "label_target_sig": label_sig,
        "cells_complete": cells_complete,
    })
    return result


def validate_manifest_entries(manifest, pred_dir, locked):
    runs_raw = manifest.get("runs")
    if not isinstance(runs_raw, list):
        fatal("manifest.json has no runs list")
    expected_run_ids = [
        f"ft-{model}-{ds_key}"
        for ds_key in DATASET_ORDER
        for model in MODELS
    ]
    expected_set = set(expected_run_ids)
    runs_by_id = {}
    duplicates = []
    extra = []
    for i, entry in enumerate(runs_raw):
        if not isinstance(entry, dict):
            fatal(f"manifest runs[{i}] is not an object")
        rid = entry.get("run_id")
        if not isinstance(rid, str) or not rid:
            fatal(f"manifest runs[{i}] missing run_id")
        if rid in runs_by_id:
            duplicates.append(rid)
            continue
        if rid not in expected_set:
            extra.append(rid)
            continue
        runs_by_id[rid] = entry
    if duplicates:
        fatal(f"manifest duplicate run_id entries: {sorted(set(duplicates))}")
    if extra:
        fatal(f"manifest has unexpected run_id entries: {sorted(extra)}")

    records = {}
    for run_id in expected_run_ids:
        ds_key = run_id.split("-", 2)[2]
        model = run_id.split("-", 2)[1]
        label = f"{model}-ft-{ds_key}"
        run_dir = pred_dir / run_id
        entry = runs_by_id.get(run_id)
        locked_ds = locked[ds_key]
        base = {
            "run_id": run_id, "model": model, "dataset_key": ds_key,
            "dataset": DS_CANONICAL[ds_key], "label": label,
            "manifest_entries": entry, "run_dir": run_dir,
        }
        if entry is None:
            rec = {
                **base,
                "manifest_status": None,
                "manifest_status_raw": None,
                "status": "missing_from_manifest",
                "valid_output": False,
                "cells_complete": 0,
                "error": None,
                "failed_stage": None,
                "validation_error": "expected run missing from manifest.json",
                "expected_rows": EXPECTED_EVAL_ROWS[ds_key],
                "observed_rows": None,
                "missing_uids": None, "extra_uids": None, "duplicate_uids": None,
                "n_truncated": None, "n_skipped": None, "n_errors": None,
                "validation_details": None,
                "preds": None, "order": [], "correctness": None,
                "metrics_rows_by_cell": None, "label_target_sig": None,
            }
            records[run_id] = rec
            continue
        raw_status = entry.get("status")
        rec = {
            **base,
            "manifest_status_raw": raw_status,
            "manifest_status": raw_status,
            "error": entry.get("error"),
            "failed_stage": entry.get("failed_stage"),
            "expected_rows": EXPECTED_EVAL_ROWS[ds_key],
            "observed_rows": None, "missing_uids": None, "extra_uids": None,
            "duplicate_uids": None, "n_truncated": None, "n_skipped": None,
            "n_errors": None, "validation_error": None,
            "validation_details": None,
            "preds": None, "order": [], "correctness": None,
            "metrics_rows_by_cell": None, "label_target_sig": None,
        }
        if raw_status == "complete":
            val = validate_complete_run(run_id, entry, run_dir, locked_ds,
                                        ds_key, model, label)
            details = val["details"]
            details["errors"] = list(val["errors"])
            rec.update({
                "observed_rows": details.get("observed_rows"),
                "missing_uids": details.get("missing_uids"),
                "extra_uids": details.get("extra_uids"),
                "duplicate_uids": details.get("duplicate_uids"),
                "n_truncated": details.get("n_truncated"),
                "n_skipped": details.get("n_skipped"),
                "n_errors": details.get("n_errors"),
                "validation_details": details,
                "preds": val["preds"],
                "order": val["order"],
                "correctness": val["correctness"],
                "metrics_rows_by_cell": val["metrics_rows_by_cell"],
                "label_target_sig": val["label_target_sig"],
            })
            if val["valid"]:
                rec.update({
                    "status": "complete",
                    "valid_output": True,
                    "cells_complete": val.get("cells_complete", 0),
                })
            else:
                rec.update({
                    "status": "invalid_output",
                    "valid_output": False,
                    "cells_complete": 0,
                    "validation_error": "; ".join(val["errors"]),
                })
            rec["validation_errors_list"] = list(val["errors"])
        elif raw_status in ACCEPTED_STATUSES:
            rec.update({
                "status": raw_status,
                "valid_output": False,
                "cells_complete": 0,
                "validation_error": None,
            })
        else:
            rec.update({
                "status": "incomplete",
                "valid_output": False,
                "cells_complete": 0,
                "validation_error": (
                    f"unknown manifest status {raw_status!r} rendered as incomplete"
                ),
            })
        records[run_id] = rec

    # Cross-run pairing validation: identical uid sets + labels/targets per dataset.
    pairing_checks = {}
    for ds_key in DATASET_ORDER:
        ds_ids = [f"ft-{m}-{ds_key}" for m in MODELS]
        valid_ids = [rid for rid in ds_ids if records[rid]["valid_output"]]
        ds_rec = {
            "dataset_key": ds_key,
            "dataset": DS_CANONICAL[ds_key],
            "valid_runs": valid_ids,
            "all_four_runs_valid": len(valid_ids) == len(MODELS),
            "uid_sets_identical": None,
            "labels_identical": None,
            "targets_identical": None,
            "rank_concatenated_order_identical": None,
            "canonical_locked_order_identical": True,
            "pairing_method": "join by uid; canonical locked manifest row order",
        }
        if len(valid_ids) >= 1:
            ref_id = valid_ids[0]
            ref_sig = records[ref_id]["label_target_sig"]
            ref_order = records[ref_id]["order"]
            uid_ok = labels_ok = targets_ok = order_ok = True
            for rid in valid_ids[1:]:
                sig = records[rid]["label_target_sig"]
                if set(sig) != set(ref_sig):
                    uid_ok = False
                for uid in set(sig) & set(ref_sig):
                    if sig[uid][0] != ref_sig[uid][0]:
                        labels_ok = False
                    if sig[uid][1] != ref_sig[uid][1]:
                        targets_ok = False
                if records[rid]["order"] != ref_order:
                    order_ok = False
            ds_rec.update({
                "uid_sets_identical": uid_ok,
                "labels_identical": labels_ok,
                "targets_identical": targets_ok,
                "rank_concatenated_order_identical": order_ok,
            })
            if not (uid_ok and labels_ok and targets_ok):
                msg = (
                    f"cross-run pairing mismatch in {ds_key}: "
                    f"uid_sets={uid_ok} labels={labels_ok} targets={targets_ok}"
                )
                print(f"[INVALID] {msg}", file=sys.stderr)
                ds_rec["error"] = msg
                for rid in valid_ids:
                    r = records[rid]
                    r["status"] = "invalid_output"
                    r["valid_output"] = False
                    r["cells_complete"] = 0
                    r["preds"] = None
                    r["correctness"] = None
                    r["metrics_rows_by_cell"] = None
                    r["label_target_sig"] = None
                    r["validation_error"] = (
                        (r.get("validation_error") or "") + ("; " if r.get("validation_error") else "") + msg
                    ).strip("; ")
                    r.setdefault("validation_errors_list", []).append(msg)
                    if r.get("validation_details") is not None:
                        r["validation_details"].setdefault("errors", []).append(msg)
        else:
            ds_rec.update({
                "uid_sets_identical": None,
                "labels_identical": None,
                "targets_identical": None,
                "rank_concatenated_order_identical": None,
            })
        pairing_checks[ds_key] = ds_rec
    return records, pairing_checks


# ---------------------------------------------------------------------------
# Primary paired tests + locked families
# ---------------------------------------------------------------------------

def compute_primary_tests(records, locked, n_boot, seed):
    families = []
    all_rows = []
    family_meta = []
    for di, ds_key in enumerate(DATASET_ORDER):
        locked_ds = locked[ds_key]
        dataset = DS_CANONICAL[ds_key]
        cells = locked_ds["cells"]
        family_size = len(cells)
        arm2_id = f"ft-arm2-{ds_key}"
        arm2_rec = records[arm2_id]
        for bi, base in enumerate(BASELINES):
            base_id = f"ft-{base}-{ds_key}"
            base_rec = records[base_id]
            fam_rows = []
            missing_cells = []
            for ci, cell in enumerate(cells):
                canonical, split, task = cell
                cell_desc = {"dataset": canonical, "split": split, "task": task}
                if not arm2_rec["valid_output"] or not base_rec["valid_output"]:
                    reason = []
                    if not arm2_rec["valid_output"]:
                        reason.append(f"arm2_run_status={arm2_rec['status']}")
                    if not base_rec["valid_output"]:
                        reason.append(f"baseline_run_status={base_rec['status']}")
                    missing_cells.append({**cell_desc, "reason": "; ".join(reason)})
                    continue
                arm_corr = arm2_rec["correctness"][cell]
                base_corr = base_rec["correctness"][cell]
                a = b = c = d = 0
                for meta in locked_ds["cell_rows"][cell]:
                    uid = meta["uid"]
                    av = arm_corr.get(uid)
                    bv = base_corr.get(uid)
                    if av is None or bv is None:
                        continue
                    if av and bv:
                        a += 1
                    elif av and not bv:
                        b += 1
                    elif not av and bv:
                        c += 1
                    else:
                        d += 1
                n = a + b + c + d
                if n == 0:
                    missing_cells.append({**cell_desc, "reason": "no_valid_predictions"})
                    continue
                p = srob.exact_mcnemar_p(b, c)
                rng = np.random.default_rng([seed, 1000 + di, bi, ci])
                ci_lo, ci_hi = sfc.paired_bootstrap_ci([a, b, c, d], n, n_boot, rng)
                acc_arm2 = (a + b) / n
                acc_base = (a + c) / n
                delta_pp = (b - c) / n * 100.0
                row = {
                    "pair": f"arm2-ft-{ds_key}_vs_{base}-ft-{ds_key}",
                    "baseline": base,
                    "dataset": canonical,
                    "dataset_key": ds_key,
                    "split": split,
                    "task": task,
                    "n": int(n),
                    "acc_arm2_ft": float(acc_arm2),
                    "acc_base_ft": float(acc_base),
                    "delta_pp": float(delta_pp),
                    "a_both_correct": int(a),
                    "b_arm2_only": int(b),
                    "c_base_only": int(c),
                    "d_neither": int(d),
                    "mcnemar_p": float(p),
                    "ci_low_pp": float(ci_lo),
                    "ci_high_pp": float(ci_hi),
                    "family_size_locked": int(family_size),
                    "n_tests_available": None,
                    "family_complete": None,
                    "run_status_arm2": arm2_rec["status"],
                    "run_status_base": base_rec["status"],
                    "arm2_run_id": arm2_id,
                    "baseline_run_id": base_id,
                    "q_bh": None,
                    "p_holm": None,
                    "sig_bh": None,
                    "sig_holm": None,
                }
                fam_rows.append(row)
            n_avail = len(fam_rows)
            complete = n_avail == family_size
            if fam_rows:
                pvals = np.array([r["mcnemar_p"] for r in fam_rows], dtype=float)
                qvals = sfc.bh_adjust(pvals)
                hvals = sfc.holm_adjust(pvals)
                for r, q, h in zip(fam_rows, qvals, hvals):
                    r["q_bh"] = float(q)
                    r["p_holm"] = float(h)
                    r["sig_bh"] = bool(float(q) < 0.05)
                    r["sig_holm"] = bool(float(h) < 0.05)
                    r["n_tests_available"] = int(n_avail)
                    r["family_complete"] = bool(complete)
            fam_record = {
                "dataset_key": ds_key,
                "dataset": dataset,
                "baseline": base,
                "arm2_run_id": arm2_id,
                "baseline_run_id": base_id,
                "run_status_arm2": arm2_rec["status"],
                "run_status_base": base_rec["status"],
                "family_size_locked": int(family_size),
                "n_tests_available": int(n_avail),
                "family_complete": bool(complete),
                "status": "complete" if complete else "incomplete",
                "missing_cells": missing_cells,
                "tests": [
                    {
                        "dataset": r["dataset"], "dataset_key": r["dataset_key"],
                        "split": r["split"], "task": r["task"],
                        "n": r["n"],
                        "acc_arm2_ft": r["acc_arm2_ft"],
                        "acc_base_ft": r["acc_base_ft"],
                        "delta_pp": r["delta_pp"],
                        "a_both_correct": r["a_both_correct"],
                        "b_arm2_only": r["b_arm2_only"],
                        "c_base_only": r["c_base_only"],
                        "d_neither": r["d_neither"],
                        "mcnemar_p": r["mcnemar_p"],
                        "q_bh": r["q_bh"],
                        "p_holm": r["p_holm"],
                        "ci_low_pp": r["ci_low_pp"],
                        "ci_high_pp": r["ci_high_pp"],
                        "sig_bh": r["sig_bh"],
                        "sig_holm": r["sig_holm"],
                        "family_size_locked": r["family_size_locked"],
                        "n_tests_available": r["n_tests_available"],
                        "family_complete": r["family_complete"],
                    }
                    for r in fam_rows
                ],
            }
            families.append(fam_record)
            all_rows.extend(fam_rows)
    return all_rows, families


# ---------------------------------------------------------------------------
# Descriptive model/cell metrics, adaptation, secondary
# ---------------------------------------------------------------------------

def build_model_summary_rows(records, locked):
    rows = []
    for ds_key in DATASET_ORDER:
        locked_ds = locked[ds_key]
        canonical = DS_CANONICAL[ds_key]
        for model in MODELS:
            run_id = f"ft-{model}-{ds_key}"
            rec = records[run_id]
            if not rec["valid_output"]:
                continue
            label = f"{model}-ft-{ds_key}"
            for cell in locked_ds["cells"]:
                mr = rec["metrics_rows_by_cell"].get(cell)
                if mr is None:
                    continue
                n_rows = mr.get("n_rows")
                n_trunc = mr.get("n_truncated")
                trunc_pct = None
                if isinstance(n_rows, (int, float)) and n_rows > 0 and n_trunc is not None:
                    trunc_pct = 100.0 * float(n_trunc) / float(n_rows)
                rows.append({
                    "model": model,
                    "label": label,
                    "run_id": run_id,
                    "dataset_key": ds_key,
                    "dataset": canonical,
                    "split": cell[1],
                    "task": cell[2],
                    "n_rows": mr.get("n_rows"),
                    "n_labeled": mr.get("n_labeled"),
                    "n_unlabeled_excluded": mr.get("n_unlabeled_excluded"),
                    "n_scored": mr.get("n_scored"),
                    "n_skipped": mr.get("n_skipped"),
                    "n_errors": mr.get("n_errors"),
                    "n_truncated": mr.get("n_truncated"),
                    "truncated_pct": trunc_pct,
                    "accuracy": mr.get("accuracy"),
                    "loss": mr.get("loss"),
                    "ece": mr.get("ece"),
                    "brier": mr.get("brier"),
                    "brier_top1": mr.get("brier_top1"),
                    "mean_confidence": mr.get("mean_confidence"),
                    "descriptive_only": True,
                })
    return rows


def compute_arm2_cell_accuracy(records, locked):
    out = {}
    for ds_key in DATASET_ORDER:
        rec = records[f"ft-arm2-{ds_key}"]
        if not rec["valid_output"]:
            continue
        locked_ds = locked[ds_key]
        for cell in locked_ds["cells"]:
            corr = rec["correctness"][cell]
            vals = [v for v in corr.values() if v is not None]
            if vals:
                out[cell] = {
                    "n": len(vals),
                    "accuracy": sum(vals) / len(vals),
                    "dataset_key": ds_key,
                }
    return out


def build_adaptation_descriptive(records, locked, transfer_path):
    arm2_acc = compute_arm2_cell_accuracy(records, locked)
    rows = []
    skipped = []
    ref_path = Path(transfer_path) if transfer_path else None
    if ref_path is None or not ref_path.is_file():
        return {
            "status": "unavailable_no_arm2_transfer_cell_reference",
            "reference_path": str(ref_path.resolve()) if ref_path else None,
            "reference_exists": False,
            "rows": [],
            "skipped_cells": [],
            "inferential": False,
            "note": (
                "Descriptive only; no p-values, no significance, no inference. "
                "Reference v3 cell_tests.csv not available."
            ),
            "table": None,
        }
    required_cols = {"dataset", "split", "task", "n", "acc_arm2"}
    try:
        with open(ref_path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            ref_rows = list(reader)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "unavailable_invalid_arm2_transfer_reference",
            "reference_path": str(ref_path.resolve()),
            "reference_exists": True,
            "error": f"{type(exc).__name__}: {exc}",
            "rows": [],
            "skipped_cells": [],
            "inferential": False,
            "note": "Descriptive only; reference file unreadable.",
            "table": None,
        }
    missing_cols = sorted(required_cols - set(fieldnames))
    if missing_cols:
        return {
            "status": "unavailable_invalid_arm2_transfer_reference",
            "reference_path": str(ref_path.resolve()),
            "reference_exists": True,
            "error": f"missing columns {missing_cols}",
            "rows": [],
            "skipped_cells": [],
            "inferential": False,
            "note": "Descriptive only; reference schema invalid.",
            "table": None,
        }
    grouped = {}
    for idx, r in enumerate(ref_rows):
        key = (r.get("dataset"), r.get("split"), r.get("task"))
        g = grouped.setdefault(key, {"acc": [], "n": [], "errors": []})
        acc_raw = (r.get("acc_arm2") or "").strip()
        n_raw = (r.get("n") or "").strip()
        try:
            acc_val = float(acc_raw)
        except Exception:  # noqa: BLE001
            g["errors"].append(f"row {idx + 2}: non-numeric acc_arm2={acc_raw!r}")
            continue
        try:
            n_val = int(float(n_raw))
        except Exception:  # noqa: BLE001
            g["errors"].append(f"row {idx + 2}: non-integer n={n_raw!r}")
            continue
        g["acc"].append(acc_val)
        g["n"].append(n_val)
    ref_map = {}
    for key, g in grouped.items():
        if g["errors"]:
            ref_map[key] = {"invalid": "; ".join(g["errors"][:3])}
            continue
        if not g["acc"]:
            continue
        acc0 = g["acc"][0]
        if any(abs(a - acc0) > 1e-9 for a in g["acc"]):
            ref_map[key] = {
                "invalid": f"inconsistent arm2 accuracy across baseline rows: {g['acc']}"
            }
            continue
        n0 = g["n"][0]
        if any(n != n0 for n in g["n"]):
            ref_map[key] = {"invalid": f"inconsistent n across baseline rows: {g['n']}"}
            continue
        ref_map[key] = {"acc_arm2_transfer": acc0, "n": n0, "n_rows_dedup": len(g["acc"])}

    for ds_key in DATASET_ORDER:
        locked_ds = locked[ds_key]
        canonical = DS_CANONICAL[ds_key]
        for cell in locked_ds["cells"]:
            key = cell
            ft = arm2_acc.get(cell)
            if ft is None:
                skipped.append({
                    "dataset": canonical, "split": cell[1], "task": cell[2],
                    "reason": f"arm2_ft_cell_incomplete (run_status="
                              f"{records[f'ft-arm2-{ds_key}']['status']})",
                })
                continue
            ref = ref_map.get(key)
            if ref is None:
                skipped.append({
                    "dataset": canonical, "split": cell[1], "task": cell[2],
                    "reason": "reference_cell_missing",
                })
                continue
            if "invalid" in ref:
                skipped.append({
                    "dataset": canonical, "split": cell[1], "task": cell[2],
                    "reason": f"reference_cell_invalid: {ref['invalid']}",
                })
                continue
            if ref["n"] != ft["n"]:
                skipped.append({
                    "dataset": canonical, "split": cell[1], "task": cell[2],
                    "reason": f"n_mismatch reference_n={ref['n']} ft_n={ft['n']}",
                })
                continue
            delta_pp = 100.0 * (ft["accuracy"] - ref["acc_arm2_transfer"])
            rows.append({
                "dataset": canonical,
                "split": cell[1],
                "task": cell[2],
                "n": int(ft["n"]),
                "acc_arm2_ft": float(ft["accuracy"]),
                "acc_arm2_transfer": float(ref["acc_arm2_transfer"]),
                "delta_pp": float(delta_pp),
                "note": "descriptive_only",
            })
    n_arm2_cells = len(arm2_acc)
    if not rows:
        status = "unavailable_no_matching_cells"
    elif len(rows) == n_arm2_cells:
        status = "available"
    else:
        status = "partial"
    return {
        "status": status,
        "reference_path": str(ref_path.resolve()),
        "reference_exists": True,
        "rows": rows,
        "skipped_cells": skipped,
        "inferential": False,
        "note": (
            "Descriptive only: arm2-ft-<ds> minus arm2-transfer per FT cell; "
            "no p-values, no significance, no inferential claim. "
            "arm2-transfer accuracy deduplicated across v3 baseline rows per cell."
        ),
        "table": "adaptation_descriptive.csv" if rows else None,
    }


def build_secondary_descriptive(records, model_rows, locked):
    calibration = {}
    for field in CALIBRATION_FIELDS:
        n = sum(
            1 for r in model_rows
            if r.get(field) is not None and r.get(field) != ""
        )
        calibration[field] = {
            "available_rows": int(n),
            "total_rows": int(len(model_rows)),
        }
    trunc_by_run = []
    for ds_key in DATASET_ORDER:
        for model in MODELS:
            run_id = f"ft-{model}-{ds_key}"
            rec = records[run_id]
            if not rec["valid_output"]:
                continue
            mrs = [r for r in model_rows if r["run_id"] == run_id]
            trunc_by_run.append({
                "run_id": run_id,
                "label": f"{model}-ft-{ds_key}",
                "cells": len(mrs),
                "n_rows": int(sum(int(r["n_rows"] or 0) for r in mrs)),
                "n_scored": int(sum(int(r["n_scored"] or 0) for r in mrs)),
                "n_truncated": int(sum(int(r["n_truncated"] or 0) for r in mrs)),
                "n_skipped": int(sum(int(r["n_skipped"] or 0) for r in mrs)),
                "n_errors": int(sum(int(r["n_errors"] or 0) for r in mrs)),
            })
    return {
        "status": "available_raw" if model_rows else "unavailable_no_valid_runs",
        "source": "validated per-run metrics.json rows recomputed from preds (raw probabilities; no test temperature fitting)",
        "model_summary_csv": "model_summary.csv" if model_rows else None,
        "columns": MODEL_SUMMARY_COLUMNS,
        "calibration_fields": calibration,
        "truncation_by_valid_run": trunc_by_run,
        "truncation_pct_definition": "100 * n_truncated / n_rows per cell",
        "truncation_note": (
            "Truncation and calibration are descriptive only; primary endpoint uses "
            "all labeled rows with valid predictions regardless of truncation."
        ),
    }


def compute_input_hashes(manifest_path, records, manifests_dir):
    hashes = {"manifest.json": sha256_file(manifest_path)}
    for rid in sorted(records):
        rec = records[rid]
        if rec.get("manifest_status_raw") != "complete":
            continue
        for rel in (
            "preds/pred_rank0.jsonl",
            "preds/pred_rank1.jsonl",
            "metrics/metrics.csv",
            "metrics/metrics.json",
        ):
            p = Path(rec["run_dir"]) / rel
            if p.is_file():
                hashes[f"{rid}/{rel}"] = sha256_file(p)
    for ds_key in DATASET_ORDER:
        for fname in FT_SETS_EVAL[ds_key]:
            p = Path(manifests_dir) / fname
            if p.is_file():
                hashes[f"locked_manifests/{fname}"] = sha256_file(p)
    return hashes


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "-C", str(SCRIPT_DIR.parent), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def _md_cell(v):
    if v is None:
        return ""
    s = str(v)
    return s.replace("|", "\\|").replace("\n", " ")


def render_summary_md(summary, cell_rows, model_rows, adaptation, families,
                      validation, records, args):
    lines = []
    lines.append("# Phase 2 RUN_FT statistical analysis")
    lines.append("")
    lines.append(
        "Generated deterministically by `scripts/stat_phase2_fresh_ft.py` from "
        "validated artifacts only. Non-complete, invalid, or missing runs/cells "
        "are reported as incomplete with no invented numbers. No cross-dataset "
        "or cross-baseline pooling."
    )
    lines.append("")
    lines.append("## Run status (all 12 locked runs)")
    lines.append("")
    lines.append("| run_id | model | dataset_key | dataset | label | manifest_status | analysis_status | valid_output | cells_complete | error |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in summary["run_status"]:
        lines.append(
            "| " + " | ".join(_md_cell(x) for x in [
                r["run_id"], r["model"], r["dataset_key"], r["dataset"],
                r["label"], r["manifest_status"], r["status"],
                r["valid_output"], r["cells_complete"],
                r.get("error") if r.get("error") is not None else r.get("validation_error"),
            ]) + " |"
        )
    lines.append("")
    lines.append("## Validation summary")
    lines.append("")
    dv = summary["data_validation"]
    lines.append(
        f"- Locked expected runs: `{dv['expected_runs']}`; manifest entries observed: "
        f"`{dv['manifest_entries_observed']}`; missing from manifest: "
        f"`{len(dv['missing_manifest_run_ids'])}`."
    )
    lines.append(
        f"- Valid complete runs: `{dv['valid_complete_runs']}`; invalid complete runs: "
        f"`{dv['invalid_complete_runs']}`; non-complete/other runs: "
        f"`{dv['non_complete_runs']}`."
    )
    for ds_key in DATASET_ORDER:
        lines.append(
            f"- Locked `{ds_key}`: expected rows per model `{dv['expected_rows_per_dataset'][ds_key]}`; "
            f"expected cells `{dv['expected_cells_per_dataset'][ds_key]}`."
        )
    lines.append(
        f"- Locked totals: rows/model `{dv['expected_rows_per_model_total']}`, "
        f"all-model eval rows `{dv['expected_eval_rows_total_all_models']}`, "
        f"metric cell rows at 4 models `{dv['expected_metric_cell_rows_total_all_models']}`, "
        f"primary tests when all 12 complete `{dv['expected_primary_tests_when_complete']}` "
        f"in `{dv['expected_families_locked']}` locked families (sizes 4/2/3 per baseline)."
    )
    lines.append(
        f"- Metric accuracy/calibration match tolerance: `{dv['metric_accuracy_match_tolerance']}`; "
        f"max abs diff overall: `{dv['max_abs_metric_diff_overall']}`."
    )
    invalid = [r for r in summary["run_status"]
               if r["status"] == "invalid_output"]
    if invalid:
        lines.append("- Invalid complete runs (excluded, no numbers):")
        for r in invalid:
            lines.append(
                f"  - `{r['run_id']}`: {_md_cell(r.get('validation_error'))}"
            )
    if dv.get("validation_errors"):
        lines.append("- Validation errors:")
        for e in dv["validation_errors"]:
            lines.append(f"  - {_md_cell(e)}")
    lines.append("")
    lines.append("## Primary results (locked endpoint)")
    lines.append("")
    lines.append(
        "Exact two-sided paired McNemar per cell; 95% paired bootstrap CI "
        f"({args.bootstrap} reps, seed `{args.seed}`); BH and Holm within each "
        "dataset x baseline locked family only (family sizes 4/2/3; no pooling)."
    )
    lines.append("")
    if not cell_rows:
        lines.append("No paired cells are available; all families incomplete.")
        lines.append("")
    for fam in families:
        lines.append(
            f"### {fam['dataset_key']} ({fam['dataset']}) vs `{fam['baseline']}` "
            f"— family_size_locked={fam['family_size_locked']}, "
            f"n_tests_available={fam['n_tests_available']}, "
            f"family_complete={str(fam['family_complete'])}"
        )
        lines.append("")
        if fam["tests"]:
            lines.append("| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |")
            lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for t in fam["tests"]:
                ci = f"[{t['ci_low_pp']:.3f}, {t['ci_high_pp']:.3f}]"
                lines.append(
                    "| " + " | ".join([
                        f"{t['split']}/{t['task']}",
                        str(t["n"]),
                        f"{t['acc_arm2_ft']:.6f}",
                        f"{t['acc_base_ft']:.6f}",
                        f"{t['delta_pp']:.3f}",
                        ci,
                        f"{t['mcnemar_p']:.6g}",
                        f"{t['q_bh']:.6g}",
                        f"{t['p_holm']:.6g}",
                        str(t["sig_bh"]),
                        str(t["sig_holm"]),
                    ]) + " |"
                )
        else:
            lines.append("No completed paired cells; family incomplete.")
        if fam["missing_cells"]:
            lines.append(
                "Missing cells: " + "; ".join(
                    f"{m['split']}/{m['task']} ({m['reason']})"
                    for m in fam["missing_cells"]
                )
            )
        lines.append("")
    lines.append("## Adaptation descriptive (`arm2-ft-<ds>` vs `arm2-transfer`)")
    lines.append("")
    lines.append(f"- Status: `{adaptation['status']}`.")
    lines.append(f"- {adaptation['note']}")
    if adaptation["rows"]:
        lines.append("")
        lines.append("| dataset | split/task | n | acc_arm2_ft | acc_arm2_transfer | delta_pp | note |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in adaptation["rows"]:
            lines.append(
                "| " + " | ".join([
                    r["dataset"], f"{r['split']}/{r['task']}", str(r["n"]),
                    f"{r['acc_arm2_ft']:.6f}", f"{r['acc_arm2_transfer']:.6f}",
                    f"{r['delta_pp']:.3f}", r["note"],
                ]) + " |"
            )
    if adaptation.get("skipped_cells"):
        lines.append("")
        lines.append(
            "Skipped cells: " + "; ".join(
                f"{s['dataset']} {s['split']}/{s['task']}: {s['reason']}"
                for s in adaptation["skipped_cells"]
            )
        )
    lines.append("")
    lines.append("## Descriptive truncation and calibration")
    lines.append("")
    sec = summary["secondary_descriptive"]
    lines.append(
        f"- Status: `{sec['status']}`; source: {sec['source']}."
    )
    lines.append(
        f"- Per-cell table: `{sec['model_summary_csv']}`; columns: "
        + ", ".join(f"`{c}`" for c in sec["columns"]) + "."
    )
    lines.append(
        "- Raw-only calibration fields; no temperature fitting on target test. "
        "Missing fields are reported unavailable, never invented."
    )
    if sec.get("truncation_by_valid_run"):
        lines.append("")
        lines.append("| run_id | cells | n_rows | n_scored | n_truncated | n_skipped | n_errors |")
        lines.append("|---|---|---|---|---|---|---|")
        for r in sec["truncation_by_valid_run"]:
            lines.append(
                "| " + " | ".join(str(r[x]) for x in (
                    "run_id", "cells", "n_rows", "n_scored", "n_truncated",
                    "n_skipped", "n_errors",
                )) + " |"
            )
    lines.append("")
    lines.append("## Optional robustness / sensitivity")
    lines.append("")
    lines.append(
        f"- Status: `{summary['optional_robustness']['status']}`. "
        + summary["optional_robustness"].get("note", "")
    )
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    for c in summary["caveats"]:
        lines.append(f"- {c}")
    lines.append("")
    lines.append("## Reproduction")
    lines.append("")
    lines.append("```")
    cmd = ["python3 scripts/stat_phase2_fresh_ft.py"]
    if summary["provenance"].get("pred_dir"):
        cmd += ["--pred-dir", summary["provenance"]["pred_dir"]]
    else:
        cmd += ["--pred-dir", "<PRED_DIR>"]
    if summary["provenance"].get("zip"):
        cmd += ["--zip", summary["provenance"]["zip"]]
    cmd += [
        "--out-dir", "<OUT_DIR>",
        "--metrics-dir", summary["provenance"]["metrics_dir"],
        "--manifests-dir", summary["provenance"]["manifests_dir"],
        "--transfer-cell-tests", summary["provenance"]["transfer_cell_tests"],
        "--bootstrap", str(summary["provenance"]["bootstrap_reps"]),
        "--seed", str(summary["provenance"]["seed"]),
    ]
    lines.append(" \\\n  ".join(cmd))
    lines.append("```")
    lines.append("")
    lines.append(
        "Input SHA-256 hashes, package versions, seed, and validation details are "
        "recorded in `summary.json` (and `validation.json`)."
    )
    lines.append("")
    return "\n".join(lines)


def build_validation_block(records, manifest_info, pairing_checks, locked):
    status_counts = {}
    manifest_status_counts = {}
    valid_runs = []
    invalid_runs = []
    non_complete = []
    max_diffs = {}
    runs_block = []
    validation_errors = []
    for ds_key in DATASET_ORDER:
        for model in MODELS:
            run_id = f"ft-{model}-{ds_key}"
            rec = records[run_id]
            st = rec["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
            ms = rec.get("manifest_status")
            ms_key = ms if ms is not None else "<missing>"
            manifest_status_counts[ms_key] = manifest_status_counts.get(ms_key, 0) + 1
            if st == "complete" and rec["valid_output"]:
                valid_runs.append(run_id)
            if st == "invalid_output":
                invalid_runs.append(run_id)
            if not rec["valid_output"] and st != "invalid_output":
                non_complete.append(run_id)
            detail = rec.get("validation_details")
            diff = None
            if detail and isinstance(detail.get("metrics"), dict):
                diff = detail["metrics"].get("metrics_max_abs_diff")
            max_diffs[run_id] = diff
            if rec.get("validation_error"):
                validation_errors.append(f"{run_id}: {rec['validation_error']}")
            runs_block.append({
                "run_id": run_id,
                "model": model,
                "dataset_key": ds_key,
                "dataset": DS_CANONICAL[ds_key],
                "label": f"{model}-ft-{ds_key}",
                "manifest_status": ms,
                "status": st,
                "valid_output": bool(rec["valid_output"]),
                "cells_complete": int(rec["cells_complete"]),
                "cells_expected": int(EXPECTED_CELLS[ds_key]),
                "error": rec.get("error"),
                "failed_stage": rec.get("failed_stage"),
                "validation_error": rec.get("validation_error"),
                "details": detail if rec.get("manifest_status_raw") == "complete" else None,
            })
    for ds_key in DATASET_ORDER:
        pc = pairing_checks[ds_key]
        if pc.get("error"):
            validation_errors.append(pc["error"])
    diffs_nonnull = [v for v in max_diffs.values() if v is not None]
    return {
        "expected_runs": 12,
        "expected_run_ids": [
            f"ft-{model}-{ds_key}"
            for ds_key in DATASET_ORDER
            for model in MODELS
        ],
        "manifest_entries_observed": manifest_info["entries_observed"],
        "manifest_run_ids_observed": manifest_info["observed_run_ids"],
        "missing_manifest_run_ids": manifest_info["missing_run_ids"],
        "extra_manifest_run_ids": [],
        "duplicate_manifest_run_ids": [],
        "status_counts": dict(sorted(status_counts.items())),
        "manifest_status_counts": dict(sorted(manifest_status_counts.items())),
        "valid_complete_runs": int(len(valid_runs)),
        "valid_complete_run_ids": valid_runs,
        "invalid_complete_runs": int(len(invalid_runs)),
        "invalid_complete_run_ids": invalid_runs,
        "non_complete_runs": int(len(non_complete)),
        "non_complete_run_ids": non_complete,
        "expected_cells_per_dataset": {
            ds: EXPECTED_CELLS[ds] for ds in DATASET_ORDER
        },
        "expected_rows_per_dataset": {
            ds: EXPECTED_EVAL_ROWS[ds] for ds in DATASET_ORDER
        },
        "expected_rows_per_model_total": EXPECTED_ROWS_PER_MODEL,
        "expected_eval_rows_total_all_models": EXPECTED_TOTAL_EVAL_ROWS,
        "expected_metric_cells_per_model": EXPECTED_METRIC_CELLS_PER_MODEL,
        "expected_metric_cell_rows_total_all_models": EXPECTED_METRIC_CELL_ROWS_ALL,
        "expected_primary_tests_when_complete": EXPECTED_PRIMARY_TESTS,
        "expected_families_locked": EXPECTED_FAMILIES,
        "family_sizes_locked": {
            "decisiongator": 4, "routing": 2, "refusal": 3,
        },
        "locked_manifest_validation": {
            "files_checked": len(LOCKED_FILE_ROWS),
            "rows_per_file": dict(LOCKED_FILE_ROWS),
            "rows_match_locked": True,
            "uid_uniqueness": "passed",
        },
        "metric_accuracy_match_tolerance": ACC_MATCH_TOL,
        "max_abs_metric_diff_overall": (
            float(max(diffs_nonnull)) if diffs_nonnull else None
        ),
        "max_abs_metric_diff_per_run": max_diffs,
        "pairing_checks": pairing_checks,
        "validation_errors": validation_errors,
        "runs": runs_block,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred-dir", default="/tmp/opencode/kernel-ft-out/results")
    ap.add_argument("--zip", default="/tmp/opencode/kernel-ft-out/next-laya-fresh-ft-results.zip")
    ap.add_argument("--out-dir", default="results-summary/v4-fresh-ft/stats")
    ap.add_argument("--metrics-dir", default="results-summary/v4-fresh-ft")
    ap.add_argument("--manifests-dir", default="data/manifests")
    ap.add_argument("--transfer-cell-tests",
                    default="results-summary/v3-fresh-compare/stats/cell_tests.csv")
    ap.add_argument("--bootstrap", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args(argv)

    pred_dir, manifest_path, used_zip_fallback, tmp_zip_dir = resolve_input_manifest(args)
    try:
        manifest = read_json(manifest_path, "manifest")
        if not isinstance(manifest, dict):
            fatal(f"manifest root is not an object: {manifest_path}")
        locked = load_locked_manifests(args.manifests_dir)
        manifest_runs = manifest.get("runs")
        if not isinstance(manifest_runs, list):
            fatal("manifest.json has no runs list")
        observed_run_ids = [
            e.get("run_id") for e in manifest_runs if isinstance(e, dict)
        ]
        expected_run_ids = [
            f"ft-{model}-{ds_key}"
            for ds_key in DATASET_ORDER
            for model in MODELS
        ]
        present = {rid for rid in observed_run_ids if isinstance(rid, str)}
        missing_manifest_run_ids = [
            rid for rid in expected_run_ids if rid not in present
        ]
        records, pairing_checks = validate_manifest_entries(manifest, pred_dir, locked)
        manifest_info = {
            "entries_observed": len(manifest_runs),
            "observed_run_ids": observed_run_ids,
            "missing_run_ids": missing_manifest_run_ids,
        }
        for rid in expected_run_ids:
            rec = records[rid]
            if rec["status"] == "invalid_output":
                print(
                    f"[INVALID] {rid}: {rec.get('validation_error')}",
                    file=sys.stderr,
                )
            elif rec["status"] == "missing_from_manifest":
                print(
                    f"[INCOMPLETE] {rid}: missing from manifest.json",
                    file=sys.stderr,
                )
            elif rec["status"] not in ("complete",):
                print(
                    f"[INCOMPLETE] {rid}: manifest_status={rec.get('manifest_status')!r} "
                    f"analysis_status={rec['status']}",
                    file=sys.stderr,
                )

        cell_rows, families = compute_primary_tests(
            records, locked, args.bootstrap, args.seed
        )
        model_rows = build_model_summary_rows(records, locked)
        adaptation = build_adaptation_descriptive(
            records, locked, args.transfer_cell_tests
        )
        secondary = build_secondary_descriptive(records, model_rows, locked)
        validation = build_validation_block(
            records, manifest_info, pairing_checks, locked
        )
        run_status = [
            {
                "run_id": r["run_id"],
                "model": r["model"],
                "dataset_key": r["dataset_key"],
                "dataset": r["dataset"],
                "label": r["label"],
                "manifest_status": r["manifest_status"],
                "status": r["status"],
                "error": r["error"],
                "failed_stage": r["failed_stage"],
                "valid_output": r["valid_output"],
                "cells_complete": r["cells_complete"],
                "cells_expected": r["cells_expected"],
                "validation_error": r["validation_error"],
            }
            for r in validation["runs"]
        ]

        hash_manifest_path = manifest_path
        provenance = {
            "pred_dir": (
                None if used_zip_fallback else str(Path(pred_dir).resolve())
            ),
            "zip": str(Path(args.zip).resolve()) if args.zip else None,
            "used_zip_fallback": bool(used_zip_fallback),
            "metrics_dir": str(Path(args.metrics_dir).resolve()),
            "manifests_dir": str(Path(args.manifests_dir).resolve()),
            "transfer_cell_tests": (
                str(Path(args.transfer_cell_tests).resolve())
                if args.transfer_cell_tests else None
            ),
            "git_commit": _git_commit(),
            "seed": int(args.seed),
            "bootstrap_reps": int(args.bootstrap),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "script": "scripts/stat_phase2_fresh_ft.py",
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "input_sha256": compute_input_hashes(
                hash_manifest_path, records, args.manifests_dir
            ),
        }
        methods = {
            "primary_endpoint": (
                "Per dataset and baseline: paired row correctness "
                "arm2-ft-<ds> minus <baseline>-ft-<ds>, per locked eval cell "
                "(split/task). Paired by uid in canonical locked manifest order."
            ),
            "cell_test": (
                "Two-sided exact paired McNemar per cell: "
                "p = scipy.stats.binomtest(b, b+c, 0.5).pvalue; p=1 if b+c=0. "
                "a=both correct, b=arm2 only, c=baseline only, d=neither; "
                "n=a+b+c+d (rows with both predictions valid); "
                "delta_pp=100*(b-c)/n."
            ),
            "paired_ci": (
                f"Paired multinomial bootstrap over joint counts (a,b,c,d), "
                f"{args.bootstrap} resamples, deterministic per-cell RNG "
                f"np.random.default_rng([seed, 1000+dataset_index, baseline_index, "
                f"cell_index]) with seed={args.seed}; percentile 2.5/97.5."
            ),
            "multiple_testing": (
                "Benjamini-Hochberg q_bh and Holm p_holm within each locked "
                "dataset x baseline family of all eval cells: decisiongator 4, "
                "routing 2, refusal 3 per baseline (9 families, 27 tests when all "
                "runs complete). No pooling across datasets or baselines. "
                "If cells are incomplete, adjustment is over available tests in "
                "that locked family with family_complete=false and "
                "family_size_locked unchanged; no p/q for missing cells."
            ),
            "significance_flags": "sig_bh = q_bh < 0.05; sig_holm = p_holm < 0.05.",
            "status_handling": (
                "All 12 locked runs reported; non-complete manifest statuses "
                "preserved verbatim, unknown status rendered as incomplete with "
                "original recorded; complete runs independently validated and "
                "marked invalid_output on any validation failure. No metric or "
                "test numbers emitted for non-complete/invalid runs/cells."
            ),
            "adaptation_descriptive": (
                "arm2-ft-<ds> vs arm2-transfer per FT cell from v3 cell_tests.csv "
                "when available; descriptive only (no p-values/significance)."
            ),
            "truncation_calibration": (
                "Descriptive per-cell/run counts and raw calibration metrics from "
                "validated metrics.json; no temperature fitting on target test."
            ),
            "pooling": "No cross-dataset or cross-baseline pooled inference.",
        }
        optional_robustness = {
            "status": "not_run",
            "note": (
                "Optional sensitivity analyses (cluster sign-flip/bootstrap, "
                "truncation complete-case/crosstab, selective-risk sweep) were "
                "not requested/computed; primary exact McNemar and locked family "
                "adjustments are the locked endpoint."
            ),
        }
        caveats = [
            "No numbers are reported for non-complete, missing, or invalid runs/cells; "
            "such cells are marked incomplete and excluded from families.",
            "No pooling across datasets or baselines; each dataset x baseline family "
            "is adjusted separately with locked family sizes 4/2/3.",
            "Families with missing cells have family_complete=false; adjusted values "
            "are computed over available tests within the locked family and should "
            "be interpreted with that caveat, not as complete pre-registered families.",
            "Primary endpoint uses raw probabilities (argmax vs label_index) and all "
            "labeled rows with valid predictions; no temperature fitting or test "
            "selection. Truncation is reported descriptively, not hidden.",
            "Row-level exact McNemar treats rows as independent; shared question/state "
            "variants may cluster, so p-values may be anti-conservative (optional "
            "cluster sensitivity not run here).",
            "Adaptation vs arm2-transfer is descriptive only (no p-values, no claims).",
            "Optional robustness/sensitivity analyses were not requested or computed.",
        ]
        summary = {
            "generated_by": "scripts/stat_phase2_fresh_ft.py",
            "provenance": provenance,
            "data_validation": validation,
            "methods": methods,
            "run_status": run_status,
            "primary_results": {
                "endpoint": "arm2-ft-<ds> minus <baseline>-ft-<ds> per locked eval cell",
                "cell_tests_csv": "cell_tests.csv",
                "n_families_locked": EXPECTED_FAMILIES,
                "n_tests_expected_when_all_complete": EXPECTED_PRIMARY_TESTS,
                "n_tests_available": int(len(cell_rows)),
                "family_size_locked": {
                    "decisiongator": 4, "routing": 2, "refusal": 3,
                },
                "pooling": "none; adjusted within each dataset x baseline family only",
                "families": families,
            },
            "adaptation_descriptive": {
                k: v for k, v in adaptation.items() if k != "rows"
            } | {
                "rows": adaptation["rows"],
                "n_rows": int(len(adaptation["rows"])),
            },
            "secondary_descriptive": secondary,
            "optional_robustness": optional_robustness,
            "caveats": caveats,
        }
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        write_csv_deterministic(
            out_dir / "cell_tests.csv", CELL_TEST_COLUMNS, cell_rows,
            formatters={
                "acc_arm2_ft": lambda v: fmt_float(v, 6),
                "acc_base_ft": lambda v: fmt_float(v, 6),
                "delta_pp": lambda v: fmt_float(v, 6),
                "ci_low_pp": lambda v: fmt_float(v, 6),
                "ci_high_pp": lambda v: fmt_float(v, 6),
                "mcnemar_p": fmt_p,
                "q_bh": fmt_p,
                "p_holm": fmt_p,
            },
        )
        run_status_rows = [
            {
                **{k: r.get(k) for k in (
                    "run_id", "model", "dataset_key", "dataset", "label",
                    "manifest_status", "status", "valid_output",
                    "cells_complete", "cells_expected", "error",
                    "failed_stage", "validation_error",
                )},
                **({
                    "expected_rows": records[r["run_id"]].get("expected_rows"),
                    "observed_rows": records[r["run_id"]].get("observed_rows"),
                    "missing_uids": records[r["run_id"]].get("missing_uids"),
                    "extra_uids": records[r["run_id"]].get("extra_uids"),
                    "duplicate_uids": records[r["run_id"]].get("duplicate_uids"),
                    "n_truncated": records[r["run_id"]].get("n_truncated"),
                    "n_skipped": records[r["run_id"]].get("n_skipped"),
                    "n_errors": records[r["run_id"]].get("n_errors"),
                })
            }
            for r in run_status
        ]
        # For non-complete runs, keep numeric fields blank (no numbers claimed).
        for row in run_status_rows:
            rec = records[row["run_id"]]
            if rec.get("manifest_status_raw") != "complete":
                for k in ("expected_rows", "observed_rows", "missing_uids",
                          "extra_uids", "duplicate_uids", "n_truncated",
                          "n_skipped", "n_errors"):
                    row[k] = None
        write_csv_deterministic(out_dir / "run_status.csv", RUN_STATUS_COLUMNS, run_status_rows)
        write_csv_deterministic(
            out_dir / "model_summary.csv", MODEL_SUMMARY_COLUMNS, model_rows,
            formatters={
                "truncated_pct": lambda v: fmt_float(v, 6),
                "accuracy": lambda v: fmt_float(v, 8),
                "loss": lambda v: fmt_float(v, 8),
                "ece": lambda v: fmt_float(v, 8),
                "brier": lambda v: fmt_float(v, 8),
                "brier_top1": lambda v: fmt_float(v, 8),
                "mean_confidence": lambda v: fmt_float(v, 8),
            },
        )
        adaptation_path = out_dir / "adaptation_descriptive.csv"
        if adaptation["rows"]:
            write_csv_deterministic(
                adaptation_path,
                ["dataset", "split", "task", "n", "acc_arm2_ft",
                 "acc_arm2_transfer", "delta_pp", "note"],
                adaptation["rows"],
                formatters={
                    "acc_arm2_ft": lambda v: fmt_float(v, 6),
                    "acc_arm2_transfer": lambda v: fmt_float(v, 6),
                    "delta_pp": lambda v: fmt_float(v, 6),
                },
            )
        elif adaptation_path.exists():
            adaptation_path.unlink()
        with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False,
                      sort_keys=True, allow_nan=False)
            fh.write("\n")
        with open(out_dir / "validation.json", "w", encoding="utf-8") as fh:
            json.dump(validation, fh, indent=2, ensure_ascii=False,
                      sort_keys=True, allow_nan=False)
            fh.write("\n")
        md = render_summary_md(
            summary, cell_rows, model_rows, adaptation, families,
            validation, records, args,
        )
        (out_dir / "summary.md").write_text(md, encoding="utf-8")

        print(f"wrote outputs to {out_dir}")
        print(f"valid complete runs: {validation['valid_complete_runs']}/12; "
              f"invalid complete: {validation['invalid_complete_runs']}; "
              f"non-complete: {validation['non_complete_runs']}")
        print(f"primary cell tests available: {len(cell_rows)}/27; "
              f"model summary rows: {len(model_rows)}/36; "
              f"adaptation status: {adaptation['status']}")
        return 0
    finally:
        if tmp_zip_dir is not None:
            shutil.rmtree(tmp_zip_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
