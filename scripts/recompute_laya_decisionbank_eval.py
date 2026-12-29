#!/usr/bin/env python3
"""Deterministic CPU correction of A1/A2 DecisionBank evaluation metrics.

Bug fixed: ``scripts/laya_decisionbank_donor.py::_eval_record`` used the dataset
option-order ``label`` as the gold class index for ``correct`` and ``p_gold``.
For ``noul`` rows the internal Laya target order is false/true while the
dataset options can be ordered true/false, so dataset label != internal gold.
Reference semantics (notebook 02 ``prob_stats``) are:
    gold = argmax(target)
    p_gold = sum(p * target)
    correct = (pred == gold)

This script re-derives targets from the pinned DecisionBank rows (shards
SHA256-verified against the pinned revision's SHA256SUMS), validates stored
loss against the reconstructed target, validates the reconstructed gold against
arm2 reference ``correct_after_raw`` on all test rows, then rewrites:

  a1-zs/{pred_rows_dev,pred_rows_test}.jsonl.gz, metrics.csv/json,
        eval-summary-zs.json, verify-eval-zs.json, manifest.json
  a2-ft/{pred_rows_dev,pred_rows_test}.jsonl.gz, metrics.csv/json,
        eval-summary-after.json, verify-eval-after.json, manifest.json
  a1-zs-summary.json, a1-zs-summary.md

Per-row probabilities are NOT changed; no GPU rerun. Original pre-fix files
are archived in ``_archive_pre_label_fix/``. Run ``analyze`` afterwards to
regenerate ``stats/`` from the corrected pred rows.
"""
import argparse
import copy
import csv
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import laya_decisionbank_donor as L  # noqa: E402

SPLITS = ("dev", "test")
QTYPE_ORDER = ("choice", "score", "noul")
RUNS = (
    ("a1-zs", "zs", "A1"),
    ("a2-ft", "after", "A2"),
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf-8")


def write_jsonl_gz_deterministic(path, rows):
    """Same row JSON encoding as L.write_jsonl_gz, deterministic gzip mtime=0."""
    raw = b"".join(
        (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        for row in rows
    )
    with open(path, "wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=6) as gz:
            gz.write(raw)


def target_from_db_row(r, noul_flag):
    """Mirror db_to_laya + target_from_gold for the three DecisionBank qtypes."""
    t = r["qtype"]
    opts = r["options"]
    k = len(opts)
    td = r.get("target_distribution")
    label = int(r["label"])
    if t == "choice":
        labels = [chr(65 + i) for i in range(k)]
        if td is None:
            probs = {labels[label]: 1.0}
        else:
            probs = {lab: float(v) for lab, v in zip(labels, td)}
        raw = [float(probs[labels[i]]) for i in range(k)]
    elif t == "noul":
        flags = [noul_flag(o) for o in opts]
        if any(x is None for x in flags) or sorted(flags) != [False, True]:
            raise RuntimeError("noul flags invalid: %r" % (flags,))
        if td is None:
            pf = 1.0 if flags[label] is False else 0.0
            pt = 1.0 - pf
        else:
            pf = float(td[flags.index(False)])
            pt = float(td[flags.index(True)])
        # internal Laya order for noul: false, true
        raw = [pf, pt]
    elif t == "score":
        if td is None:
            probs = {str(label): 1.0}
        else:
            probs = {str(i): float(v) for i, v in enumerate(td)}
        raw = [float(probs.get(str(i), 0.0)) for i in range(k)]
    else:
        raise RuntimeError("unknown qtype: %r" % (t,))
    s = sum(raw)
    if s > 0:
        return [v / s for v in raw]
    return [1.0 / k] * k


def load_dataset_rows(path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = str(r["id"])
            if rid in rows:
                raise RuntimeError("duplicate dataset id %r" % rid)
            rows[rid] = r
    if len(rows) != 37020:
        raise RuntimeError("dataset rows %d != 37020" % len(rows))
    return rows


def load_ref_test(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if len(rows) != 21399:
        raise RuntimeError("ref test rows %d != 21399" % len(rows))
    return rows


def load_arm2_published(path):
    out = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("stage") != "after" or row.get("cal") != "raw":
                continue
            key = (row["split"], row["group"], row["name"])
            out[key] = {
                "n": int(row["n"]),
                "accuracy": float(row["accuracy"]),
                "loss": float(row["loss"]),
                "ece": float(row["ece"]),
                "brier": float(row["brier"]),
            }
    return out


def build_target_and_records(pred_rows, dataset_rows, split, run_label):
    recs = []
    items = []
    diag = {
        "rows": len(pred_rows),
        "choice_score_gold_eq_label": 0,
        "choice_score_gold_mismatch": 0,
        "noul_rows": 0,
        "noul_gold_eq_1_minus_label": 0,
        "noul_gold_mismatch": 0,
        "noul_option_orders": {},
        "loss_max_abs_diff": 0.0,
        "p_gold_old_vs_new_max_abs_diff": 0.0,
        "correct_changed": 0,
    }
    orders = Counter()
    for i, row in enumerate(pred_rows):
        rid = str(row["id"])
        if rid not in dataset_rows:
            raise RuntimeError("%s/%s row %d id %r missing from dataset rows"
                               % (run_label, split, i, rid))
        raw = dataset_rows[rid]
        if (str(row["family"]) != str(raw["family"])
                or str(row["part"]) != str(raw["part"])
                or str(row["qtype"]) != str(raw["qtype"])
                or int(row["k"]) != len(raw["options"])
                or int(row["gold_label"]) != int(raw["label"])
                or bool(row["soft_target"]) != (raw.get("target_distribution") is not None)):
            raise RuntimeError("%s/%s row %d alignment mismatch vs dataset for id=%s"
                               % (run_label, split, i, rid))
        k = int(row["k"])
        if len(row["probs"]) != k:
            raise RuntimeError("%s/%s row %d probs len %d != k %d"
                               % (run_label, split, i, len(row["probs"]), k))
        tgt = target_from_db_row(raw, L.noul_flag)
        if len(tgt) != k:
            raise RuntimeError("target len %d != k %d" % (len(tgt), k))
        gold = int(max(range(k), key=lambda j: tgt[j]))
        probs = [float(x) for x in row["probs"]]
        loss = -sum(t * math.log(max(p, 1e-12)) for t, p in zip(tgt, probs))
        diff = abs(loss - float(row["loss"]))
        diag["loss_max_abs_diff"] = max(diag["loss_max_abs_diff"], diff)
        if diff > 1e-9:
            raise RuntimeError("%s/%s row %d stored loss %r != target loss %r (diff %r)"
                               % (run_label, split, i, row["loss"], loss, diff))
        label = int(row["gold_label"])
        if row["qtype"] in ("choice", "score"):
            if gold == label:
                diag["choice_score_gold_eq_label"] += 1
            else:
                diag["choice_score_gold_mismatch"] += 1
        else:
            diag["noul_rows"] += 1
            flags = tuple(bool(L.noul_flag(o)) for o in raw["options"])
            orders[flags] += 1
            if gold == (1 - label):
                diag["noul_gold_eq_1_minus_label"] += 1
            else:
                diag["noul_gold_mismatch"] += 1
        p_gold = float(sum(p * t for p, t in zip(probs, tgt)))
        rec = dict(row)
        if int(row.get("pred", -1)) < 0 or int(row.get("pred", -1)) >= k:
            raise RuntimeError("%s/%s row %d pred out of range: %r"
                               % (run_label, split, i, row.get("pred")))
        old_p_gold = float(row["p_gold"])
        old_correct = bool(row["correct"])
        rec["gold_internal"] = gold
        rec["p_gold"] = p_gold
        rec["correct"] = bool(int(row["pred"]) == gold)
        diag["p_gold_old_vs_new_max_abs_diff"] = max(
            diag["p_gold_old_vs_new_max_abs_diff"], abs(p_gold - old_p_gold))
        if rec["correct"] != old_correct:
            diag["correct_changed"] += 1
        recs.append(rec)
        items.append({
            "id": rid,
            "group_id": str(row["group_id"]),
            "family": str(row["family"]),
            "part": str(row["part"]),
            "qtype_name": str(row["qtype"]),
            "k": k,
            "label": label,
            "target": tgt,
            "truncated": bool(row["truncated"]),
            "soft_target": bool(row["soft_target"]),
        })
    diag["noul_option_orders"] = {
        "yes_no" if k == (True, False) else "no_yes" if k == (False, True) else str(k): v
        for k, v in sorted(orders.items(), key=lambda kv: str(kv[0]))
    }
    return recs, items, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results-summary/v4-laya-donor-decisionbank")
    ap.add_argument("--dataset-rows", default="/tmp/opencode/decisionbank-devtest-rows.jsonl.gz")
    ap.add_argument("--ref-test-csv", default="results/arm2-decisionbank-nextera-full/out/test-per-baris.csv")
    ap.add_argument("--ref-metrik-csv", default="results/arm2-decisionbank-nextera-full/out/metrik.csv")
    ap.add_argument("--apply", action="store_true", help="write corrected files (default dry-run)")
    args = ap.parse_args()

    root = Path(args.root)
    dataset_rows = load_dataset_rows(args.dataset_rows)
    ref_rows = load_ref_test(args.ref_test_csv)
    ref_by_id = {str(r["id"]): r for r in ref_rows}
    arm2_pub = load_arm2_published(args.ref_metrik_csv)
    script_sha = sha256_file(HERE / "laya_decisionbank_donor.py")
    recompute_sha = sha256_file(Path(__file__).resolve())
    dataset_rows_sha = sha256_file(args.dataset_rows)
    ref_test_sha = sha256_file(args.ref_test_csv)

    run_state = {}
    for run, stage, label in RUNS:
        run_dir = root / run
        old_metrics = read_json(run_dir / "metrics.json")
        old_eval_summary = read_json(run_dir / f"eval-summary-{stage}.json")
        old_manifest = read_json(run_dir / "manifest.json")
        old_verify = read_json(run_dir / f"verify-eval-{stage}.json")
        all_rows = []
        split_recs = {}
        split_items = {}
        split_diag = {}
        new_pred_rows = {}
        for split in SPLITS:
            pred_path = run_dir / f"pred_rows_{split}.jsonl.gz"
            pred_rows = L.read_jsonl_gz(pred_path)
            expected = L.EXPECTED_SPLIT_TOTAL[split]
            if len(pred_rows) != expected:
                raise RuntimeError("%s/%s rows %d != %d" % (label, split, len(pred_rows), expected))
            recs, items, diag = build_target_and_records(pred_rows, dataset_rows, split, label)
            if split == "test":
                # Validate reconstructed gold against arm2 reference semantics.
                mismatches = 0
                for i, (rec, raw) in enumerate(zip(recs, ref_rows)):
                    if str(rec["id"]) != str(raw["id"]):
                        raise RuntimeError("ref id order mismatch at row %d" % i)
                    ref_ok = L.parse_bool(raw["correct_after_raw"], "correct_after_raw")
                    ref_pred = int(raw["pred_after_raw"])
                    ref_sem_ok = (ref_pred == int(rec["gold_internal"]))
                    if ref_ok != ref_sem_ok:
                        mismatches += 1
                diag["ref_test_semantics_mismatches"] = mismatches
                if mismatches != 0:
                    raise RuntimeError("%s test: %d rows where ref correct_after_raw != (pred==argmax(target))"
                                       % (label, mismatches))
            else:
                diag["ref_test_semantics_mismatches"] = None
            rows_m = L.compute_metric_rows(recs, items, split)
            all_rows.extend(rows_m)
            split_recs[split] = recs
            split_items[split] = items
            split_diag[split] = diag
            new_pred_rows[split] = recs

        overall_new = [r for r in all_rows if r["group"] == "overall"]
        old_overall = old_eval_summary.get("overall", [])
        print("== %s (%s) ==" % (label, run))
        for old, new in zip(old_overall, overall_new):
            print("  %s: acc %.6f -> %.6f | ece %.6f -> %.6f | brier_top1 %.6f -> %.6f"
                  % (new["split"], old["accuracy"], new["accuracy"],
                     old["ece"], new["ece"], old["brier_top1"], new["brier_top1"]))
        for split in SPLITS:
            d = split_diag[split]
            print("  %s diag: rows=%d correct_changed=%d noul=%d noul_gold=1-label=%d "
                  "noul_orders=%s loss_max_diff=%.3g ref_sem_mismatch=%r"
                  % (split, d["rows"], d["correct_changed"], d["noul_rows"],
                     d["noul_gold_eq_1_minus_label"], d["noul_option_orders"],
                     d["loss_max_abs_diff"], d["ref_test_semantics_mismatches"]))

        correction = {
            "date_local": "2026-12-29",
            "type": "post-hoc deterministic CPU recomputation from saved per-row probabilities; no GPU rerun; probs unchanged",
            "bug": ("_eval_record used dataset option-order label as gold index for correct/p_gold; "
                    "noul internal Laya target order is false/true while dataset options are ordered "
                    "true/false, so noul gold label != internal gold index; affected correct, p_gold, "
                    "ECE and brier_top1 for noul rows (loss, multiclass brier, conf unchanged)"),
            "reference_semantics": ("notebooks/02-decisionbank-nextera-full.ipynb prob_stats: "
                                    "gold=argmax(target), p_gold=sum(p*target), correct=(pred==gold)"),
            "script": {"path": "scripts/laya_decisionbank_donor.py", "sha256": script_sha},
            "recompute_script": {"path": "scripts/recompute_laya_decisionbank_eval.py",
                                 "sha256": recompute_sha},
            "dataset_rows": {
                "path": args.dataset_rows,
                "sha256": dataset_rows_sha,
                "source": ("selected dev/test rows extracted from jgeuter/DecisionBank DecisionBank-260k "
                           "@ fbeee67758966fe78bfb008b28fc771924c0bc71 shards; per-shard SHA256 verified "
                           "against pinned SHA256SUMS during extraction"),
            },
            "ref_test_csv": {"path": args.ref_test_csv, "sha256": ref_test_sha},
            "validation": {
                "splits": split_diag,
                "all_rows_count_ok": True,
                "loss_matches_reconstructed_target": True,
                "ref_test_gold_semantics_verified": True,
            },
            "overall_before": old_overall,
            "overall_after": overall_new,
            "archive": "results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/" + run,
            "note": ("GPU run artifacts (rank proofs, alignment, training, reload gate) unchanged and valid; "
                     "only evaluation metric aggregation recomputed. Pre-fix files archived."),
        }
        run_state[run] = {
            "run_dir": run_dir,
            "stage": stage,
            "old_metrics": old_metrics,
            "old_eval_summary": old_eval_summary,
            "old_manifest": old_manifest,
            "old_verify": old_verify,
            "all_rows": all_rows,
            "overall_new": overall_new,
            "split_recs": split_recs,
            "split_items": split_items,
            "split_diag": split_diag,
            "new_pred_rows": new_pred_rows,
            "correction": correction,
        }

    if not args.apply:
        print("DRY RUN OK (pass --apply to write corrected artifacts)")
        return 0

    # --- write corrected per-run artifacts ---
    for run, stage, label in RUNS:
        st = run_state[run]
        run_dir = st["run_dir"]
        for split in SPLITS:
            write_jsonl_gz_deterministic(run_dir / f"pred_rows_{split}.jsonl.gz",
                                         st["new_pred_rows"][split])
        # metrics.csv + metrics.json (metadata preserved; rows corrected)
        cols = ["split", "group", "name", "n", "loss", "accuracy", "mean_confidence",
                "ece", "brier", "brier_top1", "truncated", "truncated_pct"]
        with open(run_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in st["all_rows"]:
                w.writerow({c: r.get(c) for c in cols})
        write_json(run_dir / "metrics.json", {
            "metadata": st["old_metrics"]["metadata"],
            "rows": st["all_rows"],
        })
        # eval-summary
        ev = copy.deepcopy(st["old_eval_summary"])
        ev["overall"] = st["overall_new"]
        ev["correction"] = st["correction"]
        write_json(run_dir / f"eval-summary-{stage}.json", ev)
        # verify-eval (rows/unique ids unchanged; add correction validation record)
        ver = copy.deepcopy(st["old_verify"])
        ver["label_order_correction_checked"] = True
        ver["correction"] = {
            "script": st["correction"]["script"],
            "recompute_script": st["correction"]["recompute_script"],
            "pred_rows_sha256": {
                sp: sha256_file(run_dir / f"pred_rows_{sp}.jsonl.gz") for sp in SPLITS
            },
            "metrics_sha256": {
                "metrics.csv": sha256_file(run_dir / "metrics.csv"),
                "metrics.json": sha256_file(run_dir / "metrics.json"),
            },
        }
        write_json(run_dir / f"verify-eval-{stage}.json", ver)
        # manifest
        man = copy.deepcopy(st["old_manifest"])
        man["eval"]["overall"] = st["overall_new"]
        man["correction"] = st["correction"]
        if run == "a1-zs":
            man["gates"]["verify_eval"] = ver
        write_json(run_dir / "manifest.json", man)
        run_state[run]["manifest_new"] = man

    # --- regenerate a1-zs-summary.json / .md ---
    a1 = run_state["a1-zs"]
    a1_dir = a1["run_dir"]
    a1_manifest = a1["manifest_new"]
    a1_metrics = {sp: {} for sp in SPLITS}
    for sp in SPLITS:
        for r in [x for x in a1["all_rows"] if x["split"] == sp]:
            a1_metrics[sp][(r["group"], r["name"])] = r

    def arm2_pub_row(sp, group, name):
        k = (sp, group, name)
        if k not in arm2_pub:
            raise RuntimeError("arm2 published metrik row missing: %r" % (k,))
        return arm2_pub[k]

    overall = {}
    for sp in SPLITS:
        m = a1_metrics[sp][("overall", "all")]
        ap = arm2_pub_row(sp, "overall", "all")
        overall[sp] = {
            "n": int(m["n"]),
            "acc_a1": float(m["accuracy"]),
            "loss_a1": float(m["loss"]),
            "mean_conf_a1": float(m["mean_confidence"]),
            "ece_a1": float(m["ece"]),
            "brier_a1": float(m["brier"]),
            "truncated_n": int(m["truncated"]),
            "truncated_pct": float(m["truncated_pct"]),
            "arm2_FT_published_raw_acc": float(ap["accuracy"]),
            "arm2_FT_published_raw_loss": float(ap["loss"]),
            "arm2_FT_published_raw_ece": float(ap["ece"]),
            "arm2_FT_published_raw_brier": float(ap["brier"]),
            "descriptive_delta_pp_arm2_minus_a1": round(
                100.0 * (float(ap["accuracy"]) - float(m["accuracy"])), 4),
        }

    slides = []
    for sp in SPLITS:
        for qt in QTYPE_ORDER:
            m = a1_metrics[sp][("qtype", qt)]
            ap = arm2_pub_row(sp, "qtype", qt)
            slides.append({
                "split": sp, "slice_group": "qtype", "slice": qt,
                "n": int(m["n"]),
                "acc_a1": float(m["accuracy"]),
                "loss_a1": float(m["loss"]),
                "ece_a1": float(m["ece"]),
                "brier_a1": float(m["brier"]),
                "truncated_n": int(m["truncated"]),
                "truncated_pct": float(m["truncated_pct"]),
                "arm2_FT_published_raw_acc": float(ap["accuracy"]),
                "arm2_FT_published_raw_loss": float(ap["loss"]),
                "arm2_FT_published_raw_ece": float(ap["ece"]),
                "descriptive_delta_pp_arm2_minus_a1": round(
                    100.0 * (float(ap["accuracy"]) - float(m["accuracy"])), 4),
            })
        fams = sorted({name for (grp, name) in a1_metrics[sp] if grp == "family"})
        for fam in fams:
            m = a1_metrics[sp][("family", fam)]
            ap = arm2_pub_row(sp, "family", fam)
            slides.append({
                "split": sp, "slice_group": "family", "slice": fam,
                "n": int(m["n"]),
                "acc_a1": float(m["accuracy"]),
                "loss_a1": float(m["loss"]),
                "ece_a1": float(m["ece"]),
                "brier_a1": float(m["brier"]),
                "truncated_n": int(m["truncated"]),
                "truncated_pct": float(m["truncated_pct"]),
                "arm2_FT_published_raw_acc": float(ap["accuracy"]),
                "arm2_FT_published_raw_loss": float(ap["loss"]),
                "arm2_FT_published_raw_ece": float(ap["ece"]),
                "descriptive_delta_pp_arm2_minus_a1": round(
                    100.0 * (float(ap["accuracy"]) - float(m["accuracy"])), 4),
            })

    # truncation block (corrected acc; arm2 ref counts from alignment)
    truncation = {}
    for sp in SPLITS:
        recs = a1["split_recs"][sp]
        tr = [r for r in recs if r["truncated"]]
        nt = [r for r in recs if not r["truncated"]]
        n = len(recs)
        if sp == "dev":
            ref = a1_manifest["alignment"]["dev"]["arm2_dev_trunc_reference"]
            arm2_ref_n = int(ref["total"])
        else:
            arm2_ref_n = int(a1_manifest["alignment"]["test"]["arm2_reference_truncated_total"])
        truncation[sp] = {
            "laya_truncated_n": len(tr),
            "laya_truncated_pct": round(100.0 * len(tr) / n, 3),
            "acc_laya_truncated": round(sum(1 for r in tr if r["correct"]) / len(tr), 6),
            "acc_laya_non_truncated": round(sum(1 for r in nt if r["correct"]) / len(nt), 6),
            "n_non_truncated": len(nt),
            "arm2_truncated_ref_n": arm2_ref_n,
            "arm2_truncated_ref_pct": round(100.0 * arm2_ref_n / n, 3),
        }

    # descriptive paired test vs arm2-FT (different regimes; descriptive only)
    a1_test = a1["split_recs"]["test"]
    arm2_ok = [L.parse_bool(r["correct_after_raw"], "correct_after_raw") for r in ref_rows]
    a1_ok = [bool(r["correct"]) for r in a1_test]
    n_test = len(a1_test)
    paired = {
        "n": n_test,
        "arm2_FT_correct": int(sum(arm2_ok)),
        "a1_correct": int(sum(a1_ok)),
        "arm2_only_correct": int(sum(1 for a, b in zip(arm2_ok, a1_ok) if a and not b)),
        "a1_only_correct": int(sum(1 for a, b in zip(arm2_ok, a1_ok) if (not a) and b)),
        "delta_pp_arm2_minus_a1": round(100.0 * (sum(arm2_ok) - sum(a1_ok)) / n_test, 4),
        "label": ("DESCRIPTIVE ONLY: arm2-FT (fine-tuned DecisionBank) vs A1 Laya zero-shot; "
                  "different regimes; no p-value / no inferential test (protocol pre-registers "
                  "primary as arm2-FT minus Laya-FT A2 only)"),
    }

    # source hashes for all a1-zs files (after correction writes)
    source_hashes = {}
    for f in sorted(a1_dir.iterdir()):
        if f.is_file():
            source_hashes[f.name] = sha256_file(f)
    # preserve original key set/order: files listed in manifest
    manifest_files = [Path(p).name for p in a1_manifest["files"]]
    source_hashes = {name: source_hashes[name] for name in manifest_files}

    old_summary = read_json(root / "a1-zs-summary.json")
    summary = copy.deepcopy(old_summary)
    summary["corrected_local"] = "2026-12-29"
    summary["gates"]["verify_eval"] = read_json(a1_dir / "verify-eval-zs.json")
    summary["overall"] = overall
    summary["slides"] = slides
    summary["truncation"] = truncation
    summary["descriptive_test_paired_vs_arm2_FT"] = paired
    summary["correction"] = {
        "date_local": "2026-12-29",
        "bug": ("A1/A2 _eval_record used dataset option-order label as gold index; noul internal "
                "target order is false/true while dataset options true/false; corrected to reference "
                "prob_stats semantics gold=argmax(target), p_gold=sum(p*target), correct=(pred==gold)"),
        "affected_fields": ["correct", "p_gold", "accuracy", "ece", "brier_top1"],
        "unaffected_fields": ["loss", "brier (multiclass)", "mean_confidence", "truncated"],
        "recompute_script": {"path": "scripts/recompute_laya_decisionbank_eval.py",
                             "sha256": recompute_sha},
        "script": {"path": "scripts/laya_decisionbank_donor.py", "sha256": script_sha},
        "archive": "results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/",
        "dev_truncation_ref_fix": ("pre-fix summary had arm2 dev truncated ref 0; corrected to "
                                   "3013 (19.288%) from manifest alignment arm2_dev_trunc_reference.total"),
    }
    summary["source_hashes"] = source_hashes
    write_json(root / "a1-zs-summary.json", summary)

    # render markdown
    L_lines = []
    L_lines.append("# A1 — Laya donor zero-shot pada DecisionBank (deskriptif)")
    L_lines.append("")
    L_lines.append("- Run: `A1-laya-donor-zero-shot`; model `convaiinnovations/laya-multilingual` @ "
                   "`d271d5625fc09acfb6e28398584275fdbec9134f`; laya `0.7.0`.")
    L_lines.append("- Data: DecisionBank-260k (`jgeuter/DecisionBank` @ "
                   "`fbeee67758966fe78bfb008b28fc771924c0bc71`), dev 15.621 / test 21.399; "
                   "train tidak dipakai (zero-shot).")
    g = summary["gates"]
    rd = g["rank_devices"]
    L_lines.append("- 2-GPU T4×2 paralel: `device_count=2`, `world_size=2`; tiap rank punya GPU "
                   "sendiri (rank 0/1 device 0/1, peak alloc %.1f/%.1f MB; counts dev %d/%d, test %d/%d); "
                   "verify-eval PASS."
                   % (rd[0]["peak_allocated_mb"], rd[1]["peak_allocated_mb"],
                      rd[0]["counts"]["dev"], rd[1]["counts"]["dev"],
                      rd[0]["counts"]["test"], rd[1]["counts"]["test"]))
    L_lines.append("")
    L_lines.append("## Overall (raw, tanpa temperature scaling)")
    L_lines.append("")
    L_lines.append("| split | n | A1 acc | A1 loss | A1 ECE | A1 brier | trunc | arm2-FT acc (published) | Δ deskriptif (arm2−A1) |")
    L_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for sp in SPLITS:
        o = overall[sp]
        L_lines.append("| %s | %d | %.4f | %.4f | %.4f | %.4f | %d (%.2f%%) | %.4f | %+.2f pp |"
                       % (sp, o["n"], o["acc_a1"], o["loss_a1"], o["ece_a1"], o["brier_a1"],
                          o["truncated_n"], o["truncated_pct"],
                          o["arm2_FT_published_raw_acc"], o["descriptive_delta_pp_arm2_minus_a1"]))
    L_lines.append("")
    L_lines.append("**Pretest deskriptif pasangan test (bukan inferensial; beda rezim):** arm2-FT benar "
                   "%d vs A1 %d; arm2-only benar %d, A1-only benar %d; Δ %+.2f pp. Tidak ada p-value; "
                   "endpoint primer pra-registrasi adalah arm2-FT − Laya-FT (A2), sudah selesai dan "
                   "dilaporkan di `stats/` (A1 hanya deskriptif)."
                   % (paired["arm2_FT_correct"], paired["a1_correct"],
                      paired["arm2_only_correct"], paired["a1_only_correct"],
                      paired["delta_pp_arm2_minus_a1"]))
    L_lines.append("")
    L_lines.append("## Per qtype")
    L_lines.append("")
    L_lines.append("| split | qtype | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |")
    L_lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for s in slides:
        if s["slice_group"] != "qtype":
            continue
        L_lines.append("| %s | %s | %d | %.4f | %.4f | %.4f | %.1f%% | %.4f | %+.2f pp |"
                       % (s["split"], s["slice"], s["n"], s["acc_a1"], s["ece_a1"], s["loss_a1"],
                          s["truncated_pct"], s["arm2_FT_published_raw_acc"],
                          s["descriptive_delta_pp_arm2_minus_a1"]))
    for sp, title in (("test", "## Per family (test)"), ("dev", "## Per family (dev)")):
        L_lines.append("")
        L_lines.append(title)
        L_lines.append("")
        L_lines.append("| family | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |")
        L_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for s in slides:
            if s["split"] != sp or s["slice_group"] != "family":
                continue
            L_lines.append("| %s | %d | %.4f | %.4f | %.4f | %.1f%% | %.4f | %+.2f pp |"
                           % (s["slice"], s["n"], s["acc_a1"], s["ece_a1"], s["loss_a1"],
                              s["truncated_pct"], s["arm2_FT_published_raw_acc"],
                              s["descriptive_delta_pp_arm2_minus_a1"]))
    L_lines.append("")
    L_lines.append("## Truncation")
    L_lines.append("")
    td = truncation["dev"]
    tt = truncation["test"]
    L_lines.append("- dev: Laya trunc %d (%.2f%%), acc trunc %.4f vs non-trunc %.4f (n=%d); "
                   "arm2 ref trunc %d (%.2f%%)."
                   % (td["laya_truncated_n"], td["laya_truncated_pct"],
                      td["acc_laya_truncated"], td["acc_laya_non_truncated"],
                      td["n_non_truncated"], td["arm2_truncated_ref_n"],
                      td["arm2_truncated_ref_pct"]))
    L_lines.append("- test: Laya trunc %d (%.2f%%), acc trunc %.4f vs non-trunc %.4f (n=%d); "
                   "arm2 ref trunc %d (%.2f%%)."
                   % (tt["laya_truncated_n"], tt["laya_truncated_pct"],
                      tt["acc_laya_truncated"], tt["acc_laya_non_truncated"],
                      tt["n_non_truncated"], tt["arm2_truncated_ref_n"],
                      tt["arm2_truncated_ref_pct"]))
    L_lines.append("")
    L_lines.append("## Catatan")
    L_lines.append("")
    for c in old_summary["caveats"]:
        L_lines.append("- %s" % c)
    L_lines.append("- Koreksi label-order 2026-12-29: metrik A1/A2 dihitung ulang (CPU, probabilitas "
                   "tersimpan tidak berubah) memakai semantik referensi `gold=argmax(target)`, "
                   "`p_gold=sum(p*target)`, `correct=(pred==gold)`; artefak pra-koreksi diarsipkan di "
                   "`_archive_pre_label_fix/`; `arm2_truncated_ref_n` dev dikoreksi 0 → 3013.")
    L_lines.append("- Artefak sumber lengkap di `a1-zs/` (manifest, alignment, pred rows, metrics, rank proofs). "
                   "Analisis inferensial penuh (McNemar/BH/Holm/cluster) dijalankan "
                   "`scripts/laya_decisionbank_donor.py analyze` setelah A2 tersedia.")
    (root / "a1-zs-summary.md").write_text("\n".join(L_lines) + "\n", encoding="utf-8")

    print("APPLIED corrections to", root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
