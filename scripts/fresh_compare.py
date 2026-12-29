#!/usr/bin/env python3
"""Next-Laya fresh comparison harness: arm2 vs Laya vs Julia-1 vs Bekko-68M.

Protocol: docs/03-fresh-comparison-protocol.md (locked before any fresh run).

Modes:
  dry-adapters     Pure-python adapter validation over all manifests (no torch).
  metrics-selftest Synthetic metric checks (no torch).
  merge            Pure-python: rank prediction files + manifests -> metrics.csv/json.
  eval             torchrun entry (2 GPU gate). One rank per GPU, stride shard.
  ft               torchrun entry (2 GPU gate). Target fine-tune per protocol.

Torch imports happen inside functions so dry/merge modes run on a laptop
without torch. Eval/FT fail loud unless world_size == 2 and >= 2 GPUs visible.
"""

from __future__ import annotations

import argparse
import collections
import csv
import glob as globmod
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

SEED = 20261224
SEED_ALLOWLIST = (20261224, 20261225, 20261226)  # docs/06 §6 multi-seed allowlist
MAX_LEN = 512
HEAD_MAX_LEN = 256
JULIA_MAX_TEXT = 512
JULIA_HEAD = 256
BEKKO_CONTEXT = 512
BEKKO_QUERY = 510          # capacity - 2 (max allowed)
BEKKO_DOCUMENT = 256
EPOCHS = 2
EFFECTIVE_BATCH = 64
QTYPE_ORDER = ("choice", "score", "noul")   # laya QTYPES order 0,1,2

FT_LR = {
    "arm2": (2.5e-5, 1e-4),
    "laya": (2.5e-5, 1e-4),
    "julia": (1e-5, 1e-4),
    "bekko": (1e-5, 1e-4),
}
FT_MICRO_ACCUM = {   # micro/GPU x world(2) x accum == 64
    "arm2": (8, 4),
    "laya": (8, 4),
    "julia": (8, 4),
    "bekko": (4, 8),
}


# --------------------------------------------------------------------------
# Pure adapters: canonical manifest row -> model-native input
# --------------------------------------------------------------------------

def _require_uid(row):
    uid = row.get("uid")
    if not uid:
        raise ValueError("row without uid")
    return uid


def to_laya_question(row):
    """Canonical row -> laya external question dict {type, instructions, criteria}.

    Noul follows the arm-2 notebook convention: labels {false:no, true:yes};
    a criterion that is literally yes/no/true/false becomes None (laya then
    renders the default 'no, the statement does not hold' wording).
    """
    uid = _require_uid(row)
    q = row["question"]
    t, ins, crit = q["type"], q["instructions"], q["criteria"]
    if not isinstance(ins, str) or not ins.strip():
        raise ValueError(f"{uid}: empty instructions")
    if t == "choice":
        if not isinstance(crit, dict) or len(crit) < 2:
            raise ValueError(f"{uid}: choice needs >=2 criteria")
        out = {}
        for k, v in crit.items():
            if not isinstance(k, str) or not k or not isinstance(v, str) or not v.strip():
                raise ValueError(f"{uid}: bad choice criterion {k!r}")
            out[k] = v
        return {"type": "choice", "instructions": ins, "criteria": out}
    if t == "score":
        if not isinstance(crit, list) or len(crit) < 2:
            raise ValueError(f"{uid}: score needs >=2 levels")
        if not all(isinstance(x, str) and x.strip() for x in crit):
            raise ValueError(f"{uid}: bad score level")
        return {"type": "score", "instructions": ins, "criteria": list(crit)}
    if t == "noul":
        if not isinstance(crit, dict) or set(crit) != {"false", "true"}:
            raise ValueError(f"{uid}: noul criteria must be false/true")
        cleaned = {}
        for key in ("false", "true"):
            v = crit[key]
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"{uid}: empty noul criterion {key}")
            cleaned[key] = None if v.strip().lower() in ("yes", "no", "true", "false") else v
        return {"type": "noul", "instructions": ins, "criteria": cleaned,
                "labels": {"false": "no", "true": "yes"}}
    raise ValueError(f"{uid}: unknown type {t!r}")


def laya_target_probs(row):
    """Manifest target as the keyed-probabilities dict target_from_gold expects."""
    uid = _require_uid(row)
    tgt = row.get("target")
    if tgt is None:
        raise ValueError(f"{uid}: unlabeled row has no target")
    t = row["question"]["type"]
    opts = row["options"]
    if len(tgt) != len(opts):
        raise ValueError(f"{uid}: target len != options len")
    if t == "noul":
        return {"false": float(tgt[0]), "true": float(tgt[1])}
    return {str(o["key"]): float(p) for o, p in zip(opts, tgt)}


def uniform_probs(row):
    k = len(row["options"])
    return [1.0 / k] * k


def to_julia_row(row):
    """Canonical row -> julia.data row {state, question, type, options[text]}."""
    uid = _require_uid(row)
    q = row["question"]
    texts = [o["text"] for o in row["options"]]
    if not (2 <= len(texts) <= 20):
        raise ValueError(f"{uid}: julia requires 2..20 options, got {len(texts)}")
    if not all(isinstance(x, str) and x for x in texts):
        raise ValueError(f"{uid}: empty julia option text")
    if q["type"] == "noul" and len(texts) != 2:
        raise ValueError(f"{uid}: julia noul needs exactly [false, true]")
    return {"state": row["state"], "question": q["instructions"],
            "type": q["type"], "options": texts}


def to_bekko_request(row):
    """Canonical row -> native Bekko request (replicates BekkoModel._systemone_input)."""
    uid = _require_uid(row)
    q = row["question"]
    criteria = []
    for o in row["options"]:
        value = o.get("value") if q["type"] == "score" else None
        if q["type"] == "score" and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"{uid}: bekko score option needs numeric value, got {value!r}")
        criteria.append({
            "id": str(o["key"]),
            "description_json": json.dumps(o["text"], ensure_ascii=False, allow_nan=False),
            "value": value,
        })
    if q["type"] == "noul" and {o["key"] for o in row["options"]} not in ({"true", "false"}, {"yes", "no"}):
        raise ValueError(f"{uid}: bekko noul ids must be true/false or yes/no")
    return {
        "state_json": json.dumps(row["state"], ensure_ascii=False, allow_nan=False),
        "decisions": [{
            "id": "decision", "kind": "judgment", "type": q["type"],
            "instructions_json": json.dumps(q["instructions"], ensure_ascii=False, allow_nan=False),
            "system_prompt": "", "documents": [], "scoring": None,
            "criteria": criteria,
        }],
    }


ADAPTERS = {"laya": to_laya_question, "julia": to_julia_row, "bekko": to_bekko_request}


# --------------------------------------------------------------------------
# Metrics (pure python; ECE semantics = laya.common.ece_score, 15 bins)
# --------------------------------------------------------------------------

def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    if s <= 0 or not math.isfinite(s):
        raise ValueError("bad softmax denominator")
    return [x / s for x in exps]


def temper_probs(probs, temperature):
    if temperature == 1.0:
        return list(probs)
    powered = [max(p, 0.0) ** (1.0 / temperature) for p in probs]
    s = sum(powered)
    return [x / s for x in powered]


def ece15(conf_correct):
    """conf_correct: list of (confidence, correct01). Laya bin semantics."""
    if not conf_correct:
        return None
    bins = 15
    edges = [i / bins for i in range(bins + 1)]
    total = len(conf_correct)
    e = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        sel = [(c, y) for c, y in conf_correct
               if (c >= lo if i == 0 else c > lo) and c <= hi]
        if sel:
            mc = sum(c for c, _ in sel) / len(sel)
            my = sum(y for _, y in sel) / len(sel)
            e += (len(sel) / total) * abs(mc - my)
    return e


def compute_metrics(records):
    """records: [{probs, target, label_index}] labeled+scored only."""
    n = len(records)
    if n == 0:
        return {"n": 0, "accuracy": None, "loss": None, "ece": None,
                "brier": None, "brier_top1": None, "mean_confidence": None}
    correct = 0
    loss_sum = brier_sum = brier_top1_sum = conf_sum = 0.0
    conf_correct = []
    for r in records:
        p, tgt, lab = r["probs"], r["target"], r["label_index"]
        pred = max(range(len(p)), key=lambda i: p[i])
        ok = 1 if pred == lab else 0
        correct += ok
        loss_sum += -sum(t * math.log(max(pi, 1e-300)) for t, pi in zip(tgt, p))
        brier_sum += sum((pi - t) ** 2 for pi, t in zip(p, tgt))
        conf = p[pred]
        conf_sum += conf
        brier_top1_sum += (conf - ok) ** 2
        conf_correct.append((conf, ok))
    return {
        "n": n,
        "accuracy": correct / n,
        "loss": loss_sum / n,
        "ece": ece15(conf_correct),
        "brier": brier_sum / n,
        "brier_top1": brier_top1_sum / n,
        "mean_confidence": conf_sum / n,
    }


def metrics_selftest():
    eps = 1e-9
    # perfect
    m = compute_metrics([
        {"probs": [1.0, 0.0], "target": [1.0, 0.0], "label_index": 0},
        {"probs": [0.0, 1.0], "target": [0.0, 1.0], "label_index": 1},
    ])
    assert m["accuracy"] == 1.0 and abs(m["loss"]) < 1e-6 and m["brier"] == 0.0, m
    assert abs(m["ece"]) < eps, m
    # uniform binary, always wrong by tie-argmax(0) vs label 1
    m = compute_metrics([{"probs": [0.5, 0.5], "target": [0.0, 1.0], "label_index": 1}] * 10)
    assert m["accuracy"] == 0.0 and abs(m["loss"] - math.log(2)) < 1e-9, m
    assert abs(m["brier"] - 0.5) < 1e-9 and abs(m["brier_top1"] - 0.25) < 1e-9, m
    assert abs(m["ece"] - 0.5) < 1e-9, m   # conf .5, acc 0 -> gap .5 in one bin
    # soft target CE: p=[.8,.2], target=[.25,.75] -> -(0.25 ln .8 + .75 ln .2)
    m = compute_metrics([{"probs": [0.8, 0.2], "target": [0.25, 0.75], "label_index": 1}])
    expect = -(0.25 * math.log(0.8) + 0.75 * math.log(0.2))
    assert abs(m["loss"] - expect) < 1e-12, (m, expect)
    assert m["accuracy"] == 0.0 and abs(m["mean_confidence"] - 0.8) < 1e-12, m
    # tempering identity: tempered probs == softmax(log(p)/T)-renorm sanity
    tp = temper_probs([0.8, 0.2], 2.0)
    assert abs(sum(tp) - 1.0) < 1e-12 and tp[0] > tp[1] > 0.2, tp
    print("metrics-selftest PASS")


# --------------------------------------------------------------------------
# Manifest IO
# --------------------------------------------------------------------------

def select_files(manifests_dir, patterns):
    d = Path(manifests_dir)
    if patterns:
        files = []
        for pat in patterns:
            hits = sorted(d.glob(pat))
            if not hits:
                raise FileNotFoundError(f"no manifest matches {pat!r} in {d}")
            files.extend(hits)
    else:
        files = sorted(d.glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no manifests in {d}")
    return files


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dry_adapters(manifests_dir, patterns):
    files = select_files(manifests_dir, patterns)
    failures = collections.Counter()
    examples = {}
    total = 0
    for path in files:
        for row in read_rows(path):
            total += 1
            for name, fn in ADAPTERS.items():
                try:
                    fn(row)
                except Exception as e:  # noqa: BLE001 - report, don't crash sweep prep
                    key = f"{name}:{type(e).__name__}"
                    failures[key] += 1
                    examples.setdefault(key, f"{row.get('uid')}: {e}")
            # laya target keyed-probs round-trip for labeled rows
            if row.get("target") is not None:
                try:
                    probs = laya_target_probs(row)
                    vals = [probs[k] for k in probs]
                    assert len(vals) == len(row["options"])
                    assert abs(sum(vals) - 1.0) <= 1e-5
                except Exception as e:  # noqa: BLE001
                    key = f"laya-target:{type(e).__name__}"
                    failures[key] += 1
                    examples.setdefault(key, f"{row.get('uid')}: {e}")
    summary = {"files": len(files), "rows": total,
               "failures": dict(failures), "examples": examples}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 1 if failures else 0


# --------------------------------------------------------------------------
# Merge: predictions + manifests -> metrics (no torch)
# --------------------------------------------------------------------------

METRIC_FIELDS = ["model", "mode", "dataset", "split", "task", "n_rows", "n_labeled",
                 "n_unlabeled_excluded", "n_scored", "n_skipped", "n_truncated",
                 "n_errors", "accuracy", "loss", "ece", "brier", "brier_top1",
                 "mean_confidence"]


def _fmt(x):
    return "" if x is None else ("%.6f" % x if isinstance(x, float) else x)


def merge_predictions(manifests_dir, pred_dir, model_label, mode_label, out_dir,
                      temperature_config=None, patterns=None):
    pred_dir, out_dir = Path(pred_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = {}
    pred_files = sorted(pred_dir.glob("pred_rank*.jsonl"))
    if not pred_files:
        raise FileNotFoundError(f"no pred_rank*.jsonl in {pred_dir}")
    for pf in pred_files:
        for line in pf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            uid = r["uid"]
            if uid in preds:
                raise ValueError(f"duplicate prediction uid {uid} ({pf})")
            preds[uid] = r

    temps = None
    if temperature_config:
        cfg = json.loads(Path(temperature_config).read_text(encoding="utf-8"))
        temps = (list(cfg.get("temperature", [1.0, 1.0, 1.0])),
                 dict(cfg.get("temperature_by_options", {})))

    def temp_for(qtype, k):
        tlist, byopt = temps
        bucket = "%s:%s" % (qtype, "2" if k <= 2 else "3-5" if k <= 5 else "6-10" if k <= 10 else "11+")
        if bucket in byopt:
            return float(byopt[bucket])
        return float(tlist[QTYPE_ORDER.index(qtype)])

    rows_out = []
    extra_cal = []   # secondary calibrated rows (only when temps given)
    manifests = select_files(manifests_dir, patterns)
    seen_uids = set()
    for mpath in manifests:
        mrows = read_rows(mpath)
        recs, cal_recs = [], []
        n_lab = n_unlab = n_skip = n_trunc = n_err = 0
        for row in mrows:
            uid = row["uid"]
            seen_uids.add(uid)
            if row["label_index"] is None:
                n_unlab += 1
            else:
                n_lab += 1
            pr = preds.get(uid)
            if pr is None:
                raise ValueError(f"missing prediction for {uid} ({mpath.name})")
            if pr.get("skipped"):
                n_skip += 1
                continue
            if pr.get("error"):
                n_err += 1
                continue
            if pr.get("truncated"):
                n_trunc += 1
            if row["label_index"] is None:
                continue
            rec = {"probs": [float(x) for x in pr["probs"]],
                   "target": [float(x) for x in row["target"]],
                   "label_index": int(row["label_index"])}
            recs.append(rec)
            if temps is not None:
                cal_recs.append({"probs": temper_probs(rec["probs"], temp_for(row["question"]["type"], len(rec["probs"]))),
                                 "target": rec["target"], "label_index": rec["label_index"]})
        base = {"model": model_label, "mode": mode_label,
                "dataset": mrows[0]["dataset"] if mrows else "?",
                "split": mrows[0]["split"] if mrows else "?",
                "task": mrows[0]["task"] if mrows else "?",
                "n_rows": len(mrows), "n_labeled": n_lab,
                "n_unlabeled_excluded": n_unlab,
                "n_scored": len(recs), "n_skipped": n_skip,
                "n_truncated": n_trunc, "n_errors": n_err}
        m = compute_metrics(recs)
        rows_out.append({**base, **m})
        if temps is not None:
            extra_cal.append({**base, "model": model_label + "-shipped-temp",
                              "mode": mode_label + "-secondary", **compute_metrics(cal_recs)})
    extra_uids = set(preds) - seen_uids
    if extra_uids and not patterns:
        raise ValueError(f"{len(extra_uids)} predictions without manifest row, e.g. {sorted(extra_uids)[:3]}")

    all_rows = rows_out + extra_cal
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: _fmt(r.get(k)) for k in METRIC_FIELDS})
    (out_dir / "metrics.json").write_text(
        json.dumps({"model": model_label, "mode": mode_label,
                    "temperature_secondary": bool(temps), "rows": all_rows},
                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"merge: {len(rows_out)} cells -> {out_dir/'metrics.csv'} "
          f"(+{len(extra_cal)} calibrated-secondary rows)")
    for r in rows_out:
        print(f"{r['dataset']}/{r['split']}/{r['task']}: n={r['n_scored']} "
              f"acc={_fmt(r['accuracy'])} loss={_fmt(r['loss'])} ece={_fmt(r['ece'])} "
              f"brier={_fmt(r['brier'])} skip={r['n_skipped']} trunc={r['n_truncated']} err={r['n_errors']}")
    return 0


# --------------------------------------------------------------------------
# 2-GPU gate + rank helpers (torch)
# --------------------------------------------------------------------------

def gate_2gpu():
    import torch
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    ndev = torch.cuda.device_count()
    if ndev != 2 or world_env != 2:
        raise RuntimeError(f"need exactly 2 GPUs/world==2, got device_count={ndev} WORLD_SIZE={world_env} "
                           "(launch via torchrun --nproc_per_node=2; no 1-GPU fallback)")
    torch.cuda.set_device(local_rank)
    import torch.distributed as dist
    if not dist.is_initialized():
        dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise RuntimeError(f"world_size must be 2, got {world}")
    if local_rank != rank:
        raise RuntimeError(f"local_rank {local_rank} != rank {rank} (single node, 2 GPU expected)")
    if int(torch.cuda.current_device()) != local_rank:
        raise RuntimeError("current_device != local_rank")
    if ndev != 2:
        raise RuntimeError(f"need exactly 2 GPUs, detected {ndev}")
    return rank, world, local_rank, torch.device("cuda", local_rank)


def rank_info(rank, world, local_rank, device, extra=None):
    import torch
    info = {"rank": int(rank), "local_rank": int(local_rank),
            "device_index": int(torch.cuda.current_device()),
            "device_name": torch.cuda.get_device_name(local_rank),
            "world_size": int(world), "device_count": int(torch.cuda.device_count()),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated(local_rank) / 1e6, 1),
            "peak_reserved_mb": round(torch.cuda.max_memory_reserved(local_rank) / 1e6, 1)}
    if extra:
        info.update(extra)
    return info


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def base_record(row, **kw):
    rec = {"uid": row["uid"], "dataset": row["dataset"], "split": row["split"],
           "task": row["task"], "qtype": row["question"]["type"],
           "k": len(row["options"]), "label_index": row["label_index"],
           "target": row["target"], "probs": None, "truncated": False,
           "skipped": False, "skip_reason": None, "error": None}
    rec.update(kw)
    return rec


def set_lr(optimizer, step, total, base_lrs, warmup_frac=0.03, min_lr=1e-6):
    warm = max(1, int(total * warmup_frac))
    for group, base in zip(optimizer.param_groups, base_lrs):
        if step < warm:
            lr = base * (step + 1) / warm
        else:
            prog = (step - warm) / max(1, total - warm)
            lr = min_lr + (base - min_lr) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        group["lr"] = lr
    return [g["lr"] for g in optimizer.param_groups]


# --------------------------------------------------------------------------
# Laya / arm2 loader + eval + FT
# --------------------------------------------------------------------------

def _paksa_sdpa_soft(model):
    """Disable FlexAttention in Nextera-style remote encoders when present."""
    mods = []
    for m in model.modules():
        mod = sys.modules.get(type(m).__module__)
        if mod is not None and hasattr(mod, "HAS_FLEX_ATTENTION") and getattr(mod, "HAS_FLEX_ATTENTION", False):
            mod.HAS_FLEX_ATTENTION = False
            if mod.__name__ not in mods:
                mods.append(mod.__name__)
    return mods


def load_laya_checkpoint(ckpt):
    """Returns (model_fp32_cpu, tokenizer, cfg). Handles arm2 (Nextera remote) and Laya base."""
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from safetensors.torch import load_file
    from laya.common import DecisionModel
    ckpt = Path(ckpt)
    cfg = json.loads((ckpt / "rl_agent_config.json").read_text(encoding="utf-8-sig"))
    tok = AutoTokenizer.from_pretrained(str(ckpt / "tokenizer"), trust_remote_code=True)
    nextera = (ckpt / "encoder" / "modeling_nexterabert_v2_hf.py").exists()
    if nextera:
        ecfg = AutoConfig.from_pretrained(str(ckpt / "encoder"), trust_remote_code=True)
        enc = AutoModel.from_config(ecfg, trust_remote_code=True, attn_implementation="eager")
        _paksa_sdpa_soft(enc)
        model = DecisionModel(enc, head_layers=int(cfg.get("head_layers", 2))).float()
        model.load_state_dict(load_file(str(ckpt / "model.safetensors")), strict=True)
    else:
        from laya.train import load_checkpoint
        model, tok, cfg = load_checkpoint(str(ckpt))
    model.eval()
    return model, tok, cfg


def laya_items(tok, rows):
    """Build laya items; returns (items, records_by_idx) where failed rows get skip records."""
    from laya.common import state_room
    from laya.train import encode_state, make_item, to_internal, target_from_gold
    items, failed = [], {}
    for idx, row in enumerate(rows):
        try:
            q = to_laya_question(row)
            qi = to_internal("q", q)
            tgt_row = row["target"] if row["target"] is not None else uniform_probs(row)
            probs = {"false": tgt_row[0], "true": tgt_row[1]} if qi["t"] == "noul" else \
                {str(o["key"]): float(p) for o, p in zip(row["options"], tgt_row)}
            target = target_from_gold(qi, {"probabilities": probs})
            sids = encode_state(tok, row["state"], MAX_LEN)
            item, reason = make_item(tok, qi, target, sids, HEAD_MAX_LEN, MAX_LEN)
            if reason is not None:
                failed[idx] = base_record(row, skipped=True, skip_reason=reason)
                continue
            room = state_room(tok, qi, MAX_LEN, HEAD_MAX_LEN)
            item["_idx"] = idx
            item["_state_tokens"] = len(sids)
            item["_room"] = int(room)
            item["_truncated"] = bool(len(sids) > room)
            items.append(item)
        except Exception as e:  # noqa: BLE001 - per-row skip, recorded
            failed[idx] = base_record(row, skipped=True, skip_reason=f"exception:{type(e).__name__}:{str(e)[:200]}")
    return items, failed


def _laya_forward(model, batch, device):
    import torch
    args = (batch["input_ids"], batch["attention_mask"], batch["marker_pos"],
            batch["marker_mask"], batch["qtype"])
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        logits, _ = model(*args)
    return logits.float()


def eval_laya(model_name, ckpt, files, rank, world, device, out_dir, batch=16, limit_per_file=None):
    import torch
    from laya.train import encode_item, collate_items
    model, tok, cfg = load_laya_checkpoint(ckpt)
    model.to(device)
    out = open(Path(out_dir) / f"pred_rank{rank}.jsonl", "w", encoding="utf-8")
    counts = collections.Counter()
    t0 = time.time()
    for path in files:
        rows = read_rows(path)
        if limit_per_file:
            rows = rows[:limit_per_file]
        mine = list(range(rank, len(rows), world))
        items, failed = laya_items(tok, [rows[i] for i in mine])
        for local_idx, rec in failed.items():
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            counts["skipped"] += 1
        # process in batches, split on OOM
        by_local = {it["_idx"]: it for it in items}

        def run_chunk(idxs):
            enc = [encode_item(tok, by_local[i], MAX_LEN, HEAD_MAX_LEN) for i in idxs]
            b = collate_items([enc], tok.pad_token_id)
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items() if k != "meta"}
            with torch.no_grad():
                logits = _laya_forward(model, b, device).cpu().numpy()
            res = []
            for row_logits, i in zip(logits, idxs):
                row = rows[mine[i]]
                it = by_local[i]
                res.append(base_record(
                    row, probs=[float(x) for x in softmax([float(x) for x in row_logits[:it["k"]]])],
                    truncated=bool(it["_truncated"]), state_tokens=int(it["_state_tokens"]),
                    state_room=int(it["_room"])))
            return res

        def run_robust(idxs):
            try:
                return run_chunk(idxs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(idxs) == 1:
                    raise
                mid = len(idxs) // 2
                return run_robust(idxs[:mid]) + run_robust(idxs[mid:])

        for s in range(0, len(items), batch):
            idxs = list(range(s, min(len(items), s + batch)))
            for rec in run_robust(idxs):
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["scored"] += 1
                counts["truncated"] += int(bool(rec["truncated"]))
        counts["rows"] += len(mine)
    out.close()
    return {"seconds": round(time.time() - t0, 1), "counts": dict(counts)}


def ft_laya(model_name, ckpt, train_rows, rank, world, device, out_dir, epochs=EPOCHS, seed=SEED):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from laya.train import encode_item, collate_items, soft_ce_loss, save_checkpoint as laya_save
    model, tok, cfg0 = load_laya_checkpoint(ckpt)
    items, failed = laya_items(tok, train_rows)
    if not items:
        raise RuntimeError(f"ft {model_name}: zero train items (skips={len(failed)})")
    enc_lr, head_lr = FT_LR[model_name]
    micro, accum = FT_MICRO_ACCUM[model_name]
    if micro * world * accum != EFFECTIVE_BATCH:
        raise RuntimeError("effective batch != 64")
    my_n = (len(items) // world) * world
    shard_all = items[:my_n]
    mine = shard_all[rank::world]
    steps_per_epoch = math.ceil(len(mine) / micro)
    total_updates = epochs * math.ceil(steps_per_epoch / accum)
    # grad checkpointing: inner encoder when available + head flag
    try:
        inner = getattr(model.encoder, "encoder", None)
        if inner is not None and hasattr(inner, "set_gradient_checkpointing"):
            inner.set_gradient_checkpointing(True)
    except Exception as e:  # noqa: BLE001
        print(f"warn: inner grad ckpt unavailable: {e}", flush=True)
    model.head_checkpointing = True
    model.to(device)
    ddp = DDP(model, find_unused_parameters=True)
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": enc_lr},
                             {"params": head_params, "lr": head_lr}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    update = 0
    for ep in range(epochs):
        order = list(range(len(mine)))
        random.Random(seed + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        loss_sum, n_steps = 0.0, 0
        t_ep = time.time()
        for s in range(0, len(order), micro):
            idxs = order[s:s + micro]
            enc = [encode_item(tok, mine[i], MAX_LEN, HEAD_MAX_LEN) for i in idxs]
            b = collate_items([enc], tok.pad_token_id)
            b = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                 for k, v in b.items() if k != "meta"}
            will_update = ((n_steps + 1) % accum == 0) or (s + micro >= len(order))
            win_start = (n_steps // accum) * accum
            win_size = min(accum, steps_per_epoch - win_start)
            ctx = contextlib_null() if will_update else ddp.no_sync()
            with ctx:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits, _ = ddp(b["input_ids"], b["attention_mask"], b["marker_pos"],
                                    b["marker_mask"], b["qtype"])
                loss = soft_ce_loss(logits.float(), b["target"].float(), b["marker_mask"])
                if not torch.isfinite(loss):
                    raise RuntimeError(f"nonfinite loss ep{ep+1} step{n_steps+1}")
                scaler.scale(loss / win_size).backward()
            loss_sum += float(loss.detach().item())
            n_steps += 1
            if will_update:
                set_lr(opt, update, total_updates, [enc_lr, head_lr])
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(enc_params + head_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                update += 1
        lt = torch.tensor(loss_sum * world, device=device, dtype=torch.float64)
        dist.all_reduce(lt)
        history.append({"epoch": ep + 1, "mean_loss": round(float(lt.item()) / max(1, n_steps * world), 4),
                        "seconds": round(time.time() - t_ep, 1), "steps_per_rank": n_steps})
        print(f"[{model_name} ft] epoch {ep+1} loss {history[-1]['mean_loss']} "
              f"({history[-1]['seconds']}s)", flush=True)
    dist.barrier()
    result = {"model": model_name, "seed": seed, "train_items": len(items), "skipped_items": len(failed),
              "per_rank": len(mine), "dropped_tail": len(items) - my_n,
              "epochs": epochs, "effective_batch": EFFECTIVE_BATCH,
              "micro": micro, "accum": accum, "enc_lr": enc_lr, "head_lr": head_lr,
              "history": history}
    if rank == 0:
        out_ckpt = Path(out_dir)
        # Preserve base checkpoint config keys (esp. act_costs: laya.build_model derives
        # n_act = len(act_costs)+1; dropping it builds a 1-logit act_head and strict load fails).
        cfg_out = dict(cfg0)
        cfg_out.update({
            "encoder": cfg0.get("encoder"), "encoder_revisi": cfg0.get("encoder_revisi"),
            "head_layers": int(cfg0.get("head_layers", 2)),
            "max_len": MAX_LEN, "head_max_len": HEAD_MAX_LEN,
            "option_layout": cfg0.get("option_layout", "sequential"),
            "fine_tuned": True, "temperature": [1.0, 1.0, 1.0],
            "fresh_ft": result,
        })
        if out_ckpt.exists():
            import shutil
            shutil.rmtree(out_ckpt)
        laya_save(model, tok, cfg_out, str(out_ckpt))
        # copy remote-code encoder files from init checkpoint (arm2/Nextera)
        src_enc, dst_enc = Path(ckpt) / "encoder", out_ckpt / "encoder"
        if src_enc.exists():
            for p in src_enc.glob("*.py"):
                (dst_enc / p.name).write_bytes(p.read_bytes())
        write_json(out_ckpt / "ft-result.json", result)
    dist.barrier()
    return result


def contextlib_null():
    import contextlib
    return contextlib.nullcontext()


# --------------------------------------------------------------------------
# Julia loader + eval + FT
# --------------------------------------------------------------------------

def _julia_import(ckpt):
    sys.path.insert(0, str(Path(ckpt)))
    import julia.data  # noqa: F401
    import julia.model
    import julia.inference
    return julia.data, julia.model, julia.inference


def load_julia_engine(ckpt, device):
    jdata, jmodel, jinf = _julia_import(ckpt)
    engine = jinf.TransformerEngine(Path(ckpt), device=str(device),
                                    max_length=JULIA_MAX_TEXT, head_length=JULIA_HEAD)
    return engine, jdata, jmodel


def eval_julia(ckpt, files, rank, world, device, out_dir, batch=16, limit_per_file=None):
    import torch
    engine, jdata, _ = load_julia_engine(ckpt, device)
    tok = engine.tokenizer
    out = open(Path(out_dir) / f"pred_rank{rank}.jsonl", "w", encoding="utf-8")
    counts = collections.Counter()
    t0 = time.time()
    for path in files:
        rows = read_rows(path)
        if limit_per_file:
            rows = rows[:limit_per_file]
        mine_rows = [rows[i] for i in range(rank, len(rows), world)]
        pending = []   # (row, julia_row, truncated, opt_clipped)
        for row in mine_rows:
            try:
                jrow = to_julia_row(row)
                seq = jdata.sequence(tok, jrow, JULIA_MAX_TEXT, JULIA_HEAD)
                opt_ids = [tok(" " + x, add_special_tokens=False)["input_ids"] for x in jrow["options"]]
                clipped = any(len(x) > 48 for x in opt_ids)
                pending.append((row, jrow, bool(seq["truncated"]) or clipped))
            except Exception as e:  # noqa: BLE001
                out.write(json.dumps(base_record(row, skipped=True,
                    skip_reason=f"exception:{type(e).__name__}:{str(e)[:200]}"), ensure_ascii=False) + "\n")
                counts["skipped"] += 1

        def run_chunk(chunk):
            logits = engine.logits([c[1] for c in chunk])
            res = []
            for (row, jrow, trunc), z in zip(chunk, logits):
                res.append(base_record(row, probs=[float(x) for x in softmax([float(v) for v in z])],
                                       truncated=bool(trunc)))
            return res

        def run_robust(chunk):
            try:
                return run_chunk(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(chunk) == 1:
                    raise
                mid = len(chunk) // 2
                return run_robust(chunk[:mid]) + run_robust(chunk[mid:])

        for s in range(0, len(pending), batch):
            for rec in run_robust(pending[s:s + batch]):
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["scored"] += 1
                counts["truncated"] += int(bool(rec["truncated"]))
        counts["rows"] += len(mine_rows)
    out.close()
    return {"seconds": round(time.time() - t0, 1), "counts": dict(counts)}


def ft_julia(ckpt, train_rows, rank, world, device, out_dir, epochs=EPOCHS, seed=SEED):
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    jdata, jmodel, _ = _julia_import(ckpt)
    model = jmodel.JuliaDecisionModel.from_pretrained(Path(ckpt))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(Path(ckpt) / "tokenizer"), trust_remote_code=False)
    collator = jdata.Collator(tok, JULIA_MAX_TEXT, JULIA_HEAD)
    jrows, targets, skipped = [], [], 0
    for row in train_rows:
        if row["target"] is None:
            skipped += 1
            continue
        try:
            jdata.validate_row(to_julia_row(row), 1)
            jrows.append(to_julia_row(row))
            targets.append([float(x) for x in row["target"]])
        except Exception:  # noqa: BLE001
            skipped += 1
    if not jrows:
        raise RuntimeError("ft julia: zero train rows")
    enc_lr, head_lr = FT_LR["julia"]
    micro, accum = FT_MICRO_ACCUM["julia"]
    my_n = (len(jrows) // world) * world
    order_all = list(range(my_n))
    mine_idx = order_all[rank::world]
    steps_per_epoch = math.ceil(len(mine_idx) / micro)
    total_updates = epochs * math.ceil(steps_per_epoch / accum)
    model.to(device)
    ddp = DDP(model, find_unused_parameters=True)
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": enc_lr},
                             {"params": head_params, "lr": head_lr}], weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    history, update = [], 0
    for ep in range(epochs):
        order = list(mine_idx)
        random.Random(seed + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        loss_sum, n_steps = 0.0, 0
        t_ep = time.time()
        for s in range(0, len(order), micro):
            idxs = order[s:s + micro]
            batch = collator([jrows[i] for i in idxs], include_targets=False)
            batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            maxk = max(len(targets[i]) for i in idxs)
            tgt = torch.zeros((len(idxs), maxk), device=device, dtype=torch.float32)
            for ri, i in enumerate(idxs):
                tgt[ri, :len(targets[i])] = torch.tensor(targets[i], device=device)
            will_update = ((n_steps + 1) % accum == 0) or (s + micro >= len(order))
            win_start = (n_steps // accum) * accum
            win_size = min(accum, steps_per_epoch - win_start)
            ctx = contextlib_null() if will_update else ddp.no_sync()
            with ctx:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = ddp(batch["input_ids"], batch["attention_mask"], batch["marker_pos"],
                                 batch["marker_mask"], batch["qtype"]).float()
                mask = batch["marker_mask"].bool()
                logp = torch.log_softmax(logits.masked_fill(~mask, -1e4), -1)
                loss = -(tgt * logp * mask.float()).sum(-1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"julia ft nonfinite loss ep{ep+1} step{n_steps+1}")
                scaler.scale(loss / win_size).backward()
            loss_sum += float(loss.detach().item())
            n_steps += 1
            if will_update:
                set_lr(opt, update, total_updates, [enc_lr, head_lr])
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(enc_params + head_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                update += 1
        lt = torch.tensor(loss_sum * world, device=device, dtype=torch.float64)
        dist.all_reduce(lt)
        history.append({"epoch": ep + 1, "mean_loss": round(float(lt.item()) / max(1, n_steps * world), 4),
                        "seconds": round(time.time() - t_ep, 1), "steps_per_rank": n_steps})
        print(f"[julia ft] epoch {ep+1} loss {history[-1]['mean_loss']} ({history[-1]['seconds']}s)", flush=True)
    dist.barrier()
    result = {"model": "julia", "seed": seed, "train_rows": len(jrows), "skipped_rows": skipped,
              "per_rank": len(mine_idx), "dropped_tail": len(jrows) - my_n,
              "epochs": epochs, "effective_batch": EFFECTIVE_BATCH,
              "micro": micro, "accum": accum, "enc_lr": enc_lr, "head_lr": head_lr,
              "history": history}
    if rank == 0:
        import shutil
        out_ckpt = Path(out_dir)
        if out_ckpt.exists():
            shutil.rmtree(out_ckpt)
        model.save_pretrained(out_ckpt)
        src_tok = Path(ckpt) / "tokenizer"
        if src_tok.exists():
            shutil.copytree(src_tok, out_ckpt / "tokenizer")
            # copy julia package code so the FT checkpoint stays self-contained
        src_pkg = Path(ckpt) / "julia"
        if src_pkg.exists():
            shutil.copytree(src_pkg, out_ckpt / "julia", dirs_exist_ok=True)
        write_json(out_ckpt / "ft-result.json", result)
    dist.barrier()
    return result


# --------------------------------------------------------------------------
# Bekko loader + eval + FT
# --------------------------------------------------------------------------

def _bekko_import(ckpt):
    import importlib.util
    ckpt = Path(ckpt)
    cand = ckpt / "inference_v0.py"
    if not cand.exists():
        cand = ckpt / "0_BekkoInference" / "inference_v0.py"
    if not cand.exists():
        raise FileNotFoundError(f"bekko inference_v0.py not found under {ckpt}")
    spec = importlib.util.spec_from_file_location("bekko_inference_v0", str(cand))
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("bekko_inference_v0", mod)
    spec.loader.exec_module(mod)
    return mod


def load_bekko_runtime(ckpt):
    mod = _bekko_import(ckpt)
    runtime = mod.BekkoInference.load(str(ckpt), subfolder="0_BekkoInference", local_files_only=True)
    return mod, runtime


def eval_bekko(ckpt, files, rank, world, device, out_dir, batch_groups=64, limit_per_file=None):
    import torch
    mod, runtime = load_bekko_runtime(ckpt)
    runtime.to(device)
    runtime.set_attention_implementation("sdpa", device=device)
    runtime.eval()
    tok = runtime.tokenizer
    out = open(Path(out_dir) / f"pred_rank{rank}.jsonl", "w", encoding="utf-8")
    counts = collections.Counter()
    t0 = time.time()
    for path in files:
        rows = read_rows(path)
        if limit_per_file:
            rows = rows[:limit_per_file]
        mine_rows = [rows[i] for i in range(rank, len(rows), world)]
        pending = []   # (row, group, truncated_est)
        for row in mine_rows:
            try:
                groups = mod.input_groups(to_bekko_request(row))
                g = groups[0]
                qlen = len(tok(g.query, add_special_tokens=False)["input_ids"])
                trunc = qlen > BEKKO_QUERY
                if not trunc:
                    for cand in g.candidates:
                        if len(tok(cand, add_special_tokens=False)["input_ids"]) > BEKKO_DOCUMENT:
                            trunc = True
                            break
                pending.append((row, g, bool(trunc)))
            except Exception as e:  # noqa: BLE001
                out.write(json.dumps(base_record(row, skipped=True,
                    skip_reason=f"exception:{type(e).__name__}:{str(e)[:200]}"), ensure_ascii=False) + "\n")
                counts["skipped"] += 1
        for s in range(0, len(pending), batch_groups):
            chunk = pending[s:s + batch_groups]
            probs_list = runtime.predict_groups(
                [c[1] for c in chunk], batch_size=128, token_budget=64000,
                query_length=BEKKO_QUERY, document_length=BEKKO_DOCUMENT,
                context_length=BEKKO_CONTEXT, show_progress_bar=False)
            for (row, _g, trunc), p in zip(chunk, probs_list):
                rec = base_record(row, probs=[float(x) for x in p.tolist()], truncated=bool(trunc),
                                  truncated_est=True)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                counts["scored"] += 1
                counts["truncated"] += int(bool(trunc))
        counts["rows"] += len(mine_rows)
    out.close()
    return {"seconds": round(time.time() - t0, 1), "counts": dict(counts)}


def _allreduce_grads(model, world):
    """Flat allreduce: ranks may legitimately miss grads for different heads
    per microbatch window, so presence is allreduced too (no deadlock)."""
    import torch
    import torch.distributed as dist
    params = list(model.parameters())
    if not params:
        return
    device = params[0].device
    flat = torch.cat([
        (p.grad.detach().reshape(-1).to(torch.float32) if p.grad is not None
         else torch.zeros(p.numel(), device=device, dtype=torch.float32))
        for p in params])
    present = torch.tensor([1.0 if p.grad is not None else 0.0 for p in params],
                           device=device, dtype=torch.float32)
    dist.all_reduce(present, op=dist.ReduceOp.SUM)
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    flat /= world
    off = 0
    for p, pres in zip(params, present.tolist()):
        n = p.numel()
        if pres > 0:
            p.grad = flat[off:off + n].view_as(p).to(p.dtype).clone()
        else:
            p.grad = None
        off += n


def ft_bekko(ckpt, train_rows, rank, world, device, out_dir, epochs=EPOCHS, seed=SEED):
    import torch
    import torch.distributed as dist
    mod, runtime = load_bekko_runtime(ckpt)
    runtime.to(device)
    runtime.set_attention_implementation("sdpa", device=device)
    for p in runtime.parameters():
        p.requires_grad_(True)
    groups_all, skipped = [], 0
    for row in train_rows:
        if row["target"] is None:
            skipped += 1
            continue
        try:
            g0 = mod.input_groups(to_bekko_request(row))[0]
            groups_all.append(mod.Group(
                query=g0.query, candidates=g0.candidates, task=g0.task,
                target=[float(x) for x in row["target"]],
                query_parts=g0.query_parts, metadata=g0.metadata))
        except Exception:  # noqa: BLE001
            skipped += 1
    if not groups_all:
        raise RuntimeError("ft bekko: zero train groups")
    enc_lr, head_lr = FT_LR["bekko"]
    micro, accum = FT_MICRO_ACCUM["bekko"]
    my_n = (len(groups_all) // world) * world
    mine = groups_all[:my_n][rank::world]
    steps_per_epoch = math.ceil(len(mine) / micro)
    total_updates = epochs * math.ceil(steps_per_epoch / accum)
    enc_params = [p for n, p in runtime.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    head_params = [p for n, p in runtime.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": enc_lr},
                             {"params": head_params, "lr": head_lr}], weight_decay=0.01)
    history, update = [], 0
    for ep in range(epochs):
        order = list(range(len(mine)))
        random.Random(seed + ep).shuffle(order)
        opt.zero_grad(set_to_none=True)
        runtime.train()
        loss_sum, n_steps = 0.0, 0
        t_ep = time.time()
        for s in range(0, len(order), micro):
            idxs = order[s:s + micro]
            batch_groups = [mine[i] for i in idxs]
            prepared = runtime.prepare_groups(batch_groups, query_length=BEKKO_QUERY,
                                              document_length=BEKKO_DOCUMENT,
                                              context_length=BEKKO_CONTEXT)
            features = mod.to_device(mod.collate_groups(prepared, runtime), device)
            scores = runtime(features)["scores"].flatten().float()
            # masked soft CE over padded group logits
            maxk = max(len(g.target) for g in batch_groups)
            padded = torch.full((len(batch_groups), maxk), -1e9, device=device, dtype=torch.float32)
            tgt = torch.zeros((len(batch_groups), maxk), device=device, dtype=torch.float32)
            off = 0
            for gi, g in enumerate(batch_groups):
                k = len(g.target)
                padded[gi, :k] = scores[off:off + k]
                tgt[gi, :k] = torch.tensor(g.target, device=device, dtype=torch.float32)
                off += k
            loss = -(tgt * torch.log_softmax(padded, dim=-1)).sum() / len(batch_groups)
            if not torch.isfinite(loss):
                raise RuntimeError(f"bekko ft nonfinite loss ep{ep+1} step{n_steps+1}")
            will_update = ((n_steps + 1) % accum == 0) or (s + micro >= len(order))
            win_start = (n_steps // accum) * accum
            win_size = min(accum, steps_per_epoch - win_start)
            (loss / win_size).backward()
            loss_sum += float(loss.detach().item())
            n_steps += 1
            if will_update:
                _allreduce_grads(runtime, world)
                set_lr(opt, update, total_updates, [enc_lr, head_lr])
                torch.nn.utils.clip_grad_norm_(enc_params + head_params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                update += 1
        lt = torch.tensor(loss_sum * world, device=device, dtype=torch.float64)
        dist.all_reduce(lt)
        history.append({"epoch": ep + 1, "mean_loss": round(float(lt.item()) / max(1, n_steps * world), 4),
                        "seconds": round(time.time() - t_ep, 1), "steps_per_rank": n_steps})
        print(f"[bekko ft] epoch {ep+1} loss {history[-1]['mean_loss']} ({history[-1]['seconds']}s)", flush=True)
    dist.barrier()
    result = {"model": "bekko", "seed": seed, "train_groups": len(groups_all), "skipped_rows": skipped,
              "per_rank": len(mine), "dropped_tail": len(groups_all) - my_n,
              "epochs": epochs, "effective_batch": EFFECTIVE_BATCH,
              "micro": micro, "accum": accum, "enc_lr": enc_lr, "head_lr": head_lr,
              "grad_sync": "manual allreduce (dict-input forward; DDP-equivalent for AdamW)",
              "history": history}
    if rank == 0:
        import shutil
        from safetensors.torch import save_file
        out_ckpt = Path(out_dir)
        sub = out_ckpt / "0_BekkoInference"
        src_sub = Path(ckpt) / "0_BekkoInference"
        if out_ckpt.exists():
            shutil.rmtree(out_ckpt)
        shutil.copytree(src_sub, sub)
        save_file({k: v.detach().cpu().contiguous() for k, v in runtime.state_dict().items()},
                  str(sub / "model.safetensors"))
        for fname in ("inference_v0.py", "modeling_bekko.py"):
            src = Path(ckpt) / fname
            if src.exists():
                shutil.copy2(src, out_ckpt / fname)
        write_json(out_ckpt / "ft-result.json", result)
    dist.barrier()
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def cmd_eval(args):
    rank, world, _lr, device = gate_2gpu()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    files = select_files(args.manifests, args.files)
    t0 = time.time()
    if args.model in ("arm2", "laya"):
        info = eval_laya(args.model, args.checkpoint, files, rank, world, device,
                         args.out, batch=args.batch, limit_per_file=args.limit_per_file)
    elif args.model == "julia":
        info = eval_julia(args.checkpoint, files, rank, world, device,
                          args.out, batch=args.batch, limit_per_file=args.limit_per_file)
    elif args.model == "bekko":
        info = eval_bekko(args.checkpoint, files, rank, world, device, args.out,
                          batch_groups=max(1, args.batch * 4), limit_per_file=args.limit_per_file)
    else:
        raise ValueError(args.model)
    info = rank_info(rank, world, _lr, device, {**info, "model": args.model,
                                                "checkpoint": str(args.checkpoint),
                                                "files": [p.name for p in files],
                                                "wall_seconds": round(time.time() - t0, 1)})
    write_json(Path(args.out) / f"rank_info_rank{rank}.json", info)
    import torch.distributed as dist
    dist.barrier()
    if rank == 0:
        print(json.dumps(info, indent=2)[:2000], flush=True)
    return 0


def cmd_ft(args):
    if args.seed not in SEED_ALLOWLIST:
        raise ValueError(f"seed {args.seed} not in allowlist {SEED_ALLOWLIST}")
    rank, world, _lr, device = gate_2gpu()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    files = select_files(args.manifests, args.files)
    train_rows = []
    for f in files:
        train_rows.extend(read_rows(f))
    labeled = [r for r in train_rows if r["target"] is not None]
    print(f"ft {args.model}: {len(train_rows)} rows, {len(labeled)} labeled, "
          f"{len(train_rows) - len(labeled)} unlabeled excluded", flush=True)
    t0 = time.time()
    if args.model in ("arm2", "laya"):
        result = ft_laya(args.model, args.checkpoint, labeled, rank, world, device,
                         args.out, epochs=args.epochs, seed=args.seed)
    elif args.model == "julia":
        result = ft_julia(args.checkpoint, labeled, rank, world, device, args.out,
                          epochs=args.epochs, seed=args.seed)
    elif args.model == "bekko":
        result = ft_bekko(args.checkpoint, labeled, rank, world, device, args.out,
                          epochs=args.epochs, seed=args.seed)
    else:
        raise ValueError(args.model)
    info = rank_info(rank, world, _lr, device, {"model": args.model, "ft": result,
                                                "seed": args.seed,
                                                "wall_seconds": round(time.time() - t0, 1),
                                                "train_files": [p.name for p in files]})
    Path(args.out).mkdir(parents=True, exist_ok=True)
    write_json(Path(args.out) / f"rank_info_rank{rank}.json", info)
    import torch.distributed as dist
    dist.barrier()
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("dry-adapters")
    p.add_argument("--manifests", default="data/manifests")
    p.add_argument("--files", nargs="*", default=None)

    sub.add_parser("metrics-selftest")

    p = sub.add_parser("merge")
    p.add_argument("--manifests", default="data/manifests")
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--temperature-config", default=None,
                   help="rl_agent_config.json for arm2 shipped-temperature secondary metrics")
    p.add_argument("--files", nargs="*", default=None,
                   help="restrict merge to these manifest files (FT eval subsets)")

    for name in ("eval", "ft"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, choices=["arm2", "laya", "julia", "bekko"])
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--manifests", default="data/manifests")
        p.add_argument("--files", nargs="*", default=None)
        p.add_argument("--out", required=True)
        if name == "eval":
            p.add_argument("--batch", type=int, default=16)
            p.add_argument("--limit-per-file", type=int, default=None)
        else:
            p.add_argument("--epochs", type=int, default=EPOCHS)
            p.add_argument("--seed", type=int, default=SEED,
                           help=f"FT shuffle seed; allowlist {SEED_ALLOWLIST}")
    return ap


def main():
    args = build_parser().parse_args()
    if args.cmd == "dry-adapters":
        return dry_adapters(args.manifests, args.files)
    if args.cmd == "metrics-selftest":
        metrics_selftest()
        return 0
    if args.cmd == "merge":
        return merge_predictions(args.manifests, args.pred_dir, args.model, args.mode,
                                 args.out, temperature_config=args.temperature_config,
                                 patterns=args.files)
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "ft":
        return cmd_ft(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
