#!/usr/bin/env python3
"""Generate notebooks/04-fresh-ft.ipynb (dedicated RUN_FT Kaggle kernel, 2xT4).

Locked protocol: docs/03-fresh-comparison-protocol.md (fine-tune target) and
docs/06-sota-hardening-protocol.md §5/§6.  This notebook is FT-only: no
zero-shot/transfer sweep code exists here.  It expects a private Kaggle
dataset containing fresh_compare.py (with the --seed patch), manifests/
(or manifests.zip) and arm2_model/ (or arm2_model.zip).

The notebook is a task runner/reporter: all torch work is delegated to
scripts/fresh_compare.py subcommands ft/eval/merge via torchrun --nproc_per_node=2.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "04-fresh-ft.ipynb"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


CELLS = [
    md("""# Next-Laya 04 — RUN_FT fresh target fine-tune (12 run, 2xT4)

Protokol terkunci: `docs/03-fresh-comparison-protocol.md` §Fine-tune target +
`docs/06-sota-hardening-protocol.md` §5/§6. Kernel ini **FT-only**:

- Urutan 12 run: dataset `refusal → routing → decisiongator`; model
  `arm2 → laya → julia → bekko` (arm2 anchor dulu per dataset).
- Seed terkunci `20261224` (allowlist `{20261224, 20261225, 20261226}`), dikirim
  eksplisit lewat `--seed`, dicatat di manifest + `ft-result.json` + rank_info.
- Zero-shot/transfer **tidak pernah dijalankan** di kernel ini (`RUN_ZS=False`,
  tidak ada loop ZS); `RUN_FT=True`.
- Semua FT/eval lewat `torchrun --standalone --nproc_per_node=2` T4 x2 paralel;
  GPU != 2 / `world_size != 2` / `device_count != 2` / rank_info hilang -> gagal
  loud (tanpa fallback 1 GPU).
- Output bersih: `results/ft-<model>-<ds>/...` (label merge `<model>-ft-<ds>`),
  `results/manifest.json` 12 status, zip `results/` saja (tanpa `ft/`, `models/`).
- Budget internal: stop launch run baru di `start + 10 jam`; timeout per command
  di-cap 3600 s (FT/eval) dan dibatasi sisa waktu sebelum deadline.
"""),
    md("""## 1. Setup, guard, dan lokasi dataset input privat"""),
    code("""import hashlib, json, os, shutil, signal, subprocess, sys, time, traceback, zipfile
from datetime import datetime, timezone
from pathlib import Path

RUN_ZS = False   # locked OFF: kernel ini dedicated FT, tidak pernah run ZS
RUN_FT = True    # dedicated RUN_FT (12 run)
SEED = 20261224  # seed terkunci; dikirim eksplisit via --seed
SEED_ALLOWLIST = (20261224, 20261225, 20261226)
assert RUN_FT and not RUN_ZS and SEED in SEED_ALLOWLIST, "guard RUN_FT/seed salah"

START_TS = time.time()
START_ISO = datetime.now(timezone.utc).isoformat(timespec="seconds")
DEADLINE_TS = START_TS + 10 * 3600   # tidak launch run baru setelah start+10 jam
RESERVE_SECONDS = 10 * 60             # margin cleanup/zip di dalam deadline


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
RESULTS = WORK / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
FT_DIR = WORK / "ft"

# Locate private input dataset: <base>/fresh_compare.py (with --seed) +
# manifests/ (or manifests.zip) + arm2_model/ (or arm2_model.zip).
SCRIPT = MANIFESTS = ARM2 = None
INP = Path("/kaggle/input")
unpacked = WORK / "unpacked"
hits = sorted(INP.glob("*/fresh_compare.py")) if INP.exists() else []
print("diag /kaggle/input:", sorted(p.name for p in INP.iterdir()) if INP.exists() else "missing")


def _unzip_dir(zip_path, dest, expected_member):
    # Accept either a zip with a top-level <expected_member>/ folder or flat contents
    # (kaggle --dir-mode zip archives folder contents without the folder prefix).
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)
    cand = dest / expected_member
    if cand.is_dir():
        return cand
    return dest


for hit in hits:
    base = hit.parent
    try:
        script_text = hit.read_text(encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        print("skip unreadable script", hit, e)
        continue
    if "--seed" not in script_text:
        print("skip stale script (no --seed patch):", hit)
        continue
    mdir = base / "manifests"
    if not mdir.exists() and (base / "manifests.zip").exists():
        mdir = _unzip_dir(base / "manifests.zip", unpacked / "manifests_zip", "manifests")
    adir = base / "arm2_model"
    if not adir.exists() and (base / "arm2_model.zip").exists():
        adir = _unzip_dir(base / "arm2_model.zip", unpacked / "arm2_model_zip", "arm2_model")
    print("candidate", base, "manifests:", mdir.exists(),
          "arm2:", (adir / "model.safetensors").exists())
    if mdir.exists() and (adir / "model.safetensors").exists():
        SCRIPT, MANIFESTS, ARM2 = hit, mdir, adir
        break
if SCRIPT is None:
    raise RuntimeError(
        "dataset input privat (fresh_compare.py ber--seed + manifests/ + arm2_model/) "
        "tidak ditemukan di /kaggle/input; diag di atas")
print("SCRIPT:", SCRIPT, "sha256:", sha256_file(SCRIPT))
print("MANIFESTS:", MANIFESTS)
print("ARM2:", ARM2)

n_jsonl = len(list(MANIFESTS.glob("*.jsonl")))
if n_jsonl != 66 or not (MANIFESTS / "audit.json").exists():
    raise RuntimeError(f"manifests tidak lengkap: {n_jsonl} jsonl, audit.json ada="
                       f"{(MANIFESTS / 'audit.json').exists()}")

shutil.copy2(SCRIPT, WORK / "fresh_compare.py")
SCRIPT = WORK / "fresh_compare.py"
if "--seed" not in SCRIPT.read_text(encoding="utf-8"):
    raise RuntimeError("fresh_compare.py yang dicopy tidak punya patch --seed")
print("copied script:", SCRIPT, "sha256:", sha256_file(SCRIPT))
"""),
    md("""## 2. Paket + gate 2 GPU"""),
    code("""def run_checked(cmd, **kw):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    r = subprocess.run(cmd, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command gagal rc={r.returncode}: {' '.join(str(x) for x in cmd)}")
    return r

run_checked([sys.executable, "-m", "pip", "install", "-q",
             "laya", "sentence-transformers", "transformers>=5", "safetensors",
             "huggingface_hub", "pyarrow", "tqdm"])

import torch, transformers
import laya
print("torch", torch.__version__, "| transformers", transformers.__version__,
      "| laya", getattr(laya, "__version__", "?"))
ndev = torch.cuda.device_count()
gpu_names = [torch.cuda.get_device_name(i) for i in range(ndev)]
print("cuda devices:", ndev, gpu_names)
if ndev != 2:
    raise RuntimeError(f"butuh tepat 2 GPU (Kaggle T4 x2); terdeteksi {ndev}")
"""),
    md("""## 3. Checkpoint input (HF pinned revision + arm2 dataset v3)"""),
    code("""from huggingface_hub import snapshot_download

MODELS = WORK / "models"
MODELS.mkdir(parents=True, exist_ok=True)
PINNED = {
    "laya": ("convaiinnovations/laya-multilingual",
             "d271d5625fc09acfb6e28398584275fdbec9134f", None),
    "julia": ("SupersonicLabs/Julia-1",
              "9c4e0c5870f7841fb74a23033eab723b3fea7bd7",
              ["assets/*", "metrics/*", "onnx_browser/*"]),
    "bekko": ("hotchpotch/bekko-system-one-v0-68m",
              "ab7685f23e5edbc1acb12ced4f2c4e12591efa69",
              ["onnx_browser/*"]),
}
CKPT = {"arm2": str(ARM2)}
for label, (repo, rev, ignore) in PINNED.items():
    dest = MODELS / label
    if not (dest / "model.safetensors").exists() and not (
            dest / "0_BekkoInference" / "model.safetensors").exists():
        snapshot_download(repo, revision=rev, local_dir=str(dest),
                          ignore_patterns=ignore or [])
    CKPT[label] = str(dest)
    print(label, "->", dest, "exists:", dest.exists())

required = {
    "arm2": ["model.safetensors", "rl_agent_config.json",
             "tokenizer/tokenizer_config.json", "encoder/config.json",
             "encoder/modeling_nexterabert_v2_hf.py"],
    "laya": ["model.safetensors", "rl_agent_config.json",
             "tokenizer/tokenizer_config.json", "encoder/config.json"],
    "julia": ["model.safetensors", "julia_config.json",
              "tokenizer/tokenizer_config.json", "encoder/config.json", "julia/data.py"],
    "bekko": ["inference_v0.py", "0_BekkoInference/model.safetensors",
              "0_BekkoInference/inference_config.json",
              "0_BekkoInference/tokenizer/tokenizer_config.json"],
}
for label, files in required.items():
    missing = [f for f in files if not (Path(CKPT[label]) / f).exists()]
    if missing:
        raise RuntimeError(f"checkpoint {label} tidak lengkap, hilang: {missing}")

arm2_w = Path(CKPT["arm2"]) / "model.safetensors"
arm2_bytes = arm2_w.stat().st_size
arm2_sha = sha256_file(arm2_w)
print("arm2 model.safetensors:", arm2_bytes, "bytes", arm2_sha)
if arm2_bytes != 287471824:
    raise RuntimeError(f"arm2 model.safetensors bytes tidak sesuai: {arm2_bytes}")
if arm2_sha != "85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f":
    raise RuntimeError(f"arm2 model.safetensors sha256 tidak sesuai: {arm2_sha}")
print("semua checkpoint terpin lengkap; arm2 sha256/bytes terverifikasi")
"""),
    md("""## 4. Metrics self-test, dry-adapters, dan pre-flight locked manifests"""),
    code("""run_checked([sys.executable, str(SCRIPT), "metrics-selftest"])
run_checked([sys.executable, str(SCRIPT), "dry-adapters", "--manifests", str(MANIFESTS)])
"""),
    code("""# Locked FT_SETS (notebook 03 cell 11, urutan eksekusi refusal->routing->decisiongator)
FT_SETS = {
    "refusal": {
        "train": ["tamarillo_refusal__synth_train__refusal.jsonl"],
        "eval": ["tamarillo_refusal__synth_stress_test__refusal.jsonl",
                 "tamarillo_refusal__phi4_disclaimer_stress__refusal.jsonl",
                 "tamarillo_refusal__synth_val__refusal.jsonl"],
    },
    "routing": {
        "train": ["tamarillo_routing__train__routing.jsonl"],
        "eval": ["tamarillo_routing__phi4_ood_test__routing.jsonl",
                 "tamarillo_routing__val__routing.jsonl"],
    },
    "decisiongator": {
        "train": ["decisiongator__train__yes_no.jsonl",
                  "decisiongator__train__choices.jsonl"],
        "eval": ["decisiongator__test__yes_no.jsonl",
                 "decisiongator__test__choices.jsonl",
                 "decisiongator__validation__yes_no.jsonl",
                 "decisiongator__validation__choices.jsonl"],
    },
}
DATASET_ORDER = ("refusal", "routing", "decisiongator")
MODEL_ORDER = ("arm2", "laya", "julia", "bekko")
DS_CANONICAL = {"refusal": "tamarillo_refusal",
                "routing": "tamarillo_routing",
                "decisiongator": "decisiongator"}
EXPECTED_COUNTS = {"refusal": (4106, 959), "routing": (1642, 748),
                   "decisiongator": (3190, 946)}
EXPECTED_CELLS = {"refusal": 3, "routing": 2, "decisiongator": 4}

LOCKED = {
    "tamarillo_refusal__synth_train__refusal.jsonl": {"rows": 4106, "labeled": 4106, "bytes": 5080104},
    "tamarillo_refusal__synth_stress_test__refusal.jsonl": {"rows": 534, "labeled": 534, "bytes": 671203},
    "tamarillo_refusal__phi4_disclaimer_stress__refusal.jsonl": {"rows": 252, "labeled": 252, "bytes": 474840},
    "tamarillo_refusal__synth_val__refusal.jsonl": {"rows": 173, "labeled": 173, "bytes": 214481},
    "tamarillo_routing__train__routing.jsonl": {"rows": 1642, "labeled": 1642, "bytes": 4470777},
    "tamarillo_routing__phi4_ood_test__routing.jsonl": {"rows": 334, "labeled": 334, "bytes": 926925},
    "tamarillo_routing__val__routing.jsonl": {"rows": 414, "labeled": 414, "bytes": 1124053},
    "decisiongator__train__yes_no.jsonl": {"rows": 2982, "labeled": 2982, "bytes": 2503469},
    "decisiongator__train__choices.jsonl": {"rows": 208, "labeled": 208, "bytes": 159904},
    "decisiongator__test__yes_no.jsonl": {"rows": 480, "labeled": 480, "bytes": 420434},
    "decisiongator__test__choices.jsonl": {"rows": 80, "labeled": 80, "bytes": 63902},
    "decisiongator__validation__yes_no.jsonl": {"rows": 352, "labeled": 352, "bytes": 296616},
    "decisiongator__validation__choices.jsonl": {"rows": 34, "labeled": 34, "bytes": 26997},
}


def _check(cond, msg):
    if not cond:
        raise RuntimeError(msg)


audit = json.loads((MANIFESTS / "audit.json").read_text(encoding="utf-8"))
audit_files = audit.get("files", {})
_check(len(audit_files) == 66, f"audit.json files={len(audit_files)} != 66")
_check(len(list(MANIFESTS.glob("*.jsonl"))) == 66, "manifest jsonl count != 66")

LOCKED_UIDS = {}
for fname, meta in LOCKED.items():
    p = MANIFESTS / fname
    _check(p.exists(), f"locked manifest hilang: {fname}")
    actual_bytes = p.stat().st_size
    _check(actual_bytes == meta["bytes"],
           f"{fname} bytes {actual_bytes} != {meta['bytes']}")
    sha = sha256_file(p)
    ae = audit_files.get(fname)
    _check(ae is not None, f"{fname} tidak ada di audit.json")
    _check(ae.get("bytes") == actual_bytes and ae.get("sha256") == sha,
           f"{fname} tidak cocok dengan audit.json (bytes/sha256)")
    n_rows = 0
    n_labeled = 0
    uids = set()
    with open(p, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            n_rows += 1
            uid = row.get("uid")
            _check(bool(uid), f"{fname}:{ln} tanpa uid")
            _check(uid not in uids, f"{fname}:{ln} uid duplikat {uid}")
            uids.add(uid)
            if row.get("target") is not None and row.get("label_index") is not None:
                n_labeled += 1
    _check(n_rows == meta["rows"], f"{fname} rows {n_rows} != {meta['rows']}")
    _check(n_labeled == meta["labeled"],
           f"{fname} labeled {n_labeled} != {meta['labeled']} (harus fully labeled)")
    LOCKED_UIDS[fname] = uids

used_files = {f for spec in FT_SETS.values()
              for f in spec["train"] + spec["eval"]}
_check(used_files == set(LOCKED), "FT_SETS tidak sama dengan daftar file locked")

train_uid_owner = {}
PREFLIGHT = {}
for ds in DATASET_ORDER:
    spec = FT_SETS[ds]
    train_uids = set()
    for f in spec["train"]:
        _check(f in LOCKED, f"{ds}: train file tidak locked {f}")
        overlap = train_uids & LOCKED_UIDS[f]
        _check(not overlap, f"{ds}: duplicate uid antar train file {len(overlap)}")
        # cross-dataset train UID overlap must be 0
        cross = set(LOCKED_UIDS[f]) & set(train_uid_owner)
        _check(not cross, f"{ds}: train UID overlap lintas dataset {len(cross)}")
        for u in LOCKED_UIDS[f]:
            train_uid_owner[u] = f
        train_uids |= LOCKED_UIDS[f]
    eval_uids = set()
    for f in spec["eval"]:
        _check(f in LOCKED, f"{ds}: eval file tidak locked {f}")
        _check("__train__" not in f and "__synth_train__" not in f,
               f"{ds}: train file masuk eval list {f}")
        overlap = eval_uids & LOCKED_UIDS[f]
        _check(not overlap, f"{ds}: duplicate uid antar eval file {len(overlap)}")
        eval_uids |= LOCKED_UIDS[f]
    leak = train_uids & eval_uids
    _check(not leak, f"{ds}: train∩eval UID tidak kosong ({len(leak)} uid)")
    exp_train, exp_eval = EXPECTED_COUNTS[ds]
    _check(len(train_uids) == exp_train,
           f"{ds}: train uid {len(train_uids)} != {exp_train}")
    _check(len(eval_uids) == exp_eval,
           f"{ds}: eval uid {len(eval_uids)} != {exp_eval}")
    _check(len(spec["eval"]) == EXPECTED_CELLS[ds],
           f"{ds}: eval cells {len(spec['eval'])} != {EXPECTED_CELLS[ds]}")
    PREFLIGHT[ds] = {"canonical_dataset": DS_CANONICAL[ds],
                     "train_files": spec["train"], "eval_files": spec["eval"],
                     "train_rows": len(train_uids), "eval_rows": len(eval_uids),
                     "train_eval_uid_intersection": 0,
                     "train_eval_intersection": sorted(leak)[:5],
                     "expected_cells": EXPECTED_CELLS[ds]}

PREFLIGHT_PATH = RESULTS / "preflight.json"
PREFLIGHT_PATH.write_text(json.dumps({
    "seed": SEED, "datasets": PREFLIGHT, "locked_files": LOCKED,
    "checks": ["exists", "bytes", "sha256==audit.json", "rows", "fully_labeled",
               "uid_unique", "train_eval_disjoint", "cross_dataset_train_disjoint"],
}, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
print(json.dumps({"preflight": "PASS", "datasets": {
    ds: {"train": PREFLIGHT[ds]["train_rows"], "eval": PREFLIGHT[ds]["eval_rows"],
         "cells": PREFLIGHT[ds]["expected_cells"]} for ds in DATASET_ORDER}},
    indent=2))
print("preflight written:", PREFLIGHT_PATH)
"""),
    md("""## 5. RUN_FT loop (12 run, failure-isolated, incrementally manifested)

Urutan: `refusal → routing → decisiongator` × `arm2 → laya → julia → bekko`.
Per run: FT → validasi checkpoint + simpan evidence FT → eval → validasi preds
→ merge (retry sekali bila gagal) → hash output → hapus checkpoint (setelah
eval+merge selesai) → status `complete`. Kegagalan satu run tidak
menghentikan run lain; semua 12 status selalu ditulis ke
`results/manifest.json` dan zip `results/` dibuat di `finally`.
"""),
    code("""RUNS = []
for ds in DATASET_ORDER:
    spec = FT_SETS[ds]
    for model in MODEL_ORDER:
        run_id = f"ft-{model}-{ds}"
        label = f"{model}-ft-{ds}"
        run_dir = RESULTS / run_id
        RUNS.append({
            "run_id": run_id,
            "dataset_key": ds,
            "dataset": DS_CANONICAL[ds],
            "model": model,
            "label": label,
            "seed": SEED,
            "train_files": list(spec["train"]),
            "eval_files": list(spec["eval"]),
            "train_rows": sum(LOCKED[f]["rows"] for f in spec["train"]),
            "eval_rows": sum(LOCKED[f]["rows"] for f in spec["eval"]),
            "expected_cells": len(spec["eval"]),
            "status": "not_run",
            "error": None,
            "commands": {},
            "steps": [],
            "return_codes": {},
            "elapsed_seconds": {},
            "paths": {
                "run_dir": str(run_dir),
                "pred_dir": str(run_dir / "preds"),
                "metrics_dir": str(run_dir / "metrics"),
                "logs_dir": str(run_dir / "logs"),
                "ft_evidence_dir": str(run_dir / "ft_evidence"),
                "checkpoint_out": str(FT_DIR / run_id),
            },
            "checkpoint": {"path": str(FT_DIR / run_id), "weight_file": None,
                           "weight_bytes": None, "weight_sha256": None,
                           "dir_bytes": None, "deleted": False},
            "ft_evidence": {},
            "eval_counts": None,
            "metrics": {"rows": None, "files": {}, "cells": []},
        })

MANIFEST_PATH = RESULTS / "manifest.json"
ZIP_BASE = WORK / "next-laya-fresh-ft-results"
ZIP_PATH = ZIP_BASE.with_suffix(".zip")
ALL_STATUSES = ("complete", "ft_failed", "eval_failed", "merge_failed", "timeout", "not_run")
FT_TIMEOUT = 3600
EVAL_TIMEOUT = 3600
MERGE_TIMEOUT = 1200
WEIGHT_REL = {"arm2": "model.safetensors", "laya": "model.safetensors",
              "julia": "model.safetensors", "bekko": "0_BekkoInference/model.safetensors"}
DEADLINE_ISO = datetime.fromtimestamp(DEADLINE_TS, timezone.utc).isoformat(timespec="seconds")


def manifest_payload():
    return {
        "schema": "next-laya-fresh-ft-manifest/1",
        "kernel": "muhammadyusufsintara/next-laya-fresh-ft",
        "protocol": ["docs/03-fresh-comparison-protocol.md (fine-tune target)",
                     "docs/06-sota-hardening-protocol.md §5/§6"],
        "seed": SEED,
        "seed_allowlist": list(SEED_ALLOWLIST),
        "run_zs": False,
        "run_order": [e["run_id"] for e in RUNS],
        "dataset_order": list(DATASET_ORDER),
        "model_order": list(MODEL_ORDER),
        "layout": "results/ft-<model>-<ds>/{preds,metrics,ft_evidence,logs}; metric model=<model>-ft-<ds>",
        "started_at_utc": START_ISO,
        "deadline_utc": DEADLINE_ISO,
        "status_counts": {s: sum(1 for e in RUNS if e["status"] == s)
                          for s in ALL_STATUSES},
        "runs": RUNS,
    }


def write_manifest():
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_name("manifest.json.tmp")
    tmp.write_text(json.dumps(manifest_payload(), indent=2, ensure_ascii=False) + "\\n",
                   encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)


def set_status(entry, status, error=None, stage=None):
    _check(status in ALL_STATUSES, f"status tidak dikenal: {status}")
    entry["status"] = status
    if error is not None:
        entry["error"] = str(error)
    if stage is not None:
        entry["failed_stage"] = stage if status != "complete" else None
    if status not in ("complete", "not_run"):
        print(f"[FAIL-LOUD] {entry['run_id']}: {status}: {entry.get('error')}", flush=True)
    write_manifest()


def step_timeout(cap):
    remaining = DEADLINE_TS - time.time() - RESERVE_SECONDS
    if remaining <= 0:
        return None
    t = int(min(cap, remaining))
    return t if t > 0 else None


def run_logged(name, cmd, timeout, log_path):
    cmd = [str(x) for x in cmd]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"step": name, "cmd": cmd, "timeout_seconds": int(timeout),
           "returncode": None, "timed_out": False, "elapsed_seconds": None,
           "log": str(log_path)}
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\\n===== {datetime.now(timezone.utc).isoformat(timespec='seconds')} {name} =====\\n")
        lf.write("+ " + " ".join(cmd) + "\\n")
        lf.flush()
        try:
            proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    text=True, start_new_session=True)
            try:
                rec["returncode"] = int(proc.wait(timeout=timeout))
                rec["timed_out"] = False
            except subprocess.TimeoutExpired:
                rec["timed_out"] = True
                rec["returncode"] = 124
                lf.write(f"\\n[TIMEOUT after {timeout}s; killing process group]\\n")
                lf.flush()
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:  # noqa: BLE001
                    proc.kill()
                try:
                    proc.wait(timeout=30)
                except Exception:  # noqa: BLE001
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:  # noqa: BLE001
                        proc.kill()
                    proc.wait()
        except Exception as e:  # noqa: BLE001
            rec["returncode"] = -1
            rec["exception"] = f"{type(e).__name__}: {e}"
            lf.write(f"\\n[EXCEPTION {rec['exception']}]\\n")
            lf.flush()
    rec["elapsed_seconds"] = round(time.time() - t0, 1)
    print(f"[{name}] rc={rec['returncode']} timed_out={rec['timed_out']} "
          f"elapsed={rec['elapsed_seconds']}s timeout={timeout}s", flush=True)
    return rec


def preserve_ft_evidence(ckpt_out, ft_ev_dir):
    ft_ev_dir.mkdir(parents=True, exist_ok=True)
    copied = {}
    for name in ("rank_info_rank0.json", "rank_info_rank1.json", "ft-result.json"):
        src = ckpt_out / name
        if src.exists():
            dst = ft_ev_dir / name
            shutil.copy2(src, dst)
            with open(dst, "rb") as fh:
                os.fsync(fh.fileno())
            copied[name] = {"path": str(dst), "bytes": dst.stat().st_size,
                            "sha256": sha256_file(dst)}
    return copied


def checkpoint_info(ckpt_out, model):
    w = ckpt_out / WEIGHT_REL[model]
    info = {"path": str(ckpt_out), "weight_file": str(w),
            "weight_bytes": None, "weight_sha256": None,
            "dir_bytes": None, "deleted": False}
    if w.exists():
        info["weight_bytes"] = w.stat().st_size
        info["weight_sha256"] = sha256_file(w)
    if ckpt_out.exists():
        info["dir_bytes"] = sum(p.stat().st_size for p in ckpt_out.rglob("*") if p.is_file())
    return info


def validate_rank_info(ri, rank, model):
    if ri.get("rank") != rank or ri.get("local_rank") != rank:
        return f"rank_info_rank{rank}: rank/local_rank salah"
    if ri.get("device_index") != rank:
        return f"rank_info_rank{rank}: device_index={ri.get('device_index')!r} != {rank}"
    if ri.get("world_size") != 2:
        return f"rank_info_rank{rank}: world_size={ri.get('world_size')!r} != 2"
    if ri.get("device_count") != 2:
        return f"rank_info_rank{rank}: device_count={ri.get('device_count')!r} != 2"
    if "T4" not in str(ri.get("device_name", "")):
        return f"rank_info_rank{rank}: device_name={ri.get('device_name')!r}"
    if not (float(ri.get("peak_allocated_mb") or 0) > 0
            and float(ri.get("peak_reserved_mb") or 0) > 0):
        return f"rank_info_rank{rank}: peak memory tidak > 0"
    if ri.get("model") != model:
        return f"rank_info_rank{rank}: model={ri.get('model')!r} != {model}"
    return None


def validate_ft_checkpoint(ckpt_out, model):
    req = {
        "arm2": ["model.safetensors", "rl_agent_config.json",
                 "tokenizer/tokenizer_config.json", "encoder/config.json",
                 "encoder/modeling_nexterabert_v2_hf.py", "ft-result.json",
                 "rank_info_rank0.json", "rank_info_rank1.json"],
        "laya": ["model.safetensors", "rl_agent_config.json",
                 "tokenizer/tokenizer_config.json", "encoder/config.json",
                 "ft-result.json", "rank_info_rank0.json", "rank_info_rank1.json"],
        "julia": ["model.safetensors", "tokenizer/tokenizer_config.json",
                  "julia/data.py", "ft-result.json",
                  "rank_info_rank0.json", "rank_info_rank1.json"],
        "bekko": ["0_BekkoInference/model.safetensors",
                  "0_BekkoInference/inference_config.json",
                  "0_BekkoInference/tokenizer/tokenizer_config.json",
                  "inference_v0.py", "ft-result.json",
                  "rank_info_rank0.json", "rank_info_rank1.json"],
    }[model]
    missing = [f for f in req if not (ckpt_out / f).exists()]
    if missing:
        return f"checkpoint {model} tidak lengkap: {missing}"
    try:
        res = json.loads((ckpt_out / "ft-result.json").read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return f"ft-result.json tidak terbaca: {e}"
    if res.get("seed") != SEED:
        return f"ft-result seed {res.get('seed')!r} != {SEED}"
    for rank in (0, 1):
        p = ckpt_out / f"rank_info_rank{rank}.json"
        try:
            ri = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            return f"{p.name} rusak: {e}"
        err = validate_rank_info(ri, rank, model)
        if err:
            return f"FT {err}"
    return None


REQUIRED_PRED_FIELDS = ("uid", "dataset", "split", "task", "qtype", "k",
                        "label_index", "target", "probs", "truncated", "skipped",
                        "skip_reason", "error")


def validate_eval_outputs(pred_dir, eval_files, eval_rows, model):
    expected = set()
    for f in eval_files:
        expected |= LOCKED_UIDS[f]
    if len(expected) != eval_rows:
        return False, f"expected uid {len(expected)} != eval_rows {eval_rows}", None
    for name in ("pred_rank0.jsonl", "pred_rank1.jsonl",
                 "rank_info_rank0.json", "rank_info_rank1.json"):
        if not (pred_dir / name).exists():
            return False, f"missing {name}", None
    seen = set()
    counts = {"scored": 0, "skipped": 0, "errors": 0, "truncated": 0}
    per_rank = {}
    for rank in (0, 1):
        p = pred_dir / f"pred_rank{rank}.jsonl"
        if p.stat().st_size == 0:
            return False, f"{p.name} kosong", None
        n = 0
        with open(p, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception as e:  # noqa: BLE001
                    return False, f"{p.name}:{ln} json rusak: {e}", None
                uid = rec.get("uid")
                if not uid:
                    return False, f"{p.name}:{ln} tanpa uid", None
                if uid in seen:
                    return False, f"uid duplikat {uid}", None
                missing = [k for k in REQUIRED_PRED_FIELDS if k not in rec]
                if missing:
                    return False, f"{p.name}:{ln} field hilang {missing}", None
                seen.add(uid)
                n += 1
                if rec.get("skipped"):
                    counts["skipped"] += 1
                elif rec.get("error"):
                    counts["errors"] += 1
                else:
                    probs = rec.get("probs")
                    if not isinstance(probs, list) or len(probs) != rec.get("k") or not all(
                            isinstance(x, (int, float)) for x in probs):
                        return False, f"{p.name}:{ln} probs tidak valid", None
                    counts["scored"] += 1
                if rec.get("truncated"):
                    counts["truncated"] += 1
        per_rank[str(rank)] = n
        try:
            ri = json.loads((pred_dir / f"rank_info_rank{rank}.json").read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            return False, f"rank_info_rank{rank}.json rusak: {e}", None
        err = validate_rank_info(ri, rank, model)
        if err:
            return False, f"eval {err}", None
    missing_uid = expected - seen
    extra_uid = seen - expected
    if missing_uid or extra_uid:
        return False, (f"eval uid mismatch: missing={len(missing_uid)} "
                       f"extra={len(extra_uid)}"), None
    if len(seen) != eval_rows:
        return False, f"eval uid total {len(seen)} != {eval_rows}", None
    return True, None, {"rows": len(seen), "per_rank_rows": per_rank,
                        "counts": counts}


def validate_merge_outputs(metr_dir, label, expected_cells):
    csv_p = metr_dir / "metrics.csv"
    js_p = metr_dir / "metrics.json"
    if not csv_p.exists() or not js_p.exists():
        return "metrics.csv/json tidak ditemukan"
    try:
        obj = json.loads(js_p.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        return f"metrics.json rusak: {e}"
    rows = obj.get("rows", [])
    if len(rows) != expected_cells:
        return f"metrics rows {len(rows)} != {expected_cells} cell"
    if obj.get("temperature_secondary"):
        return "unexpected temperature secondary rows"
    for r in rows:
        if r.get("model") != label or r.get("mode") != "ft":
            return f"metrics model/mode salah: {r.get('model')}/{r.get('mode')}"
        if r.get("n_unlabeled_excluded") != 0:
            return f"n_unlabeled_excluded={r.get('n_unlabeled_excluded')} != 0"
    return None


def output_hashes(pred_dir, metr_dir):
    files = [pred_dir / "pred_rank0.jsonl", pred_dir / "pred_rank1.jsonl",
             pred_dir / "rank_info_rank0.json", pred_dir / "rank_info_rank1.json",
             metr_dir / "metrics.csv", metr_dir / "metrics.json"]
    return {str(p.relative_to(RESULTS)): sha256_file(p) for p in files}


write_manifest()

if not RUN_FT or RUN_ZS:
    raise RuntimeError("guard gagal: kernel ini harus RUN_FT=True dan RUN_ZS=False")

try:
    for entry in RUNS:
        ds = entry["dataset_key"]
        model = entry["model"]
        spec = FT_SETS[ds]
        run_dir = RESULTS / entry["run_id"]
        pred_dir = run_dir / "preds"
        metr_dir = run_dir / "metrics"
        log_dir = run_dir / "logs"
        ft_ev_dir = run_dir / "ft_evidence"
        ckpt_out = FT_DIR / entry["run_id"]
        stage = "ft"
        try:
            entry["started_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            if DEADLINE_TS - time.time() - RESERVE_SECONDS <= 0:
                set_status(entry, "not_run",
                           "internal 10h deadline reached before run launch", stage="launch")
                continue
            # clean stale per-run dirs so partial outputs cannot be merged
            for p in (ckpt_out, run_dir):
                if p.exists():
                    shutil.rmtree(p)
            for p in (pred_dir, metr_dir, log_dir, ft_ev_dir):
                p.mkdir(parents=True, exist_ok=True)

            cmd_ft = ["torchrun", "--standalone", "--nproc_per_node=2", str(SCRIPT), "ft",
                      "--model", model, "--checkpoint", CKPT[model],
                      "--manifests", str(MANIFESTS), "--out", str(ckpt_out),
                      "--files", *spec["train"], "--seed", str(SEED)]
            cmd_eval = ["torchrun", "--standalone", "--nproc_per_node=2", str(SCRIPT), "eval",
                        "--model", model, "--checkpoint", str(ckpt_out),
                        "--manifests", str(MANIFESTS), "--out", str(pred_dir),
                        "--batch", "16", "--files", *spec["eval"]]
            cmd_merge = [sys.executable, str(SCRIPT), "merge",
                         "--manifests", str(MANIFESTS), "--pred-dir", str(pred_dir),
                         "--model", entry["label"], "--mode", "ft",
                         "--out", str(metr_dir), "--files", *spec["eval"]]
            entry["commands"] = {"ft": cmd_ft, "eval": cmd_eval, "merge": cmd_merge}
            write_manifest()

            # ---- FT ----
            tmo = step_timeout(FT_TIMEOUT)
            if tmo is None:
                set_status(entry, "not_run", "deadline reached before FT", stage="ft")
                continue
            ft_rec = run_logged("ft", cmd_ft, tmo, log_dir / "ft.log")
            entry["steps"].append(ft_rec)
            entry["return_codes"]["ft"] = ft_rec["returncode"]
            entry["elapsed_seconds"]["ft"] = ft_rec["elapsed_seconds"]
            if ckpt_out.exists():
                entry["ft_evidence"] = preserve_ft_evidence(ckpt_out, ft_ev_dir)
                entry["checkpoint"] = checkpoint_info(ckpt_out, model)
            write_manifest()
            if ft_rec["timed_out"]:
                set_status(entry, "timeout", f"FT timeout after {tmo}s", stage="ft")
                continue
            if ft_rec["returncode"] != 0:
                set_status(entry, "ft_failed", f"FT rc={ft_rec['returncode']}", stage="ft")
                continue
            ckpt_err = validate_ft_checkpoint(ckpt_out, model)
            if ckpt_err:
                set_status(entry, "ft_failed", ckpt_err, stage="ft")
                continue
            if not entry["ft_evidence"]:
                entry["ft_evidence"] = preserve_ft_evidence(ckpt_out, ft_ev_dir)
            if entry["checkpoint"].get("weight_sha256") is None:
                entry["checkpoint"] = checkpoint_info(ckpt_out, model)
            write_manifest()

            # ---- EVAL of epoch-2 saved checkpoint ----
            stage = "eval"
            tmo = step_timeout(EVAL_TIMEOUT)
            if tmo is None:
                set_status(entry, "timeout", "deadline reached before eval", stage="eval")
                continue
            eval_rec = run_logged("eval", cmd_eval, tmo, log_dir / "eval.log")
            entry["steps"].append(eval_rec)
            entry["return_codes"]["eval"] = eval_rec["returncode"]
            entry["elapsed_seconds"]["eval"] = eval_rec["elapsed_seconds"]
            write_manifest()
            if eval_rec["timed_out"]:
                set_status(entry, "timeout", f"eval timeout after {tmo}s", stage="eval")
                continue
            if eval_rec["returncode"] != 0:
                set_status(entry, "eval_failed", f"eval rc={eval_rec['returncode']}", stage="eval")
                continue
            ev_ok, ev_err, ev_detail = validate_eval_outputs(
                pred_dir, spec["eval"], entry["eval_rows"], model)
            if not ev_ok:
                set_status(entry, "eval_failed", ev_err, stage="eval")
                continue
            entry["eval_counts"] = ev_detail
            write_manifest()

            # ---- MERGE (pure CPU, retry once on failure) ----
            stage = "merge"
            merge_valid = False
            merge_err = None
            for attempt in (1, 2):
                tmo = step_timeout(MERGE_TIMEOUT)
                if tmo is None:
                    merge_err = "deadline reached before merge"
                    break
                step_name = "merge" if attempt == 1 else "merge_retry"
                mrec = run_logged(step_name, cmd_merge, tmo, log_dir / "merge.log")
                entry["steps"].append(mrec)
                entry["return_codes"][f"merge_attempt{attempt}"] = mrec["returncode"]
                entry["elapsed_seconds"][f"merge_attempt{attempt}"] = mrec["elapsed_seconds"]
                write_manifest()
                if mrec["timed_out"]:
                    merge_err = f"merge timeout after {tmo}s"
                    if attempt == 1 and step_timeout(MERGE_TIMEOUT) is None:
                        break
                    continue
                if mrec["returncode"] == 0:
                    verr = validate_merge_outputs(metr_dir, entry["label"],
                                                  entry["expected_cells"])
                    if verr is None:
                        merge_valid = True
                        break
                    merge_err = f"merge validation: {verr}"
                else:
                    merge_err = f"merge rc={mrec['returncode']}"
            if not merge_valid:
                st = "timeout" if (merge_err and "timeout" in merge_err) else "merge_failed"
                set_status(entry, st, merge_err or "merge failed", stage="merge")
                continue

            # ---- record hashes + discard checkpoint only after eval+merge ----
            js_obj = json.loads((metr_dir / "metrics.json").read_text(encoding="utf-8"))
            entry["metrics"] = {
                "rows": len(js_obj.get("rows", [])),
                "files": {
                    "metrics.csv": {"path": str(metr_dir / "metrics.csv"),
                                    "sha256": sha256_file(metr_dir / "metrics.csv")},
                    "metrics.json": {"path": str(metr_dir / "metrics.json"),
                                     "sha256": sha256_file(metr_dir / "metrics.json")},
                },
                "cells": [{"dataset": r.get("dataset"), "split": r.get("split"),
                           "task": r.get("task"), "n_rows": r.get("n_rows"),
                           "n_labeled": r.get("n_labeled"), "n_scored": r.get("n_scored"),
                           "n_skipped": r.get("n_skipped"), "n_errors": r.get("n_errors"),
                           "n_truncated": r.get("n_truncated"),
                           "accuracy": r.get("accuracy")} for r in js_obj.get("rows", [])],
            }
            before = output_hashes(pred_dir, metr_dir)
            for p in (pred_dir / "pred_rank0.jsonl", pred_dir / "pred_rank1.jsonl",
                      pred_dir / "rank_info_rank0.json", pred_dir / "rank_info_rank1.json",
                      metr_dir / "metrics.csv", metr_dir / "metrics.json"):
                with open(p, "rb") as fh:
                    os.fsync(fh.fileno())
            shutil.rmtree(ckpt_out)
            after = output_hashes(pred_dir, metr_dir)
            if before != after:
                set_status(entry, "merge_failed",
                           "eval/metrics hashes berubah setelah checkpoint deletion",
                           stage="cleanup")
                continue
            entry["checkpoint"]["deleted"] = True
            entry["checkpoint"]["deleted_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            entry["metrics"]["output_sha256_before_checkpoint_delete"] = before
            entry["metrics"]["output_sha256_after_checkpoint_delete"] = after
            entry["finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            set_status(entry, "complete")
        except Exception as e:  # noqa: BLE001
            entry["error"] = f"internal_error stage={stage}: {type(e).__name__}: {e}"
            entry["traceback"] = traceback.format_exc()
            st = {"ft": "ft_failed", "eval": "eval_failed", "merge": "merge_failed"}.get(stage, "ft_failed")
            try:
                set_status(entry, st, entry["error"], stage=stage)
            except Exception:  # noqa: BLE001
                write_manifest()
            print(f"[ERROR] {entry['run_id']}: {entry['error']}", flush=True)
finally:
    write_manifest()
    print("=== RUN_FT 12-run status ===", flush=True)
    for e in RUNS:
        print(f"{e['run_id']}: {e['status']} label={e['label']} seed={e['seed']} "
              f"error={e.get('error')}", flush=True)
    print(json.dumps({s: sum(1 for e in RUNS if e["status"] == s)
                      for s in ALL_STATUSES}, ensure_ascii=False), flush=True)
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    shutil.make_archive(str(ZIP_BASE), "zip", root_dir=str(WORK), base_dir="results")
    with zipfile.ZipFile(ZIP_PATH) as z:
        names = z.namelist()
        bad = [n for n in names if not (n == "results/" or n.startswith("results/"))]
        if bad:
            raise RuntimeError(f"zip berisi entry di luar results/: {bad[:5]}")
    print("zip:", ZIP_PATH, ZIP_PATH.stat().st_size, "bytes; entries:",
          len(names), "semua di bawah results/", flush=True)
"""),
]


def main():
    nb = {"cells": CELLS,
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
