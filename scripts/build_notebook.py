#!/usr/bin/env python3
"""Generate notebooks/03-fresh-compare.ipynb (Kaggle 2xT4 fresh sweep).

The notebook expects a private Kaggle dataset (slug next-laya-fresh-compare)
containing: fresh_compare.py, manifests/*.jsonl, manifests/audit.json,
arm2_model/ (arm 2 checkpoint). Upstream checkpoints are downloaded in the
notebook at pinned revisions from docs/03.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "03-fresh-compare.ipynb"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": src.splitlines(keepends=True)}


CELLS = [
    md("""# Next-Laya 03 — fresh comparison (arm 2 vs Laya vs Julia-1 vs Bekko-68M)

Protokol terkunci: `docs/03-fresh-comparison-protocol.md`. Arena fresh selain
DecisionBank; probabilitas raw; metrik per dataset/task/split, tanpa pooling.

- `arm2-transfer`: checkpoint lokal arm 2 (DecisionBank-FT) — transfer, bukan zero-shot.
- `laya-zs` / `julia-zs` / `bekko-zs`: checkpoint upstream terpin — zero-shot.
- Sel `ft` (guard `RUN_FT`) adalah fine-tune target per dataset — terpisah, bukan zero-shot.

Gate: semua eval/FT lewat `torchrun --nproc_per_node=2`; <2 GPU = gagal loud.
"""),
    code("""import json, os, shutil, subprocess, sys
from pathlib import Path

RUN_ZS = True
RUN_FT = False   # set True hanya untuk run FT yang disengaja (kuota terpisah)
SEED = 20261224

WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
import zipfile
# Locate the private input dataset: <base>/fresh_compare.py + manifests/ + arm2_model/
SCRIPT = MANIFESTS = ARM2 = None
INP = Path("/kaggle/input")
hits = sorted(INP.glob("*/fresh_compare.py")) if INP.exists() else []
print("diag /kaggle/input:", list(INP.iterdir()) if INP.exists() else "missing")
for hit in hits:
    base = hit.parent
    if not (base / "manifests").exists() and (base / "manifests.zip").exists():
        with zipfile.ZipFile(base / "manifests.zip") as z:
            z.extractall(WORK / "unpacked")
        (WORK / "unpacked" / "manifests").mkdir(parents=True, exist_ok=True)
    if not (base / "arm2_model").exists() and (base / "arm2_model.zip").exists():
        with zipfile.ZipFile(base / "arm2_model.zip") as z:
            z.extractall(WORK / "unpacked")
    mdir = base / "manifests"
    if not mdir.exists() and (WORK / "unpacked" / "manifests").exists():
        mdir = WORK / "unpacked" / "manifests"
    adir = base / "arm2_model"
    if not adir.exists() and (WORK / "unpacked" / "arm2_model").exists():
        adir = WORK / "unpacked" / "arm2_model"
    print("candidate", base, "manifests:", mdir.exists(), "arm2:", (adir / "model.safetensors").exists())
    if mdir.exists() and (adir / "model.safetensors").exists():
        SCRIPT, MANIFESTS, ARM2 = hit, mdir, adir
        break
if SCRIPT is None:
    # local fallback for smoke tests outside Kaggle (repo layout)
    for repo in [Path.cwd(), Path.cwd().parent, Path("/home/yusuf/dev/2026/next-laya")]:
        s = repo / "scripts" / "fresh_compare.py"
        if s.exists() and (repo / "data" / "manifests").exists():
            SCRIPT, MANIFESTS = s, repo / "data" / "manifests"
            ARM2 = repo / "results" / "arm2-decisionbank-nextera-full" / "model"
            break
if SCRIPT is None:
    raise RuntimeError("input dataset tidak ditemukan; diag /kaggle/input di atas")
print("SCRIPT:", SCRIPT, SCRIPT.exists())
print("MANIFESTS:", MANIFESTS, MANIFESTS.exists(), len(list(MANIFESTS.glob('*.jsonl'))) if MANIFESTS.exists() else 0)
print("ARM2:", ARM2, (ARM2 / 'model.safetensors').exists())
if not MANIFESTS.exists() or not (ARM2 / "model.safetensors").exists():
    raise RuntimeError("dataset input tidak lengkap: manifests/ atau arm2_model/ hilang")
shutil.copy2(SCRIPT, WORK / "fresh_compare.py")
SCRIPT = WORK / "fresh_compare.py"
RESULTS = WORK / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
"""),
    md("""## 1. Paket + gate GPU"""),
    code("""def run(cmd, **kw):
    print("+", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"command gagal rc={r.returncode}: {' '.join(cmd)}")
    return r

run([sys.executable, "-m", "pip", "install", "-q",
     "laya", "sentence-transformers", "transformers>=5", "safetensors",
     "huggingface_hub", "pyarrow", "tqdm"])

import torch, transformers
import laya
print("torch", torch.__version__, "| transformers", transformers.__version__, "| laya", getattr(laya, "__version__", "?"))
print("cuda devices:", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
if torch.cuda.device_count() < 2:
    raise RuntimeError("butuh 2 GPU (Kaggle T4 x2); terdeteksi %d" % torch.cuda.device_count())
"""),
    md("""## 2. Unduh checkpoint upstream terpin"""),
    code("""from huggingface_hub import snapshot_download

MODELS = WORK / "models"
MODELS.mkdir(parents=True, exist_ok=True)
PINNED = {
    "laya": ("convaiinnovations/laya-multilingual", "d271d5625fc09acfb6e28398584275fdbec9134f", None),
    "julia": ("SupersonicLabs/Julia-1", "9c4e0c5870f7841fb74a23033eab723b3fea7bd7",
              ["assets/*", "metrics/*", "onnx_browser/*"]),
    "bekko": ("hotchpotch/bekko-system-one-v0-68m", "ab7685f23e5edbc1acb12ced4f2c4e12591efa69",
              ["onnx_browser/*"]),
}
CKPT = {"arm2": str(ARM2)}
for label, (repo, rev, ignore) in PINNED.items():
    dest = MODELS / label
    if not (dest / "model.safetensors").exists() and not (dest / "0_BekkoInference" / "model.safetensors").exists():
        snapshot_download(repo, revision=rev, local_dir=str(dest),
                          ignore_patterns=ignore or [])
    CKPT[label] = str(dest)
    print(label, "->", dest, "exists:", dest.exists())

required = {
    "arm2": ["model.safetensors", "rl_agent_config.json", "tokenizer/tokenizer_config.json", "encoder/config.json"],
    "laya": ["model.safetensors", "rl_agent_config.json", "tokenizer/tokenizer_config.json", "encoder/config.json"],
    "julia": ["model.safetensors", "julia_config.json", "tokenizer/tokenizer_config.json", "encoder/config.json", "julia/data.py"],
    "bekko": ["inference_v0.py", "0_BekkoInference/model.safetensors", "0_BekkoInference/inference_config.json", "0_BekkoInference/tokenizer/tokenizer_config.json"],
}
for label, files in required.items():
    missing = [f for f in files if not (Path(CKPT[label]) / f).exists()]
    if missing:
        raise RuntimeError(f"checkpoint {label} tidak lengkap, hilang: {missing}")
print("semua checkpoint terpin lengkap")
"""),
    md("""## 3. Dry-adapters + metrics self-test (tanpa GPU)"""),
    code("""run([sys.executable, str(SCRIPT), "metrics-selftest"])
run([sys.executable, str(SCRIPT), "dry-adapters", "--manifests", str(MANIFESTS)])
"""),
    md("""## 4. Sweep zero-shot / transfer (semua manifest, semua split)"""),
    code("""ARMS = [
    # (model_key, label, mode, temperature_config?)
    ("arm2", "arm2-transfer", "transfer", str(ARM2 / "rl_agent_config.json")),
    ("laya", "laya-zs", "zs", None),
    ("julia", "julia-zs", "zs", None),
    ("bekko", "bekko-zs", "zs", None),
]

if RUN_ZS:
    for model_key, label, mode, temp_cfg in ARMS:
        pred_dir = RESULTS / f"zs-{label}" / "preds"
        metr_dir = RESULTS / f"zs-{label}" / "metrics"
        run(["torchrun", "--standalone", "--nproc_per_node=2", str(SCRIPT), "eval",
             "--model", model_key, "--checkpoint", CKPT[model_key],
             "--manifests", str(MANIFESTS), "--out", str(pred_dir), "--batch", "16"])
        cmd = [sys.executable, str(SCRIPT), "merge",
               "--manifests", str(MANIFESTS), "--pred-dir", str(pred_dir),
               "--model", label, "--mode", mode, "--out", str(metr_dir)]
        if temp_cfg:
            cmd += ["--temperature-config", temp_cfg]
        run(cmd)
    print("zero-shot/transfer sweep selesai")
else:
    print("RUN_ZS=False, sweep dilewati")
"""),
    md("""## 5. Fine-tune target per dataset (guard `RUN_FT`, kuota terpisah)

Per dataset latih × per model (12 run). Eval hanya pada split test yang
terkunci di protokol; checkpoint epoch terakhir, tanpa seleksi test.
"""),
    code("""FT_SETS = {
    "decisiongator": {
        "train": ["decisiongator__train__yes_no.jsonl", "decisiongator__train__choices.jsonl"],
        "eval": ["decisiongator__test__yes_no.jsonl", "decisiongator__test__choices.jsonl",
                 "decisiongator__validation__yes_no.jsonl", "decisiongator__validation__choices.jsonl"],
    },
    "routing": {
        "train": ["tamarillo_routing__train__routing.jsonl"],
        "eval": ["tamarillo_routing__phi4_ood_test__routing.jsonl", "tamarillo_routing__val__routing.jsonl"],
    },
    "refusal": {
        "train": ["tamarillo_refusal__synth_train__refusal.jsonl"],
        "eval": ["tamarillo_refusal__synth_stress_test__refusal.jsonl",
                 "tamarillo_refusal__phi4_disclaimer_stress__refusal.jsonl",
                 "tamarillo_refusal__synth_val__refusal.jsonl"],
    },
}

if RUN_FT:
    for model_key in ["arm2", "laya", "julia", "bekko"]:
        for ds, spec in FT_SETS.items():
            label = f"{model_key}-ft-{ds}"
            ckpt_out = WORK / "ft" / label
            run(["torchrun", "--standalone", "--nproc_per_node=2", str(SCRIPT), "ft",
                 "--model", model_key, "--checkpoint", CKPT[model_key],
                 "--manifests", str(MANIFESTS), "--out", str(ckpt_out),
                 "--files", *spec["train"]])
            pred_dir = RESULTS / f"ft-{label}" / "preds"
            metr_dir = RESULTS / f"ft-{label}" / "metrics"
            run(["torchrun", "--standalone", "--nproc_per_node=2", str(SCRIPT), "eval",
                 "--model", model_key, "--checkpoint", str(ckpt_out),
                 "--manifests", str(MANIFESTS), "--out", str(pred_dir),
                 "--batch", "16", "--files", *spec["eval"]])
            run([sys.executable, str(SCRIPT), "merge",
                 "--manifests", str(MANIFESTS), "--pred-dir", str(pred_dir),
                 "--model", label, "--mode", "ft",
                 "--out", str(metr_dir), "--files", *spec["eval"]])
    print("target-FT selesai")
else:
    print("RUN_FT=False, FT dilewati (sesuai protokol: kuota terpisah)")
"""),
    md("""## 6. Zip hasil (metrik + prediksi + bukti rank; tanpa bobot unduhan)"""),
    code("""zip_base = WORK / "next-laya-fresh-results"
if zip_base.with_suffix(".zip").exists():
    zip_base.with_suffix(".zip").unlink()
shutil.make_archive(str(zip_base), "zip", root_dir=WORK, base_dir="results")
print("zip:", zip_base.with_suffix(".zip"), (zip_base.with_suffix(".zip").stat().st_size // (1024*1024)), "MB")
for p in sorted(RESULTS.glob("*/metrics/metrics.csv")):
    print(p)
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
