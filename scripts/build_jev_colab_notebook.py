#!/usr/bin/env python3
"""Generate notebooks/07-jev-decision-index-colab.ipynb deterministically.

The notebook is the self-contained Google Colab (T4) runner for the exploratory
external Decision Index evaluation of keinan21/next-laya.  It embeds
``scripts/jev_next_laya_engine.py`` as base64 plus its SHA-256 literal, pins the
Decision Index kit commit and model revision, and writes the notebook JSON
without timestamps or runtime values from the build host.

Protocol: docs/06-sota-hardening-protocol.md §9 (pre-run exploratory amendment).
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "scripts" / "jev_next_laya_engine.py"
OUT = ROOT / "notebooks" / "07-jev-decision-index-colab.ipynb"


def md(src):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def b64_literal(data: bytes, width: int = 100) -> str:
    text = base64.b64encode(data).decode("ascii")
    chunks = [text[i : i + width] for i in range(0, len(text), width)]
    return "(\n" + "\n".join(f'    "{chunk}"' for chunk in chunks) + "\n)"


ADAPTER_BYTES = ADAPTER.read_bytes()
ADAPTER_SHA = hashlib.sha256(ADAPTER_BYTES).hexdigest()
ADAPTER_B64_LITERAL = b64_literal(ADAPTER_BYTES)

CELLS = [
    md("""# 07 — Next-Laya × Decision Index (evaluasi eksternal eksploratif, Colab T4)

Notebook mandiri untuk menjalankan adapter `NextLayaEngine` pada **public suite
Decision Index edisi 0.3** di Google Colab T4. Protokol pra-run:
`docs/06-sota-hardening-protocol.md` §9; spesifikasi adapter:
`scripts/jev_next_laya_engine.py` (disematkan di notebook ini sebagai base64 +
SHA-256).

**Batas dan rezim (dibaca sebelum menjalankan):**

- Evaluasi ini **eksploratif/eksternal**, bukan run konfirmatori tambahan §6,
  memakai kuota Google Colab pengguna (bukan kuota Kaggle proyek), tidak
  menunda atau mengubah endpoint §4–§5, dan hasilnya tidak boleh memengaruhi
  klaim §4–§5.
- Model tidak dilatih pada Decision Index; rezimnya DecisionBank-FT/transfer.
  Tidak ada temperature fitting, prompt tuning, pemfilteran opsi, pengubahan
  urutan opsi, atau pemotongan teks. Probabilitas adalah softmax logit raw
  pada suhu 1,0.
- Request yang tidak muat tanpa pemotongan direkam `unsupported` (final,
  dihitung salah oleh coverage kit); jangan di-retry dengan pemendekan.
- **Tidak ada unggahan hasil, pengiriman ke papan peringkat, atau suite
  privat.** Public index yang dihitung kit **bukan Full score**; bagian privat
  hanya dijalankan maintainer dan tidak dijalankan di sini.
- Tidak ada hasil yang dikarang: semua laporan dibaca dari artefak nyata di
  `/content`. Run yang tidak lengkap dilaporkan **parsial**; `scores.json.complete`
  adalah satu-satunya otoritas kelengkapan.
- Latensi Colab T4 tidak sebanding dengan gate latensi RTX PRO 6000; jangan
  dipakai untuk klaim latensi.

**Urutan bagian (11 area):**

1. Pendahuluan dan batas eksekusi (sel ini)
2. Preflight CUDA, disk, RAM, dan versi
3. Instalasi kit Decision Index terpin + `laya==0.7.0`
4. Autentikasi Hugging Face + penerimaan manual ketentuan HLE
5. Penulisan adapter dari sumber tersemat + verifikasi SHA-256
6. Unduh snapshot model terpin + verifikasi bobot/config/tokenizer
7. Uji asap sintetis (3 baris; 2 `ok` + 1 `unsupported` overlong) + `validate`
8. Rebuild/import suite 0.3 + verifikasi ketat hash
9. Sampel-100, run 20 baris pertama, skor sampel opsional
10. Pipeline penuh publik 0.3 dengan backup daemon, resume, restore, log, catatan,
    dan pelaporan skor
11. Pemuatan artefak ke tarball untuk dikembalikan

Semua sel dijalankan berurutan dari atas. Beberapa sel meminta konfirmasi
manual (ketentuan HLE, tinjauan kode remote encoder) dan tidak boleh dilewati.
"""),
    md("""## 2. Preflight CUDA, disk, RAM, dan versi

Target: GPU CUDA (Colab T4), ruang kosong `/content` minimal 40 GB, RAM minimal
12 GB. Semua versi dicatat sebelum perubahan paket. `HF_HUB_DISABLE_XET=1`
disetel untuk seluruh sesi.
"""),
    code("""%env HF_HUB_DISABLE_XET=1
import base64
import collections
import gzip
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/content")
KIT_URL = "https://github.com/apolinario/decision-index.git"
KIT_COMMIT = "25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"
KIT_DIR = ROOT / "decision-index"
MODEL_REPO = "keinan21/next-laya"
MODEL_REVISION = "11c55a83a8f7c8552911e27071a0be7d75eac527"
MODEL_DIR = ROOT / "models" / "next-laya"
WEIGHTS_SHA256 = "85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f"
WEIGHTS_BYTES = 287471824
ENCODER_REPO = "RikkaBotan/NexteraBERTv2-base"
ENCODER_REVISION = "4c7e93dfc8480cfd9e1d91e8070866242ea0da9c"
LAYA_VERSION = "0.7.0"
SUITE_EDITION = "0.3"
SUITE_DIR = ROOT / "suite-0.3"
WORK_DIR = ROOT / "work"
RUNS_DIR = ROOT / "runs"
LOG_DIR = ROOT / "logs"
BACKUP_ROOT = ROOT / "backup"
for _p in (ROOT / "models", RUNS_DIR, LOG_DIR, BACKUP_ROOT):
    _p.mkdir(parents=True, exist_ok=True)

for _p in (str(ROOT), str(KIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
ENV = os.environ.copy()
_old_pp = ENV.get("PYTHONPATH", "")
ENV["PYTHONPATH"] = f"{ROOT}:{KIT_DIR}" + (f":{_old_pp}" if _old_pp else "")
ENV["HF_HUB_DISABLE_XET"] = "1"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package_version(name):
    try:
        return str(importlib_metadata.version(name))
    except Exception:
        return None


def run_cmd(cmd, check=True, env=None, cwd=None):
    cmd = [str(x) for x in cmd]
    print("+", " ".join(cmd), flush=True)
    result = subprocess.run(cmd, text=True, env=env or ENV, cwd=str(cwd or ROOT))
    if check and result.returncode != 0:
        raise RuntimeError(f"command gagal rc={result.returncode}: {' '.join(cmd)}")
    return result


def load_jsonl(path):
    rows = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


print("UTC:", datetime.now(timezone.utc).isoformat(timespec="seconds"))
print("python:", sys.version.replace("\\n", " "))
print("executable:", sys.executable)
run_cmd(["nvidia-smi"], check=False)
try:
    import torch
except Exception as exc:
    raise RuntimeError("torch tidak dapat diimpor di runtime ini") from exc
if not torch.cuda.is_available():
    raise RuntimeError("CUDA tidak tersedia; notebook ini butuh GPU CUDA (Colab T4)")
GPU_COUNT = int(torch.cuda.device_count())
GPU_NAME = str(torch.cuda.get_device_name(0))
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| gpu_count:", GPU_COUNT, "| gpu:", GPU_NAME)
if "T4" not in GPU_NAME:
    print("PERINGATAN: GPU bukan T4; latensi tetap tidak dipakai untuk klaim gate RTX PRO 6000.")
_disk = shutil.disk_usage(str(ROOT))
_free_gb = _disk.free / 1e9
_total_ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"disk /content: free={_free_gb:.1f} GB total={_disk.total / 1e9:.1f} GB")
print(f"RAM: {_total_ram_gb:.1f} GB")
if _free_gb < 40.0:
    raise RuntimeError(f"ruang kosong /content {_free_gb:.1f} GB < 40 GB")
if _total_ram_gb < 12.0:
    raise RuntimeError(f"RAM {_total_ram_gb:.1f} GB < 12 GB")
run_cmd(["df", "-h", "/content"], check=False)
run_cmd(["free", "-h"], check=False)

TRACKED_PACKAGES = ("torch", "transformers", "safetensors", "huggingface_hub", "numpy", "laya", "decision-index")
BEFORE_VERSIONS = {name: package_version(name) for name in TRACKED_PACKAGES}
print("versi sebelum instalasi kit:", json.dumps(BEFORE_VERSIONS, ensure_ascii=False, sort_keys=True))
"""),
    md("""## 3. Instalasi kit Decision Index terpin + `laya==0.7.0`

Kit di-checkout tepat pada commit `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d`
dan dipasang editable dengan ekstra `[transformers,rebuild]`; `laya` dipin ke
`0.7.0`. Versi `torch` sebelum/sesudah dicek agar tidak berubah diam-diam;
semua versi dicatat untuk `environment.json` dan laporan.
"""),
    code("""if not (KIT_DIR / ".git").exists():
    if KIT_DIR.exists():
        raise RuntimeError(f"{KIT_DIR} ada tetapi bukan checkout git; hapus/bersihkan manual")
    run_cmd(["git", "clone", "-q", KIT_URL, str(KIT_DIR)])
run_cmd(["git", "-C", str(KIT_DIR), "fetch", "-q", "origin", KIT_COMMIT], check=False)
run_cmd(["git", "-C", str(KIT_DIR), "checkout", "-q", KIT_COMMIT])
_head = subprocess.check_output(["git", "-C", str(KIT_DIR), "rev-parse", "HEAD"], text=True).strip()
if _head != KIT_COMMIT:
    raise RuntimeError(f"kit HEAD {_head} != pin {KIT_COMMIT}")
KIT_HEAD = _head
print("kit HEAD:", KIT_HEAD)

_before_pip = {name: package_version(name) for name in TRACKED_PACKAGES}
run_cmd([sys.executable, "-m", "pip", "install", "-q", "-e", f"{KIT_DIR}[transformers,rebuild]"])
run_cmd([sys.executable, "-m", "pip", "install", "-q", f"laya=={LAYA_VERSION}"])
_after_pip = {name: package_version(name) for name in TRACKED_PACKAGES}
print("versi sesudah instalasi kit:", json.dumps(_after_pip, ensure_ascii=False, sort_keys=True))
if _before_pip.get("torch") != _after_pip.get("torch"):
    raise RuntimeError(
        f"torch berubah {_before_pip.get('torch')!r} -> {_after_pip.get('torch')!r}; "
        "restart runtime lalu jalankan ulang notebook agar versi tercatat jujur"
    )

import laya
import decision_index

_laya_version = getattr(laya, "__version__", None) or package_version("laya")
if _laya_version != LAYA_VERSION:
    raise RuntimeError(f"laya=={LAYA_VERSION} dibutuhkan, terpasang {_laya_version!r}")
_kit_file = Path(decision_index.__file__).resolve()
if not _kit_file.is_relative_to(KIT_DIR.resolve()):
    raise RuntimeError(f"decision_index diimpor dari {_kit_file}, bukan dari {KIT_DIR}")
INSTALL_INFO = {
    "kit_head": KIT_HEAD,
    "kit_dir": str(KIT_DIR),
    "decision_index_file": str(_kit_file),
    "laya_version": _laya_version,
    "before_pip": _before_pip,
    "after_pip": _after_pip,
    "torch": str(torch.__version__),
    "torch_cuda": str(torch.version.cuda),
    "gpu_name": GPU_NAME,
    "gpu_count": GPU_COUNT,
    "python": sys.version.split()[0],
    "transformers": package_version("transformers"),
    "safetensors": package_version("safetensors"),
    "huggingface_hub": package_version("huggingface_hub"),
    "numpy": package_version("numpy"),
}
print("kit:", _kit_file, "| laya:", _laya_version, "| transformers:", INSTALL_INFO["transformers"])
"""),
    md("""## 4. Autentikasi Hugging Face + penerimaan manual ketentuan HLE

Token dibaca dari Colab Secrets (`HF_TOKEN`) atau input tersembunyi; token
**tidak pernah dicetak**. Dataset HLE (`cais/hle`) bersifat gated: Anda harus
menerima ketentuannya sendiri di browser dengan akun yang sama sebelum rebuild
suite. Sel ini berhenti sampai konfirmasi manual diberikan dan memverifikasi
metadata file gated HLE (bukan sekadar metadata repo).
"""),
    code("""from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, login, whoami

token = None
try:
    from google.colab import userdata

    try:
        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
except Exception:
    token = None
if not token:
    token = os.environ.get("HF_TOKEN")
if not token:
    import getpass

    token = getpass.getpass("HF token (input tersembunyi): ").strip()
if not token:
    raise RuntimeError("HF token kosong")
login(token=token, add_to_git_credential=False)
_me = whoami(token=token)
print("login HF sebagai:", _me.get("name") or _me.get("email") or "(nama tidak tersedia)")

print("\\nLANGKAH MANUAL WAJIB:")
print("1) Buka https://huggingface.co/datasets/cais/hle di browser.")
print("2) Login dengan akun yang sama dan terima ketentuan akses HLE.")
print("3) Kembali ke sel ini dan ketik 'sudah' setelah selesai.")
_answer = input("Ketik 'sudah' setelah ketentuan HLE diterima: ").strip().lower()
if _answer not in ("sudah", "ya", "yes"):
    raise RuntimeError("ketentuan HLE belum dikonfirmasi manual")
try:
    _hle_url = hf_hub_url(
        "cais/hle",
        "data/test-00000-of-00001.parquet",
        repo_type="dataset",
        revision="5a81a4c7271a2a2a312b9a690f0c2fde837e4c29",
    )
    _hle_meta = get_hf_file_metadata(_hle_url, token=token)
    if _hle_meta is None:
        raise RuntimeError("metadata HLE kosong")
except Exception as exc:
    raise RuntimeError(
        "akses file gated HLE belum aktif untuk akun/token ini; terima ketentuan di "
        "https://huggingface.co/datasets/cais/hle dengan akun yang sama lalu ulangi sel"
    ) from exc
print("metadata file dataset gated HLE terverifikasi (bukan verifikasi seluruh suite)")
"""),
    md("""## 5. Penulisan adapter dari sumber tersemat + verifikasi SHA-256

Sumber `scripts/jev_next_laya_engine.py` disematkan dalam notebook sebagai
base64; SHA-256 literal dihitung saat builder dari file aktual. Sel menulis
`/content/next_laya_engine.py` (nama modul yang dipakai `--engine
next_laya_engine:NextLayaEngine`) beserta salinan identik
`/content/jev_next_laya_engine.py`, memeriksa ukuran/SHA-256, lalu mengimpor
modul untuk memastikan `NextLayaEngine` tersedia. Import level-atas adapter
hanya memakai stdlib + `decision_index.engines`; torch/laya/transformers
diimpor malas saat konstruksi engine.
"""),
    code("""ADAPTER_SHA256 = "__ADAPTER_SHA__"
ADAPTER_B64 = __ADAPTER_B64__
ADAPTER_PATH = ROOT / "jev_next_laya_engine.py"
ADAPTER_ALIAS = ROOT / "next_laya_engine.py"
_adapter_raw = base64.b64decode(ADAPTER_B64, validate=True)
_actual_sha = hashlib.sha256(_adapter_raw).hexdigest()
if _actual_sha != ADAPTER_SHA256:
    raise RuntimeError(f"SHA-256 adapter tersemat {_actual_sha} != literal {ADAPTER_SHA256}")
ADAPTER_PATH.write_bytes(_adapter_raw)
ADAPTER_ALIAS.write_bytes(_adapter_raw)
for _p in (ADAPTER_PATH, ADAPTER_ALIAS):
    if sha256_file(_p) != ADAPTER_SHA256:
        raise RuntimeError(f"SHA-256 file adapter yang ditulis tidak cocok: {_p}")
print("adapter:", ADAPTER_PATH, "alias:", ADAPTER_ALIAS, "bytes:", ADAPTER_PATH.stat().st_size, "sha256:", ADAPTER_SHA256)

_spec = importlib.util.spec_from_file_location("next_laya_engine", ADAPTER_ALIAS)
if _spec is None or _spec.loader is None:
    raise RuntimeError("gagal membuat import spec adapter")
ADAPTER_MODULE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ADAPTER_MODULE)
if not hasattr(ADAPTER_MODULE, "NextLayaEngine"):
    raise RuntimeError("NextLayaEngine tidak ditemukan di adapter")
print("adapter berhasil dikompilasi/diimpor; NextLayaEngine tersedia")
"""),
    md("""## 6. Unduh snapshot model terpin + verifikasi bobot/config/tokenizer

Snapshot `keinan21/next-laya` diunduh pada revisi tetap
`11c55a83a8f7c8552911e27071a0be7d75eac527` ke `/content/models/next-laya`,
lalu diverifikasi: SHA-256 dan ukuran `model.safetensors`, field terkunci
`rl_agent_config.json`, token spesial tokenizer, dan tinjauan sekali atas file
kode remote encoder sebelum kode tersebut dieksekusi.
"""),
    code("""from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

_model_info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION)
_resolved_rev = getattr(_model_info, "sha", None)
if _resolved_rev != MODEL_REVISION:
    raise RuntimeError(f"revisi HF {_resolved_rev!r} != pin {MODEL_REVISION}")
snapshot_download(
    repo_id=MODEL_REPO,
    revision=MODEL_REVISION,
    local_dir=str(MODEL_DIR),
    allow_patterns=["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"],
    token=token,
)

_weights = MODEL_DIR / "model.safetensors"
if not _weights.is_file():
    raise RuntimeError(f"bobot tidak ditemukan: {_weights}")
_w_size = _weights.stat().st_size
_w_sha = sha256_file(_weights)
if _w_size != WEIGHTS_BYTES:
    raise RuntimeError(f"ukuran model.safetensors {_w_size} != pin {WEIGHTS_BYTES}")
if _w_sha != WEIGHTS_SHA256:
    raise RuntimeError(f"SHA-256 model.safetensors {_w_sha} != pin {WEIGHTS_SHA256}")
print("model.safetensors:", _w_size, "bytes sha256:", _w_sha)

_cfg_path = MODEL_DIR / "rl_agent_config.json"
if not _cfg_path.is_file():
    raise RuntimeError(f"config tidak ditemukan: {_cfg_path}")
_cfg = json.loads(_cfg_path.read_text(encoding="utf-8-sig"))
_expected_cfg = {
    "head_layers": 2,
    "max_len": 512,
    "head_max_len": 256,
    "option_layout": "sequential",
    "encoder": ENCODER_REPO,
    "encoder_revisi": ENCODER_REVISION,
}
for _k, _want in _expected_cfg.items():
    if _cfg.get(_k) != _want:
        raise RuntimeError(f"rl_agent_config.json {_k}={_cfg.get(_k)!r} != {_want!r}")
print("config terkunci cocok:", {k: _cfg.get(k) for k in _expected_cfg})

_tok = AutoTokenizer.from_pretrained(str(MODEL_DIR / "tokenizer"), trust_remote_code=True)
for _attr in ("mask_token", "mask_token_id", "pad_token_id", "sep_token_id", "cls_token_id"):
    if getattr(_tok, _attr, None) is None:
        raise RuntimeError(f"tokenizer special token {_attr} None")
print("tokenizer special tokens OK:", {a: getattr(_tok, a) for a in ("mask_token", "pad_token_id", "sep_token_id", "cls_token_id")})

_enc_files = sorted(p for p in (MODEL_DIR / "encoder").iterdir() if p.is_file())
if not _enc_files:
    raise RuntimeError("file encoder remote tidak ditemukan")
for _p in _enc_files:
    print("encoder:", _p.name, _p.stat().st_size, sha256_file(_p))
_review = input("Ketik 'ya' setelah meninjau sekali kode remote encoder di atas: ").strip().lower()
if _review not in ("ya", "yes"):
    raise RuntimeError("tinjauan kode remote encoder belum dikonfirmasi")
MODEL_VERIFY = {
    "repo": MODEL_REPO,
    "revision": _resolved_rev,
    "weights_bytes": _w_size,
    "weights_sha256": _w_sha,
    "config": {k: _cfg.get(k) for k in _expected_cfg},
    "tokenizer_files": sorted(p.name for p in (MODEL_DIR / "tokenizer").iterdir() if p.is_file()),
    "encoder_files": {p.name: sha256_file(p) for p in _enc_files},
}
print("snapshot model terverifikasi")
"""),
    md("""## 7. Uji asap sintetis (3 baris; 2 `ok` + 1 `unsupported` overlong) + `validate`

Tiga baris sintetis: satu `choice`, satu `noul`, dan satu state overlong
(>512 token) yang wajib ditolak sebagai `unsupported` dengan alasan
`state_truncated` (bukan dipotong lalu dijawab). Respons `ok` divalidasi
dengan `decision_index.engines.validate`, `raw_output` dicek JSON-safe,
`environment.json` dicek pin-nya, lalu perintah yang sama dijalankan ulang
tanpa flag fresh untuk membuktikan resume idempoten (baris `ok`/`unsupported`
tidak diduplikasi; `unsupported` tetap final).
"""),
    code("""ENGINE_ARGS = [
    "--engine", "next_laya_engine:NextLayaEngine",
    "--option", f"checkpoint={MODEL_DIR}",
    "--option", f"revision={MODEL_REVISION}",
    "--option", "device=cuda",
    "--option", "batch_size=16",
]
SMOKE_ROWS = ROOT / "smoke.jsonl"
SMOKE_DIR = RUNS_DIR / "next-laya-smoke"


def _smoke_eval(run_id, group_id):
    return {
        "run_id": run_id,
        "catalog_id": 0,
        "dataset": "smoke",
        "group_id": group_id,
        "track": "smoke",
        "source_path": "smoke.jsonl",
        "payload_sha256": "smoke",
        "proxy_tokens": 0,
        "benchmark_origin": "smoke",
    }


_smoke_rows = [
    {
        "_evaluation": _smoke_eval("smoke:choice:1", "smoke:1"),
        "state": "The sky is blue.",
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Which color is the sky?",
                "criteria": {"blue": "blue", "red": "red"},
            }
        },
    },
    {
        "_evaluation": _smoke_eval("smoke:noul:1", "smoke:2"),
        "state": "The sky is blue.",
        "questions": {
            "q1": {
                "type": "noul",
                "instructions": "The sky is green.",
                "criteria": {"true": "The sky is green.", "false": "The sky is not green."},
            }
        },
    },
    {
        "_evaluation": _smoke_eval("smoke:overlong:1", "smoke:3"),
        "state": " ".join(["color"] * 700),
        "questions": {
            "q1": {
                "type": "choice",
                "instructions": "Which color is named?",
                "criteria": {"blue": "blue", "red": "red"},
            }
        },
    },
]
with SMOKE_ROWS.open("w", encoding="utf-8") as fh:
    for row in _smoke_rows:
        fh.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\\n")

_smoke_cmd = [
    sys.executable, "-m", "decision_index", "run",
    *ENGINE_ARGS,
    "--rows", str(SMOKE_ROWS),
    "--out", str(SMOKE_DIR),
]
run_cmd(_smoke_cmd, cwd=KIT_DIR)

from decision_index.engines import validate as kit_validate

_results_path = SMOKE_DIR / "results.jsonl"
_smoke_results = load_jsonl(_results_path)
if len(_smoke_results) != 3:
    raise RuntimeError(f"smoke harus 3 baris, got {len(_smoke_results)}")
_by_id = {r["run_id"]: r for r in _smoke_results}
_ok = [r for r in _smoke_results if r["status"] == "ok"]
_unsupported = [r for r in _smoke_results if r["status"] == "unsupported"]
if len(_ok) != 2 or len(_unsupported) != 1:
    raise RuntimeError(
        f"smoke harus 2 ok + 1 unsupported; dapat {len(_ok)} ok, {len(_unsupported)} unsupported, "
        f"status={ {r['run_id']: r['status'] for r in _smoke_results} }"
    )
for _row in _ok:
    if "payload" not in _row:
        raise RuntimeError(f"{_row['run_id']}: payload hilang pada hasil non-compact")
    kit_validate(_row["payload"]["questions"], _row["response"])
    if _row["response"].get("model") != "next-laya":
        raise RuntimeError(f"{_row['run_id']}: model response salah")
    if "raw_output" not in _row:
        raise RuntimeError(f"{_row['run_id']}: raw_output hilang")
    json.dumps(_row["response"], allow_nan=False)
    json.dumps(_row["raw_output"], allow_nan=False)
    if "total_wall_ms" not in _row:
        raise RuntimeError(f"{_row['run_id']}: total_wall_ms hilang")
    _ans = _row["response"]["answers"]["q1"]
    if _row["payload"]["questions"]["q1"]["type"] == "noul":
        if not (0.0 <= _ans["noul"] <= 1.0):
            raise RuntimeError("noul di luar [0,1]")
    else:
        _p = _ans["probabilities"]
        if abs(sum(_p.values()) - 1.0) > 1e-3:
            raise RuntimeError(f"probabilitas choice tidak berjumlah 1: {_p}")

_overlong = _by_id.get("smoke:overlong:1")
if _overlong is None or _overlong["status"] != "unsupported":
    raise RuntimeError("baris overlong tidak berstatus unsupported")
if "state_truncated" not in _overlong.get("error", ""):
    raise RuntimeError(f"alasan overlong bukan state_truncated: {_overlong.get('error')!r}")
if "response" in _overlong:
    raise RuntimeError("baris unsupported tidak boleh punya response")

_env_obj = json.loads((SMOKE_DIR / "environment.json").read_text(encoding="utf-8"))
_prov = _env_obj.get("model_source", {})
for _k, _want in (
    ("model_id", MODEL_REPO),
    ("revision", MODEL_REVISION),
    ("weights_sha256", WEIGHTS_SHA256),
    ("laya_version", LAYA_VERSION),
):
    if _prov.get(_k) != _want:
        raise RuntimeError(f"environment.json model_source.{_k}={_prov.get(_k)!r} != {_want!r}")
if not str(_env_obj.get("device", "")).startswith("cuda"):
    raise RuntimeError(f"environment.json device bukan cuda: {_env_obj.get('device')!r}")
if not _env_obj.get("latency"):
    raise RuntimeError("environment.json latency kosong")
for _k in ("torch", "transformers", "cuda_version", "cuda_available", "frozen_corpus_sha256"):
    if _k not in _env_obj:
        raise RuntimeError(f"environment.json tidak punya field {_k}")
_status_obj = json.loads((SMOKE_DIR / "status.json").read_text(encoding="utf-8"))
if _status_obj.get("event") != "complete":
    raise RuntimeError(f"status.json smoke bukan complete: {_status_obj}")

_lines_before = len(_results_path.read_text(encoding="utf-8").splitlines())
run_cmd(_smoke_cmd, cwd=KIT_DIR)
_smoke_after = load_jsonl(_results_path)
_lines_after = len(_smoke_after)
if _lines_after != _lines_before or _lines_after != 3:
    raise RuntimeError(f"resume smoke menulis baris baru: {_lines_before} -> {_lines_after}")
if {r["run_id"]: r["status"] for r in _smoke_after} != {r["run_id"]: r["status"] for r in _smoke_results}:
    raise RuntimeError("status smoke berubah setelah resume")
SMOKE_CHECK = {
    "rows": 3,
    "ok": 2,
    "unsupported": 1,
    "unsupported_reason": _overlong.get("error"),
    "resume_idempotent": True,
    "validate_ok": True,
    "raw_json_safe": True,
}
(SMOKE_DIR / "smoke-checks.json").write_text(
    json.dumps(SMOKE_CHECK, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8"
)
print("smoke PASS:", json.dumps(SMOKE_CHECK, ensure_ascii=False))
"""),
    md("""## 8. Rebuild/import suite 0.3 + verifikasi ketat hash

Rebuild suite publik edisi 0.3 dari sumber terpin membutuhkan unduhan sekitar
7 GB dan ruang kerja sekitar 17 GB; HLE harus sudah diterima di bagian 4.
Setelah import ke `/content/suite-0.3`, verifikasi ketat dilakukan lewat
Python `Suite("/content/suite-0.3", "0.3").verify(strict=True)` (CLI `suite
verify` tidak strict). Suite tidak pernah diunggah/diredistribusikan.
"""),
    code("""run_cmd(
    [sys.executable, "-m", "decision_index", "suite", "rebuild",
     "--edition", SUITE_EDITION, "--work", str(WORK_DIR)],
    cwd=KIT_DIR,
)
_rows_file = WORK_DIR / "artifacts" / "benchmark-suite" / "release-v2-rebuilt" / "selected-rows.jsonl.gz"
_added_file = WORK_DIR / "artifacts" / "benchmark-suite" / "release-v2-rebuilt" / "added-rows.jsonl.gz"
_gsm8k_file = WORK_DIR / "artifacts" / "benchmark-suite" / "release-v3-rebuilt" / "gsm8k-rows.jsonl.gz"
for _p in (_rows_file, _added_file, _gsm8k_file):
    if not _p.is_file():
        raise RuntimeError(f"output rebuild hilang: {_p}")
run_cmd(
    [sys.executable, "-m", "decision_index", "suite", "import",
     "--edition", SUITE_EDITION, "--dir", str(SUITE_DIR),
     "--rows", str(_rows_file), "--added-rows", str(_added_file),
     "--gsm8k-rows", str(_gsm8k_file)],
    cwd=KIT_DIR,
)

from decision_index.suite.io import Suite

suite = Suite(str(SUITE_DIR), SUITE_EDITION)
SUITE_VERIFY = suite.verify(strict=True)
if not SUITE_VERIFY.get("match"):
    raise RuntimeError(f"verifikasi ketat suite gagal: {SUITE_VERIFY}")
(ROOT / "suite-verify.json").write_text(
    json.dumps(SUITE_VERIFY, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8"
)
print("suite 0.3 lolos verifikasi ketat:", json.dumps(SUITE_VERIFY, ensure_ascii=False))
"""),
    md("""## 9. Sampel-100, run 20 baris pertama, skor sampel opsional

Sampel stratifikasi 100 baris diambil dari suite 0.3 dengan seed kit
`20260919`; 20 baris pertama dijalankan dengan engine adapter secara
`--compact` (tanpa `payload`/`raw_output`) agar hasil tidak membawa data suite.
Skor sampel bersifat opsional dan eksploratif (`RUN_SAMPLE_SCORE = False`),
bukan skor benchmark lengkap.
"""),
    code("""SAMPLE_ROWS = ROOT / "sample-100.jsonl.gz"
SAMPLE_RUN_DIR = RUNS_DIR / "next-laya-sample20"
run_cmd(
    [sys.executable, "-m", "decision_index", "suite", "sample",
     "--edition", SUITE_EDITION, "--dir", str(SUITE_DIR),
     "--n", "100", "--seed", "20260919", "--out", str(SAMPLE_ROWS)],
    cwd=KIT_DIR,
)
run_cmd(
    [sys.executable, "-m", "decision_index", "run",
     *ENGINE_ARGS,
     "--rows", str(SAMPLE_ROWS), "--limit", "20",
     "--out", str(SAMPLE_RUN_DIR), "--compact"],
    cwd=KIT_DIR,
)
_sample_results = load_jsonl(SAMPLE_RUN_DIR / "results.jsonl")
_sample_counts = collections.Counter(r["status"] for r in _sample_results)
print("sample20 baris:", len(_sample_results), "counts:", dict(_sample_counts))
if len(_sample_results) != 20:
    raise RuntimeError(f"sample20 harus 20 baris, got {len(_sample_results)}")
if _sample_counts.get("error", 0):
    raise RuntimeError(f"sample20 punya error: {_sample_counts}")
if not (SAMPLE_RUN_DIR / "environment.json").is_file():
    raise RuntimeError("environment.json sample20 hilang")
print("sample20 selesai; hasil compact disimpan di", SAMPLE_RUN_DIR)
"""),
    code("""RUN_SAMPLE_SCORE = False  # opsional; skor sampel parsial bukan klaim benchmark lengkap
if RUN_SAMPLE_SCORE:
    run_cmd(
        [sys.executable, "-m", "decision_index", "score",
         "--edition", SUITE_EDITION, "--suite-dir", str(SUITE_DIR),
         "--results", str(SAMPLE_RUN_DIR / "results.jsonl"),
         "--out", str(SAMPLE_RUN_DIR), "--engine", "next-laya"],
        cwd=KIT_DIR,
    )
    _ss = json.loads((SAMPLE_RUN_DIR / "scores.json").read_text(encoding="utf-8"))
    print("skor sampel lengkap?", bool(_ss.get("complete")), "(parsial; jangan diklaim lengkap)")
else:
    print("RUN_SAMPLE_SCORE=False; skor sampel dilewati (opsional)")
"""),
    md("""## 10. Pipeline penuh publik 0.3 dengan backup daemon, resume, restore, log, catatan, dan pelaporan skor

Pipeline menjalankan seluruh **public suite 0.3** (140.178 request scoreable
bila lengkap: 109.759 base + 30.419 tambahan) dengan `--compact`, lalu
menghitung skor publik. Tidak ada flag unggah dan tidak ada bagian privat.
`scores.json.complete` adalah satu-satunya otoritas kelengkapan; run yang
terputus dilaporkan **parsial**.

- **Backup daemon:** thread daemon menyalin `results.jsonl`,
  `environment.json`, `status.json`, skor, dan log secara berkala ke
  `/content/drive/MyDrive/...` bila Drive terpasang, selain itu ke
  `/content/backup/...`, dan membuat `snapshot-latest.tar.gz`.
- **Resume:** setelah timeout/putus, jalankan ulang sel restore (bila perlu)
  lalu sel pipeline yang sama; pipeline memakai `results.jsonl` yang ada dan
  **tidak** memakai flag fresh (baris `ok`/`unsupported` tetap, `error`
  di-retry).
- **Restore:** sel restore menyalin artefak dari backup bila run dir hilang;
  `RESTORE_FORCE=True` dapat dipakai untuk memaksa salin dari backup.
- **Catatan:** isi `/content/run-notes.md` secara manual sebelum packaging.
"""),
    code("""FULL_RUN_DIR = RUNS_DIR / "next-laya-0.3"
FULL_LOG = LOG_DIR / "next-laya-0.3-pipeline.log"
NOTES_PATH = ROOT / "run-notes.md"
FULL_ARTIFACTS = (
    "results.jsonl",
    "environment.json",
    "status.json",
    "scores.json",
    "benchmark-summary.json",
    "index.json",
)
_Drive = Path("/content/drive/MyDrive")
if _Drive.exists():
    FULL_BACKUP_DIR = _Drive / "next-laya-jev-decision-index-backup"
else:
    FULL_BACKUP_DIR = BACKUP_ROOT / "next-laya-0.3"
FULL_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_INTERVAL_SECONDS = 300
FULL_PIPELINE_CMD = [
    sys.executable, "-m", "decision_index", "pipeline",
    *ENGINE_ARGS,
    "--edition", SUITE_EDITION,
    "--suite-dir", str(SUITE_DIR),
    "--out", str(FULL_RUN_DIR),
    "--compact",
]


def _atomic_copy(src, dst):
    src = Path(src)
    dst = Path(dst)
    if not src.is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with src.open("rb") as fsrc, tmp.open("wb") as fdst:
        shutil.copyfileobj(fsrc, fdst)
    os.replace(tmp, dst)
    return True


def snapshot_full_run(tag="periodic"):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    latest = FULL_BACKUP_DIR / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in FULL_ARTIFACTS:
        if _atomic_copy(FULL_RUN_DIR / name, latest / name):
            copied.append(name)
    if FULL_LOG.exists():
        _atomic_copy(FULL_LOG, latest / FULL_LOG.name)
        copied.append(FULL_LOG.name)
    tar_path = FULL_BACKUP_DIR / "snapshot-latest.tar.gz"
    tmp_tar = tar_path.with_name(tar_path.name + ".tmp")
    with tarfile.open(tmp_tar, "w:gz", compresslevel=1) as tf:
        for path in sorted(latest.rglob("*")):
            if path.is_file():
                tf.add(str(path), arcname=str(path.relative_to(latest)))
    os.replace(tmp_tar, tar_path)
    return {"tag": tag, "time": stamp, "copied": copied, "tar": str(tar_path)}


def backup_exists():
    return (FULL_BACKUP_DIR / "latest").exists() or (FULL_BACKUP_DIR / "snapshot-latest.tar.gz").exists()


def restore_from_backup(force=False):
    latest = FULL_BACKUP_DIR / "latest"
    tar_path = FULL_BACKUP_DIR / "snapshot-latest.tar.gz"
    if not latest.exists() or not any(latest.iterdir()):
        if not tar_path.is_file():
            raise RuntimeError(f"tidak ada backup di {FULL_BACKUP_DIR}")
        latest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                target = (latest / member.name).resolve()
                if not target.is_relative_to(latest.resolve()):
                    raise RuntimeError(f"member tar tidak aman: {member.name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    restored = []
    for name in FULL_ARTIFACTS:
        src = latest / name
        dst = FULL_RUN_DIR / name
        if src.is_file() and (force or not dst.exists()):
            _atomic_copy(src, dst)
            if sha256_file(src) != sha256_file(dst):
                raise RuntimeError(f"hash restore tidak cocok untuk {name}")
            restored.append(name)
    log_src = latest / FULL_LOG.name
    if log_src.is_file() and (force or not FULL_LOG.exists()):
        _atomic_copy(log_src, FULL_LOG)
        restored.append(FULL_LOG.name)
    return restored


def backup_loop(stop_event):
    while not stop_event.is_set():
        try:
            info = snapshot_full_run("periodic")
            print("[backup]", info["time"], "copied:", info["copied"], flush=True)
        except Exception as exc:
            print("[backup] GAGAL:", type(exc).__name__, exc, flush=True)
        stop_event.wait(BACKUP_INTERVAL_SECONDS)
"""),
    code("""# Restore artefak bila runtime sempat reset (run dir tidak punya results.jsonl).
RESTORE_FORCE = False
if RESTORE_FORCE or not (FULL_RUN_DIR / "results.jsonl").exists():
    if backup_exists():
        _restored = restore_from_backup(force=RESTORE_FORCE)
        print("restore dari backup:", _restored)
    else:
        print("belum ada backup; tidak ada yang direstore")
else:
    print("run dir sudah punya results.jsonl; restore dilewati (set RESTORE_FORCE=True untuk paksa)")
"""),
    code("""# Jalankan/resume pipeline penuh. Tidak ada flag fresh di sini.
if not (FULL_RUN_DIR / "results.jsonl").exists() and backup_exists():
    print("restore otomatis sebelum resume:", restore_from_backup(force=False))
if "FULL_PIPELINE_RC" in globals() and FULL_PIPELINE_RC == 0:
    print("Pipeline sebelumnya sudah rc=0; sel ini tetap boleh dijalankan ulang untuk resume/skor.")
try:
    _ACTIVE_BACKUP_STOP.set()
except Exception:
    pass
_ACTIVE_BACKUP_STOP = threading.Event()
snapshot_full_run("start")
_backup_thread = threading.Thread(
    target=backup_loop, args=(_ACTIVE_BACKUP_STOP,), name="jev-backup-daemon", daemon=True
)
_backup_thread.start()
FULL_LOG.parent.mkdir(parents=True, exist_ok=True)
_proc = None
FULL_PIPELINE_RC = None
try:
    with FULL_LOG.open("a", encoding="utf-8") as _logf:
        _logf.write(f"\\n=== pipeline start/resume {datetime.now(timezone.utc).isoformat()} ===\\n")
        _logf.write("+ " + " ".join(FULL_PIPELINE_CMD) + "\\n")
        _logf.flush()
        _proc = subprocess.Popen(
            FULL_PIPELINE_CMD,
            cwd=str(KIT_DIR),
            env=ENV,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for _line in _proc.stdout:
            print(_line, end="", flush=True)
            _logf.write(_line)
            _logf.flush()
        FULL_PIPELINE_RC = _proc.wait()
except KeyboardInterrupt:
    print("Interupsi diterima; menghentikan proses pipeline dan menyimpan backup...", flush=True)
    if _proc is not None and _proc.poll() is None:
        _proc.terminate()
        try:
            _proc.wait(timeout=30)
        except Exception:
            _proc.kill()
    FULL_PIPELINE_RC = 130
    raise
finally:
    _ACTIVE_BACKUP_STOP.set()
    _backup_thread.join(timeout=30)
    snapshot_full_run("final")
    if FULL_PIPELINE_RC is None:
        FULL_PIPELINE_RC = 1
    print("pipeline rc:", FULL_PIPELINE_RC, "| log:", FULL_LOG, flush=True)
    if FULL_PIPELINE_RC != 0:
        print("PERINGATAN: pipeline rc != 0; periksa log/status. Jalankan ulang sel restore lalu sel ini untuk resume tanpa fresh.", flush=True)
"""),
    code("""# Pelaporan skor: satu-satunya otoritas kelengkapan adalah scores.json.complete.
if not (FULL_RUN_DIR / "results.jsonl").exists():
    print("Belum ada results.jsonl; tidak ada skor untuk dilaporkan.")
else:
    if not (FULL_RUN_DIR / "scores.json").exists():
        run_cmd(
            [sys.executable, "-m", "decision_index", "score",
             "--edition", SUITE_EDITION, "--suite-dir", str(SUITE_DIR),
             "--results", str(FULL_RUN_DIR / "results.jsonl"),
             "--out", str(FULL_RUN_DIR), "--engine", "next-laya"],
            cwd=KIT_DIR, check=False,
        )
    _full_rows = load_jsonl(FULL_RUN_DIR / "results.jsonl")
    _row_counts = collections.Counter(r["status"] for r in _full_rows)
    _scores_path = FULL_RUN_DIR / "scores.json"
    if not _scores_path.is_file():
        print("PARSIAL: results.jsonl ada tetapi scores.json belum tersedia; counts:", dict(_row_counts))
    else:
        _scores = json.loads(_scores_path.read_text(encoding="utf-8"))
        _suite_meta = _scores.get("suite", {})
        _expected = int(_suite_meta.get("scoreable", 0)) + int(_suite_meta.get("added_requests", 0))
        _completed = _scores.get("completed")
        _complete = bool(_scores.get("complete"))
        _counts = dict(_scores.get("counts", {}))
        _pending = None
        if isinstance(_completed, int) and _expected:
            _pending = max(0, _expected - _completed)
        print("=" * 72)
        print("STATUS RUN:", "LENGKAP" if _complete else "PARSIAL")
        print("scores.json.complete:", _complete)
        print("completed:", _completed, "| expected scoreable+added:", _expected, "| pending_est:", _pending)
        print("counts (scores.json):", _counts)
        print("counts (results.jsonl):", dict(_row_counts))
        print("engine:", _scores.get("engine"), "| edition:", _scores.get("edition"))
        print("latency_ms (T4 Colab; bukan gate RTX PRO 6000):", _scores.get("latency_ms"))
        if _complete:
            print("PUBLIC INDEX LENGKAP (bukan Full score):", _scores.get("decision_index"))
        else:
            print("PUBLIC INDEX PARSIAL (complete=False; bukan skor publik lengkap):", _scores.get("decision_index"))
        print("raw_index:", _scores.get("raw_index"))
        print("scores:", _scores.get("scores"))
        for _area in _scores.get("areas", []):
            print("area:", _area.get("id"), "raw=", _area.get("raw"), "skill=", _area.get("skill"),
                  "coverage=", _area.get("coverage"), "n=", _area.get("n"))
        _bsum = FULL_RUN_DIR / "benchmark-summary.json"
        if _bsum.is_file():
            _bs = json.loads(_bsum.read_text(encoding="utf-8"))
            for _b in _bs.get("benchmarks", []):
                print(
                    "bench:", _b.get("catalog_id"), _b.get("dataset"),
                    "requests=", _b.get("requests"), "answered=", _b.get("answered"),
                    "unsupported=", _b.get("unsupported"), "errors=", _b.get("errors"),
                    "abstained=", _b.get("abstained"), "pending=", _b.get("pending"),
                    "metric=", _b.get("metric"), "score=", _b.get("score"),
                )
        if not _complete:
            print("CATATAN: run tidak lengkap; laporkan sebagai PARSIAL dengan counts/cakupan di atas.")
        print("=" * 72)
"""),
    code("""# Catatan run: isi manual sebelum packaging; jangan mengarang angka.
if not NOTES_PATH.exists():
    NOTES_PATH.write_text(
        "# Catatan run Next-Laya × Decision Index (isi manual)\\n\\n"
        "- Tanggal/waktu UTC mulai–selesai:\\n"
        "- GPU/Colab runtime dan kuota yang terpakai:\\n"
        "- Durasi/penyebab timeout atau interrupt (bila ada):\\n"
        "- Apakah restore/resume dilakukan? kapan?:\\n"
        "- Versi paket/model/kit yang tercatat (lihat environment.json):\\n"
        "- Kejadian tak terduga/error/unsupported yang perlu dicatat:\\n"
        "- Catatan lain (jangan menyalin klaim yang tidak didukung artefak):\\n",
        encoding="utf-8",
    )
print("Isi catatan manual di:", NOTES_PATH)
print(NOTES_PATH.read_text(encoding="utf-8"))
"""),
    md("""## 11. Pemuatan artefak ke tarball untuk dikembalikan

Paket hanya memuat artefak yang diperlukan untuk verifikasi ulang: adapter +
SHA-256, commit kit, verifikasi suite, hasil uji asap sintetis, hasil sampel
20 (compact), hasil penuh (compact; `results.jsonl.gz`), skor/ringkasan,
`environment.json`, `status.json`, log, catatan, dan notebook bila tersedia di
`/content`. **Suite, file kerja, sampel suite, dan bobot model tidak pernah
dimasukkan/diunggah.** Unduh tarball yang dihasilkan lalu letakkan di
`results-summary/v5-jev-decision-index/` repo proyek (usulan; tidak ada
unggahan otomatis).

Bila file notebook ini belum ada di `/content`, unduh dulu dari Colab
(File → Download → .ipynb) lalu unggah ke `/content/07-jev-decision-index-colab.ipynb`
sebelum menjalankan sel ini agar notebook ikut masuk paket.
"""),
    code("""PACKAGE_ROOT = ROOT / "jev-decision-index-return"
TARBALL = ROOT / "next-laya-jev-decision-index-return.tar.gz"
if PACKAGE_ROOT.exists():
    if PACKAGE_ROOT.name != "jev-decision-index-return" or PACKAGE_ROOT.parent != ROOT:
        raise RuntimeError(f"path package tidak aman: {PACKAGE_ROOT}")
    shutil.rmtree(PACKAGE_ROOT)
PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
_missing = []


def _add_file(src, rel):
    src = Path(src)
    if not src.is_file():
        _missing.append(str(src))
        return
    dst = PACKAGE_ROOT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


for _p in (ADAPTER_PATH, ADAPTER_ALIAS):
    if sha256_file(_p) != ADAPTER_SHA256:
        raise RuntimeError(f"adapter berubah setelah ditulis: {_p}; ulangi bagian 5")
_add_file(ADAPTER_PATH, Path("adapter") / "jev_next_laya_engine.py")
_add_file(ADAPTER_ALIAS, Path("adapter") / "next_laya_engine.py")
(PACKAGE_ROOT / "adapter" / "jev_next_laya_engine.py.sha256").write_text(
    f"{ADAPTER_SHA256}  jev_next_laya_engine.py\\n", encoding="utf-8"
)
(PACKAGE_ROOT / "kit-commit.txt").write_text(
    f"{KIT_HEAD}\\n{KIT_URL}\\n", encoding="utf-8"
)
(PACKAGE_ROOT / "versions.json").write_text(
    json.dumps(
        {
            "install_info": INSTALL_INFO,
            "before_versions": BEFORE_VERSIONS,
            "model_verify": MODEL_VERIFY,
            "adapter_sha256": ADAPTER_SHA256,
            "kernel_versions": {name: package_version(name) for name in TRACKED_PACKAGES},
        },
        indent=2,
        ensure_ascii=False,
        sort_keys=True,
    ) + "\\n",
    encoding="utf-8",
)
_add_file(ROOT / "suite-verify.json", "suite-verify.json")
_add_file(SMOKE_ROWS, "smoke/smoke.jsonl")
for _name in ("results.jsonl", "environment.json", "status.json", "smoke-checks.json"):
    _add_file(SMOKE_DIR / _name, Path("smoke") / _name)
for _name in ("results.jsonl", "environment.json", "status.json", "scores.json"):
    _add_file(SAMPLE_RUN_DIR / _name, Path("sample20") / _name)
for _name in FULL_ARTIFACTS:
    if _name == "results.jsonl":
        continue
    _add_file(FULL_RUN_DIR / _name, Path("full") / _name)
if (FULL_RUN_DIR / "results.jsonl").is_file():
    _gz = PACKAGE_ROOT / "full" / "results.jsonl.gz"
    _gz.parent.mkdir(parents=True, exist_ok=True)
    with (FULL_RUN_DIR / "results.jsonl").open("rb") as _src, gzip.open(_gz, "wb", compresslevel=6) as _dst:
        shutil.copyfileobj(_src, _dst)
else:
    _missing.append(str(FULL_RUN_DIR / "results.jsonl"))
for _log in sorted(LOG_DIR.glob("*.log")):
    _add_file(_log, Path("logs") / _log.name)
_add_file(NOTES_PATH, "notes/run-notes.md")

_next_nb = "07-jev-decision-index-colab.ipynb"
_nb_candidates = [ROOT / _next_nb, ROOT / "notebooks" / _next_nb, Path("/content/drive/MyDrive") / _next_nb]
_found_nb = next((p for p in _nb_candidates if p.is_file()), None)
if _found_nb is not None:
    _add_file(_found_nb, Path("notebook") / _next_nb)
else:
    _missing.append(f"notebook {_next_nb} (unduh dari Colab lalu unggah ke /content/{_next_nb})")

_readme = (
    "Next-Laya x Decision Index exploratory Colab return package\\n"
    f"generated_utc: {datetime.now(timezone.utc).isoformat(timespec='seconds')}\\n"
    f"kit_commit: {KIT_HEAD}\\n"
    f"model: {MODEL_REPO} @ {MODEL_REVISION}\\n"
    f"weights_sha256: {WEIGHTS_SHA256} ({WEIGHTS_BYTES} bytes)\\n"
    f"adapter_sha256: {ADAPTER_SHA256}\\n"
    f"suite_edition: {SUITE_EDITION} (public suite only; suite files NOT included)\\n"
    "results: full/results.jsonl.gz is --compact (no payload/raw_output);\\n"
    "         smoke/results.jsonl is non-compact synthetic smoke.\\n"
    "No suite rows, no work directory, no model weights are included.\\n"
    "Completion authority: full/scores.json.complete; public index is not Full score.\\n"
)
if _missing:
    _readme += "MISSING (not available at packaging time):\\n" + "\\n".join(f"- {m}" for m in _missing) + "\\n"
(PACKAGE_ROOT / "README.txt").write_text(_readme, encoding="utf-8")
if _missing:
    (PACKAGE_ROOT / "MISSING.txt").write_text("\\n".join(_missing) + "\\n", encoding="utf-8")


def _inventory():
    items = []
    for p in sorted(PACKAGE_ROOT.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.sha256":
            rel = str(p.relative_to(PACKAGE_ROOT))
            items.append((rel, sha256_file(p), p.stat().st_size))
    return items


_manifest_lines = [f"{sha}  {rel}\\n" for rel, sha, _size in _inventory()]
(PACKAGE_ROOT / "MANIFEST.sha256").write_text("".join(_manifest_lines), encoding="utf-8")
_inv_all = _inventory() + [("MANIFEST.sha256", sha256_file(PACKAGE_ROOT / "MANIFEST.sha256"), (PACKAGE_ROOT / "MANIFEST.sha256").stat().st_size)]
_inv_all.sort()
if TARBALL.exists():
    TARBALL.unlink()
_tmp_tar = TARBALL.with_name(TARBALL.name + ".tmp")
with _tmp_tar.open("wb") as _raw:
    with gzip.GzipFile(filename="", mode="wb", fileobj=_raw, mtime=0, compresslevel=6) as _gz:
        with tarfile.open(fileobj=_gz, mode="w") as _tf:
            for rel, _sha, _size in _inv_all:
                _p = PACKAGE_ROOT / rel
                _info = _tf.gettarinfo(str(_p), arcname=f"{PACKAGE_ROOT.name}/{rel}")
                _info.mtime = 0
                _info.uid = _info.gid = 0
                _info.uname = _info.gname = ""
                with _p.open("rb") as _fh:
                    _tf.addfile(_info, _fh)
os.replace(_tmp_tar, TARBALL)
_tar_sha = sha256_file(TARBALL)
(TARBALL.with_name(TARBALL.name + ".sha256")).write_text(
    f"{_tar_sha}  {TARBALL.name}\\n", encoding="utf-8"
)
print("paket:", TARBALL, "bytes:", TARBALL.stat().st_size, "sha256:", _tar_sha)
print("isi paket:")
for rel, sha, size in _inv_all:
    print(f"  {rel}  {size} bytes  {sha}")
if _missing:
    print("TIDAK ADA saat packaging:")
    for item in _missing:
        print("  -", item)
print("Kembalikan tarball ini ke pengelola proyek; tidak ada unggahan otomatis.")
try:
    from google.colab import files

    files.download(str(TARBALL))
except Exception as exc:
    print("Download manual dari panel Files:", TARBALL, f"({type(exc).__name__}: {exc})")
"""),
]


def build_notebook():
    rendered = []
    for cell in CELLS:
        source = "".join(cell["source"])
        source = source.replace("__ADAPTER_SHA__", ADAPTER_SHA).replace(
            "__ADAPTER_B64__", ADAPTER_B64_LITERAL
        )
        new_cell = dict(cell)
        new_cell["source"] = source.splitlines(keepends=True)
        rendered.append(new_cell)
    nb = {
        "cells": rendered,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    return nb


def validate_notebook(nb):
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and nb["cells"]
    for index, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] in ("markdown", "code"), index
        assert cell["metadata"] == {}, index
        assert isinstance(cell["source"], list), index
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None, index
            assert cell["outputs"] == [], index
    text = json.dumps(nb, ensure_ascii=False)
    for banned in ("--upload", "--fresh", "--strict", "leaderboard"):
        assert banned not in text, f"notebook contains forbidden token {banned!r}"
    assert ADAPTER_SHA in text
    assert "suite verify --strict" not in text


def main():
    nb = build_notebook()
    validate_notebook(nb)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)
    print("adapter sha256", ADAPTER_SHA, "bytes", len(ADAPTER_BYTES), "cells", len(nb["cells"]))


if __name__ == "__main__":
    main()
