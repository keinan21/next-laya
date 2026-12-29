#!/usr/bin/env python3
"""Generate notebooks/08-jev-decision-index-kaggle.ipynb deterministically.

Self-contained Kaggle 2xT4 runner for the exploratory external Decision Index
evaluation of keinan21/next-laya.  Embeds the adapter and 2-rank helper as
base64 + SHA-256 literals computed from the actual files, pins the Decision
Index kit commit and model revision, and writes deterministic notebook JSON.

Protocol: docs/06-sota-hardening-protocol.md §9.5 (pre-run amendment for the
Kaggle 2xT4 execution), §12 (import cache fix), §13 (kit pin 9eb2dbe for
byte-identical frozen-suite rebuild; upstream issue #274).
"""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADAPTER = ROOT / "scripts" / "jev_next_laya_engine.py"
HELPER = ROOT / "scripts" / "jev_kaggle_two_gpu.py"
OUT = ROOT / "notebooks" / "08-jev-decision-index-kaggle.ipynb"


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
HELPER_BYTES = HELPER.read_bytes()
HELPER_SHA = hashlib.sha256(HELPER_BYTES).hexdigest()
HELPER_B64_LITERAL = b64_literal(HELPER_BYTES)

CELLS = [
    md("""# 08 — Next-Laya × Decision Index (Kaggle T4×2, eksekusi eksploratif)

Kernel mandiri untuk menjalankan evaluasi **eksploratif/eksternal** Decision
Index public suite edisi 0.3 pada `keinan21/next-laya` dengan **2×T4 GPU
Kaggle**. Pengguna melaporkan Colab tidak dapat dipakai dan mengarahkan
eksekusi ini di Kaggle 2×T4; amendemen pra-run:
`docs/06-sota-hardening-protocol.md` §9.5. Notebook 07 (Colab) menjadi
historis/tidak dipakai.

**Batas rezim (wajib dibaca):**

- Semua batasan §9.1–§9.4 tetap berlaku: public suite 0.3 saja, eksploratif/
  eksternal, rezim DecisionBank-FT/transfer, tanpa tuning per benchmark,
  tanpa pemotongan teks, tanpa kalibrasi temperature, tanpa mengubah urutan/
  filter opsi. Hasil tidak boleh mengubah klaim §4–§5.
- **Wajib 2 GPU T4 paralel** melalui `torchrun --standalone
  --nproc_per_node=2`; tiap rank berjalan nyata pada device berbeda dan
  hasil di-shard `indeks_kept % 2 == rank`, lalu digabung hanya setelah
  pemeriksaan disjoint/lengkap. **Tidak ada fallback 1 GPU** — gagal loud.
- Sebelum run pertama, `docs/06` §9.5 mencatat kuota yang dipakai adalah
  kuota proyek Kaggle pengguna (bukan kuota Google Colab). Batas waktu
  internal run penuh 9 jam; bila tercapai, run dilaporkan **parsial**, hasil
  parsial tidak dihapus, dan tidak ada klaim kelengkapan.
- **Tidak ada unggahan hasil, papan peringkat, atau suite privat.** Public
  index kit **bukan Full score**. `scores.json.complete` adalah satu-satunya
  otoritas kelengkapan; run tidak lengkap dilaporkan parsial.
- Token HF dibaca dari Kaggle secret `HF_TOKEN`, env `HF_TOKEN`, atau file
  input privat `/kaggle/input/**/hf_token.txt`; token **tidak pernah
  dicetak/di-commit/di-embed**. Ketentuan HLE (`cais/hle`) harus diterima
  manual di browser dengan akun yang sama; sel verifikasi memeriksa metadata
  file gated terpin, bukan metadata repo.
- Jangan mengarang hasil; semua laporan dibaca dari artefak nyata di
  `/kaggle/working`/workspace. Latensi T4 Kaggle tidak sebanding dengan gate
  RTX PRO 6000.

**Urutan bagian:** (1) batas & pendahuluan; (2) preflight 2×T4/RAM/disk/
versi + pemilihan workspace; (3) instalasi kit terpin + `laya==0.7.0`;
(4) autentikasi HF + preflight metadata file gated HLE; (5) tulis adapter +
helper dari sumber tersemat dan cocokkan SHA-256; (6) unduh/verifikasi
snapshot model; (7) uji asap sintetis 3 baris melalui 2 rank + merge;
(8) rebuild/import/verifikasi ketat suite 0.3; (9) sampel-100 → 20 baris
(opsional, 2 rank); (10) run penuh publik 0.3 2 rank + merge + skor dengan
deadline internal; (11) laporan jujur + catatan run; (12) kemas artefak ke
tarball di `/kaggle/working`; (13) ringkasan akhir.
"""),
    md("""## 2. Preflight 2×T4, RAM, disk, workspace, dan versi

Memilih workspace besar otomatis di antara `/kaggle/tmp`, `/tmp`, dan
`/kaggle/working` berdasarkan ruang kosong (butuh ≥40 GB untuk rebuild suite
~7 GB unduhan + ~17 GB kerja + model). Artefak akhir dan tarball hanya
ditulis di `/kaggle/working`. PyTorch Kaggle dipin `2.11.0+cu130` (image yang
sama dengan notebook FT/A1); sel ini gagal loud bila GPU bukan tepat 2×T4
atau versi torch berbeda.
"""),
    code("""import base64
import collections
import gzip
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import json
import os
import shutil
import signal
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

WORKING = Path("/kaggle/working")
if not WORKING.is_dir() or not os.access(str(WORKING), os.W_OK):
    raise RuntimeError(f"/kaggle/working tidak ada/tidak writable: {WORKING}")
WORKSPACE_MIN_FREE_GB = 40.0
_ws_candidates = []
print("pemeriksaan ruang kosong workspace:")
for _cand in (Path("/kaggle/tmp"), Path("/tmp"), WORKING):
    if not _cand.is_dir():
        print("  kandidat", _cand, "tidak ada")
        continue
    _du = shutil.disk_usage(str(_cand))
    _free_gb = _du.free / 1e9
    _probe = _cand / ".jev-write-probe"
    _writable = True
    try:
        _probe.write_text("ok", encoding="utf-8")
        _probe.unlink()
    except Exception:
        _writable = False
    print(f"  kandidat {_cand}: free={_free_gb:.1f} GB total={_du.total / 1e9:.1f} GB writable={_writable}")
    if _writable:
        _ws_candidates.append((_free_gb, _cand))
if not _ws_candidates:
    raise RuntimeError("tidak ada kandidat workspace writable")
_ws_candidates.sort(key=lambda item: item[0], reverse=True)
if _ws_candidates[0][0] < WORKSPACE_MIN_FREE_GB:
    raise RuntimeError(
        f"ruang kosong workspace terbaik {_ws_candidates[0][0]:.1f} GB < {WORKSPACE_MIN_FREE_GB} GB"
    )
WORKSPACE = _ws_candidates[0][1]
ROOT = WORKSPACE / "jev-decision-index-work"
print("workspace dipilih:", WORKSPACE, f"(free={_ws_candidates[0][0]:.1f} GB)")
print("root kerja:", ROOT)

KIT_URL = "https://github.com/apolinario/decision-index.git"
KIT_COMMIT = "9eb2dbe2a358004c8782c66e40a83ac07b953fec"
MODEL_REPO = "keinan21/next-laya"
MODEL_REVISION = "11c55a83a8f7c8552911e27071a0be7d75eac527"
WEIGHTS_SHA256 = "85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f"
WEIGHTS_BYTES = 287471824
ENCODER_REPO = "RikkaBotan/NexteraBERTv2-base"
ENCODER_REVISION = "4c7e93dfc8480cfd9e1d91e8070866242ea0da9c"
LAYA_VERSION = "0.7.0"
LAYA_WHEEL_SHA256 = "628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7"
EXPECTED_TORCH = "2.11.0+cu130"
SUITE_EDITION = "0.3"
KIT_DIR = ROOT / "decision-index"
MODEL_DIR = ROOT / "models" / "next-laya"
SUITE_DIR = ROOT / "suite-0.3"
WORK_DIR = ROOT / "work"
RUNS_DIR = ROOT / "runs"
PROOFS_DIR = RUNS_DIR / "proofs"
LOG_DIR = ROOT / "logs"
NOTES_PATH = WORKING / "run-notes.md"
for _p in (ROOT, ROOT / "models", RUNS_DIR, PROOFS_DIR, LOG_DIR):
    _p.mkdir(parents=True, exist_ok=True)
for _p in (str(ROOT), str(KIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
ENV = os.environ.copy()
_old_pp = ENV.get("PYTHONPATH", "")
ENV["PYTHONPATH"] = f"{ROOT}:{KIT_DIR}" + (f":{_old_pp}" if _old_pp else "")
ENV["HF_HUB_DISABLE_XET"] = "1"
ENV["JEV_KIT_DIR"] = str(KIT_DIR)

_TOCT = shutil.which("torchrun")
TORCHRUN_CMD = [_TOCT] if _TOCT else [sys.executable, "-m", "torch.distributed.run"]
print("torchrun:", TORCHRUN_CMD)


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


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_jsonl(path):
    rows = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    os.replace(tmp, target)


def run_cmd(cmd, check=True, env=None, cwd=None, log_path=None, timeout=None):
    cmd = [str(x) for x in cmd]
    print("+", " ".join(cmd), flush=True)
    _env = env or ENV
    timed_out = False
    if log_path is None:
        try:
            result = subprocess.run(
                cmd, text=True, env=_env, cwd=str(cwd or ROOT), timeout=timeout
            )
            rc = int(result.returncode)
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = 124
    else:
        logp = Path(log_path)
        logp.parent.mkdir(parents=True, exist_ok=True)
        with logp.open("a", encoding="utf-8") as lf:
            lf.write(f"\\n=== {datetime.now(timezone.utc).isoformat()} ===\\n")
            lf.write("+ " + " ".join(cmd) + "\\n")
            lf.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(cwd or ROOT),
                env=_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

            def _pump():
                if proc.stdout is None:
                    return
                for line in proc.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    lf.write(line)
                    lf.flush()

            pump = threading.Thread(target=_pump, daemon=True)
            pump.start()
            try:
                rc = int(proc.wait(timeout=timeout))
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = 124
                print("TIMEOUT proses; menghentikan process group...", flush=True)
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
                try:
                    proc.wait(timeout=30)
                except Exception:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                    proc.wait()
            pump.join(timeout=30)
            if proc.stdout is not None:
                proc.stdout.close()
    if timed_out:
        print(f"TIMEOUT setelah {timeout} detik: {' '.join(cmd)}", flush=True)
        if check:
            raise RuntimeError(f"command timeout setelah {timeout} detik: {' '.join(cmd)}")
        return rc, True
    if rc != 0:
        if check:
            raise RuntimeError(f"command gagal rc={rc}: {' '.join(cmd)}")
    return rc, False


def combine_rank_meta(run_dir, merged_verified=False):
    run_dir = Path(run_dir)
    envs = {}
    statuses = {}
    for rank in (0, 1):
        ep = run_dir / f"rank{rank}" / "environment.json"
        sp = run_dir / f"rank{rank}" / "status.json"
        if ep.is_file():
            envs[rank] = load_json(ep)
        if sp.is_file():
            statuses[rank] = load_json(sp)
    if not envs:
        return None
    combined_env = {
        "mode": "torchrun_two_gpu",
        "world_size": 2,
        "ranks": {str(k): v for k, v in envs.items()},
        "rank0": envs.get(0),
        "rank1": envs.get(1),
    }
    if 0 in envs:
        for key in (
            "model_source",
            "latency",
            "torch",
            "transformers",
            "cuda_version",
            "cuda_available",
            "device",
            "frozen_corpus_sha256",
        ):
            if key in envs[0]:
                combined_env[key] = envs[0][key]
    atomic_write_json(run_dir / "environment.json", combined_env)
    events = [statuses.get(rank, {}).get("event") for rank in (0, 1)]
    complete = (
        bool(merged_verified)
        and len(envs) == 2
        and len(statuses) == 2
        and all(event == "complete" for event in events)
    )
    combined_status = {
        "mode": "torchrun_two_gpu",
        "world_size": 2,
        "event": "complete" if complete else "partial",
        "merged_verified": bool(merged_verified),
        "ranks": {str(k): v for k, v in statuses.items()},
        "rank0": statuses.get(0),
        "rank1": statuses.get(1),
    }
    atomic_write_json(run_dir / "status.json", combined_status)
    return combined_env


print("UTC:", datetime.now(timezone.utc).isoformat(timespec="seconds"))
print("python:", sys.version.replace("\\n", " "))
print("executable:", sys.executable)
run_cmd(["nvidia-smi"], check=False)
try:
    import torch
except Exception as exc:
    raise RuntimeError("torch tidak dapat diimpor di runtime ini") from exc
if str(torch.__version__) != EXPECTED_TORCH:
    raise RuntimeError(
        f"torch {torch.__version__!r} != pin {EXPECTED_TORCH!r}; hentikan (jangan ganti torch)"
    )
if not torch.cuda.is_available():
    raise RuntimeError("CUDA tidak tersedia; notebook ini wajib 2xT4 CUDA")
GPU_COUNT = int(torch.cuda.device_count())
GPU_NAMES = [str(torch.cuda.get_device_name(i)) for i in range(GPU_COUNT)]
print("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| gpu_count:", GPU_COUNT, "| names:", GPU_NAMES)
if GPU_COUNT != 2:
    raise RuntimeError(f"wajib tepat 2 GPU T4; terdeteksi {GPU_COUNT}; TIDAK ADA fallback 1 GPU")
if any("T4" not in name for name in GPU_NAMES):
    raise RuntimeError(f"wajib 2x Tesla T4; terdeteksi {GPU_NAMES}")
GPU_PREFLIGHT = {
    "device_count": GPU_COUNT,
    "device_names": GPU_NAMES,
    "torch": str(torch.__version__),
    "cuda_version": str(torch.version.cuda),
    "expected_torch": EXPECTED_TORCH,
}
atomic_write_json(ROOT / "gpu-preflight.json", GPU_PREFLIGHT)
print("GPU preflight OK:", json.dumps(GPU_PREFLIGHT, ensure_ascii=False))

_disk = shutil.disk_usage(str(WORKSPACE))
_free_gb = _disk.free / 1e9
_total_ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"disk workspace {WORKSPACE}: free={_free_gb:.1f} GB total={_disk.total / 1e9:.1f} GB")
print(f"RAM: {_total_ram_gb:.1f} GB")
if _free_gb < WORKSPACE_MIN_FREE_GB:
    raise RuntimeError(f"ruang kosong {WORKSPACE} {_free_gb:.1f} GB < {WORKSPACE_MIN_FREE_GB} GB")
if _total_ram_gb < 12.0:
    raise RuntimeError(f"RAM {_total_ram_gb:.1f} GB < 12 GB")
run_cmd(["df", "-h", str(WORKSPACE), str(WORKING)], check=False)
run_cmd(["free", "-h"], check=False)

TRACKED_PACKAGES = ("torch", "transformers", "safetensors", "huggingface_hub", "numpy", "laya", "decision-index")
BEFORE_VERSIONS = {name: package_version(name) for name in TRACKED_PACKAGES}
print("versi sebelum instalasi kit:", json.dumps(BEFORE_VERSIONS, ensure_ascii=False, sort_keys=True))
"""),
    md("""## 3. Instalasi kit Decision Index terpin + `laya==0.7.0` (wheel terpreservasi)

Kebijakan instalasi sama dengan notebook 07: kit di-checkout tepat pada commit
`9eb2dbe2a358004c8782c66e40a83ac07b953fec` (merge v0.3, 2026-10-07; sebelum
perubahan builder SGD `2d7791c` pasca-freeze yang membuat rebuild tidak
byte-identik dengan suite beku — isu upstream #274; lihat amendemen
`docs/06-sota-hardening-protocol.md` §13), dipasang editable dengan ekstra
`[transformers,rebuild]`. Karena `laya==0.7.0` dihapus dari PyPI pada
2026-12-29 (hanya 0.7.1 yang tersisa), `laya 0.7.0` dipasang dari wheel resmi
terpreservasi di dataset `next-laya-laya-wheel` dengan verifikasi SHA-256
`628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`
(amendemen pra-run `docs/06-sota-hardening-protocol.md` §11). Torch Kaggle
tidak boleh berubah; sebelum/sesudah dipin dan dicek loud. Semua versi
dicatat untuk `versions.json`.
"""),
    code("""if not (KIT_DIR / ".git").exists():
    if KIT_DIR.exists():
        raise RuntimeError(f"{KIT_DIR} ada tetapi bukan checkout git; bersihkan manual")
    run_cmd(["git", "clone", "-q", KIT_URL, str(KIT_DIR)], cwd=ROOT)
run_cmd(["git", "-C", str(KIT_DIR), "fetch", "-q", "origin", KIT_COMMIT], cwd=ROOT, check=False)
run_cmd(["git", "-C", str(KIT_DIR), "checkout", "-q", KIT_COMMIT], cwd=ROOT)
KIT_HEAD = subprocess.check_output(
    ["git", "-C", str(KIT_DIR), "rev-parse", "HEAD"], text=True
).strip()
if KIT_HEAD != KIT_COMMIT:
    raise RuntimeError(f"kit HEAD {KIT_HEAD} != pin {KIT_COMMIT}")
print("kit HEAD:", KIT_HEAD)
ENV["JEV_KIT_COMMIT"] = KIT_HEAD
os.environ["JEV_KIT_COMMIT"] = KIT_HEAD

_before_pip = {name: package_version(name) for name in TRACKED_PACKAGES}
run_cmd([sys.executable, "-m", "pip", "install", "-q", "-e", f"{KIT_DIR}[transformers,rebuild]"], cwd=ROOT)
_LAYA_WHEEL_NAME = f"laya-{LAYA_VERSION}-py3-none-any.whl"
_wheel_hits = []
for _pat in (f"*/{_LAYA_WHEEL_NAME}", f"datasets/*/*/{_LAYA_WHEEL_NAME}", f"*/*/{_LAYA_WHEEL_NAME}"):
    _wheel_hits += list(Path("/kaggle/input").glob(_pat))
_wheel_hits = sorted(set(p for p in _wheel_hits if p.is_file()))
if len(_wheel_hits) != 1:
    raise RuntimeError(f"wheel {_LAYA_WHEEL_NAME} harus tepat 1 di /kaggle/input; ditemukan {_wheel_hits}")
LAYA_WHEEL = _wheel_hits[0]
_laya_wheel_sha = sha256_file(LAYA_WHEEL)
if _laya_wheel_sha != LAYA_WHEEL_SHA256:
    raise RuntimeError(f"sha256 wheel laya {_laya_wheel_sha} != pin {LAYA_WHEEL_SHA256}")
print("laya wheel:", LAYA_WHEEL, "sha256:", _laya_wheel_sha)
run_cmd([sys.executable, "-m", "pip", "install", "-q", str(LAYA_WHEEL)], cwd=ROOT)
_after_pip = {name: package_version(name) for name in TRACKED_PACKAGES}
print("versi sesudah instalasi kit:", json.dumps(_after_pip, ensure_ascii=False, sort_keys=True))
if _before_pip.get("torch") != EXPECTED_TORCH or _after_pip.get("torch") != EXPECTED_TORCH:
    raise RuntimeError(
        f"torch berubah/tidak pin: sebelum={_before_pip.get('torch')!r} "
        f"sesudah={_after_pip.get('torch')!r} pin={EXPECTED_TORCH!r}"
    )
# KIT_DIR sudah masuk sys.path sejak sel awal saat direktori belum ada; CPython
# meng-cache entri itu sebagai None di sys.path_importer_cache sehingga import
# setelah clone tetap gagal. Bersihkan cache lalu pastikan path ada.
import importlib as _importlib
_kd = str(KIT_DIR)
if _kd not in sys.path:
    sys.path.insert(0, _kd)
sys.path_importer_cache.pop(_kd, None)
sys.path_importer_cache.pop(str(ROOT), None)
_importlib.invalidate_caches()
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
    "laya_wheel": str(LAYA_WHEEL),
    "laya_wheel_sha256": _laya_wheel_sha,
    "before_pip": _before_pip,
    "after_pip": _after_pip,
    "torch": str(torch.__version__),
    "torch_cuda": str(torch.version.cuda),
    "gpu_names": GPU_NAMES,
    "gpu_count": GPU_COUNT,
    "python": sys.version.split()[0],
    "transformers": package_version("transformers"),
    "safetensors": package_version("safetensors"),
    "huggingface_hub": package_version("huggingface_hub"),
    "numpy": package_version("numpy"),
}
print("kit:", _kit_file, "| laya:", _laya_version, "| transformers:", INSTALL_INFO["transformers"])
"""),
    md("""## 4. Autentikasi Hugging Face + preflight metadata file gated HLE

Token dibaca hanya dari Kaggle secret `HF_TOKEN`, env `HF_TOKEN`, atau file
input privat `/kaggle/input/**/hf_token.txt`; token **tidak pernah dicetak**
dan tidak di-embed di notebook/repo. Dataset HLE (`cais/hle`) gated: terima
ketentuannya di browser dengan akun yang sama. Verifikasi memakai metadata
file parquet terpin (`get_hf_file_metadata` + `hf_hub_url`), bukan metadata
repo, sehingga akses file gated benar-benar diuji. Sel gagal loud bila token
atau akses belum aktif.
"""),
    code("""from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, login, whoami

token = None
try:
    from kaggle_secrets import UserSecretsClient

    try:
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        token = None
except Exception:
    token = None
if not token:
    token = os.environ.get("HF_TOKEN")
if not token:
    _token_hits = []
    _inp_root = Path("/kaggle/input")
    if _inp_root.is_dir():
        try:
            _token_hits = sorted(p for p in _inp_root.rglob("hf_token.txt") if p.is_file())
        except Exception:
            _token_hits = []
    if _token_hits:
        _raw_tok = _token_hits[0].read_text(encoding="utf-8").strip().split()
        token = _raw_tok[0] if _raw_tok else None
if not token or not str(token).strip():
    raise RuntimeError(
        "HF_TOKEN tidak ditemukan; pasang Kaggle secret HF_TOKEN atau attach input privat "
        "berisi hf_token.txt (token tidak boleh di-hardcode/embed)"
    )
token = str(token).strip()
os.environ["HF_TOKEN"] = token
ENV["HF_TOKEN"] = token
login(token=token, add_to_git_credential=False)
_me = whoami(token=token)
print("login HF sebagai:", _me.get("name") or _me.get("email") or "(nama tidak tersedia)")

print("LANGKAH MANUAL WAJIB HLE:")
print("1) Buka https://huggingface.co/datasets/cais/hle di browser.")
print("2) Login dengan akun yang sama dan terima ketentuan akses HLE.")
print("3) Jalankan ulang sel ini setelah ketentuan diterima; verifikasi di bawah harus lolos.")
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
    md("""## 5. Tulis adapter + helper dari sumber tersemat; cocokkan SHA-256

Sumber `scripts/jev_next_laya_engine.py` dan `scripts/jev_kaggle_two_gpu.py`
disematkan sebagai base64; SHA-256 literal dihitung builder dari file aktual.
Sel menulis keduanya ke workspace, memeriksa SHA-256, `py_compile`, lalu
mengimpor modul untuk memastikan `NextLayaEngine` dan helper 2-rank tersedia.
Adapter menerima `device=cuda:<index>` agar rank 0/1 memakai GPU berbeda.
"""),
    code("""ADAPTER_SHA256 = "__ADAPTER_SHA__"
ADAPTER_B64 = __ADAPTER_B64__
HELPER_SHA256 = "__HELPER_SHA__"
HELPER_B64 = __HELPER_B64__
ADAPTER_PATH = ROOT / "jev_next_laya_engine.py"
HELPER_PATH = ROOT / "jev_kaggle_two_gpu.py"
_adapter_raw = base64.b64decode(ADAPTER_B64, validate=True)
_helper_raw = base64.b64decode(HELPER_B64, validate=True)
if hashlib.sha256(_adapter_raw).hexdigest() != ADAPTER_SHA256:
    raise RuntimeError("SHA-256 adapter tersemat != literal")
if hashlib.sha256(_helper_raw).hexdigest() != HELPER_SHA256:
    raise RuntimeError("SHA-256 helper tersemat != literal")
ADAPTER_PATH.write_bytes(_adapter_raw)
HELPER_PATH.write_bytes(_helper_raw)
for _p, _want in ((ADAPTER_PATH, ADAPTER_SHA256), (HELPER_PATH, HELPER_SHA256)):
    if sha256_file(_p) != _want:
        raise RuntimeError(f"SHA-256 file tidak cocok: {_p}")
    import py_compile

    py_compile.compile(str(_p), doraise=True)
print("adapter:", ADAPTER_PATH, "sha256:", ADAPTER_SHA256)
print("helper:", HELPER_PATH, "sha256:", HELPER_SHA256)

_spec = importlib.util.spec_from_file_location("jev_next_laya_engine", ADAPTER_PATH)
if _spec is None or _spec.loader is None:
    raise RuntimeError("gagal membuat import spec adapter")
ADAPTER_MODULE = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ADAPTER_MODULE)
if not hasattr(ADAPTER_MODULE, "NextLayaEngine"):
    raise RuntimeError("NextLayaEngine tidak ditemukan di adapter")
_hspec = importlib.util.spec_from_file_location("jev_kaggle_two_gpu", HELPER_PATH)
if _hspec is None or _hspec.loader is None:
    raise RuntimeError("gagal membuat import spec helper")
HELPER_MODULE = importlib.util.module_from_spec(_hspec)
_hspec.loader.exec_module(HELPER_MODULE)
if not hasattr(HELPER_MODULE, "merge_rank_outputs") or not hasattr(HELPER_MODULE, "make_shard_keep"):
    raise RuntimeError("fungsi helper 2-rank tidak ditemukan")
print("adapter dan helper berhasil dikompilasi/diimpor")
"""),
    md("""## 6. Unduh snapshot model terpin + verifikasi bobot/config/tokenizer

Snapshot `keinan21/next-laya` pada revisi tetap
`11c55a83a8f7c8552911e27071a0be7d75eac527` diunduh ke workspace, lalu
diverifikasi: ukuran + SHA-256 `model.safetensors` (287.471.824 byte;
`85f24b4c...eae06f`), field terkunci `rl_agent_config.json`, token spesial
tokenizer, dan hash file kode remote encoder. File remote encoder dicetak
untuk ditinjau sebelum kode dipercaya dijalankan; jangan lanjut bila hash/
nama file tidak sesuai harapan.
"""),
    code("""from huggingface_hub import HfApi, snapshot_download
from transformers import AutoTokenizer

_model_info = HfApi(token=token).model_info(MODEL_REPO, revision=MODEL_REVISION)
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
    md("""## 7. Uji asap sintetis 3 baris melalui 2 rank + merge

Tiga baris sintetis (choice, noul, overlong >512 token). Dijalankan melalui
`torchrun --standalone --nproc_per_node=2 helper.py shard` lalu `merge`.
Hasil yang diharapkan: 2 `ok` + 1 `unsupported` (`state_truncated`);
`raw_output` ada pada hasil non-compact; respons `ok` lolos `validate`;
proof kedua rank ada dengan device berbeda; merged `results.jsonl` terverifikasi.
Perintah dijalankan ulang untuk membuktikan resume idempoten.
"""),
    code("""ENGINE_OPTIONS = {
    "checkpoint": str(MODEL_DIR),
    "revision": MODEL_REVISION,
    "batch_size": 16,
    "amp": True,
}
SMOKE_ROWS = ROOT / "smoke.jsonl"
SMOKE_DIR = RUNS_DIR / "next-laya-smoke"
SMOKE_PROOF_DIR = PROOFS_DIR / "smoke"
SMOKE_LOG = LOG_DIR / "smoke.log"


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

_smoke_shard_cmd = [
    *TORCHRUN_CMD, "--standalone", "--nproc_per_node=2", str(HELPER_PATH), "shard",
    "--rows", str(SMOKE_ROWS),
    "--out-dir", str(SMOKE_DIR),
    "--proof-out", str(SMOKE_PROOF_DIR),
    "--engine-options-json", json.dumps(ENGINE_OPTIONS, separators=(",", ":")),
    "--no-compact",
]
_smoke_merge_cmd = [
    sys.executable, str(HELPER_PATH), "merge",
    "--rows", str(SMOKE_ROWS),
    "--out-dir", str(SMOKE_DIR),
    "--proof-out", str(SMOKE_PROOF_DIR),
]
run_cmd(_smoke_shard_cmd, cwd=ROOT, log_path=SMOKE_LOG)
run_cmd(_smoke_merge_cmd, cwd=ROOT, log_path=SMOKE_LOG)

from decision_index.engines import validate as kit_validate

_smoke_results_path = SMOKE_DIR / "results.jsonl"
_smoke_results = load_jsonl(_smoke_results_path)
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

_smoke_ranks = load_json(SMOKE_DIR / "eval-ranks.json")
if _smoke_ranks.get("verified") is not True:
    raise RuntimeError(f"eval-ranks smoke tidak verified: {_smoke_ranks}")
if _smoke_ranks.get("device_indices") != [0, 1]:
    raise RuntimeError(f"distinct device indices bukan [0,1]: {_smoke_ranks.get('device_indices')}")
if len(_smoke_ranks.get("proofs", [])) != 2:
    raise RuntimeError("proof rank smoke tidak lengkap")
for _proof in _smoke_ranks["proofs"]:
    if float(_proof.get("peak_allocated_mb", 0.0)) <= 0.0:
        raise RuntimeError(f"peak_allocated_mb bukan >0: {_proof}")
    if int(_proof.get("rows", 0)) <= 0:
        raise RuntimeError(f"rank smoke tidak memproses baris: {_proof}")

_env_obj = combine_rank_meta(SMOKE_DIR, merged_verified=True)
if _env_obj is None:
    raise RuntimeError("environment.json rank smoke hilang")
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
for _k in ("torch", "transformers", "cuda_version", "cuda_available", "frozen_corpus_sha256"):
    if _k not in _env_obj:
        raise RuntimeError(f"environment.json tidak punya field {_k}")
_status_obj = load_json(SMOKE_DIR / "status.json")
if _status_obj.get("event") != "complete":
    raise RuntimeError(f"status.json smoke bukan complete: {_status_obj}")

_lines_before = len(_smoke_results_path.read_text(encoding="utf-8").splitlines())
run_cmd(_smoke_shard_cmd, cwd=ROOT, log_path=SMOKE_LOG)
run_cmd(_smoke_merge_cmd, cwd=ROOT, log_path=SMOKE_LOG)
_smoke_after = load_jsonl(_smoke_results_path)
if len(_smoke_after) != _lines_before or len(_smoke_after) != 3:
    raise RuntimeError(f"resume smoke menulis baris baru: {_lines_before} -> {len(_smoke_after)}")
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
    "two_rank_verified": True,
    "device_indices": _smoke_ranks.get("device_indices"),
    "device_names": _smoke_ranks.get("device_names"),
}
atomic_write_json(SMOKE_DIR / "smoke-checks.json", SMOKE_CHECK)
print("smoke PASS:", json.dumps(SMOKE_CHECK, ensure_ascii=False))
"""),
    md("""## 8. Rebuild/import suite publik 0.3 + verifikasi ketat hash

Rebuild suite publik edisi 0.3 dari sumber terpin membutuhkan unduhan sekitar
7 GB dan ruang kerja sekitar 17 GB; HLE harus sudah lolos preflight bagian 4.
Setelah import ke workspace `suite-0.3`, verifikasi ketat lewat Python
`Suite(str(SUITE_DIR), "0.3").verify(strict=True)`; CLI `suite verify` tidak
strict. Suite tidak pernah diunggah/diredistribusikan.
"""),
    code("""run_cmd(
    [sys.executable, "-m", "decision_index", "suite", "rebuild",
     "--edition", SUITE_EDITION, "--work", str(WORK_DIR)],
    cwd=KIT_DIR, log_path=LOG_DIR / "suite-rebuild.log",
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
    cwd=KIT_DIR, log_path=LOG_DIR / "suite-rebuild.log",
)
from decision_index.suite.io import Suite

suite = Suite(str(SUITE_DIR), SUITE_EDITION)
SUITE_VERIFY = suite.verify(strict=True)
if not SUITE_VERIFY.get("match"):
    raise RuntimeError(f"verifikasi ketat suite gagal: {SUITE_VERIFY}")
atomic_write_json(ROOT / "suite-verify.json", SUITE_VERIFY)
print("suite 0.3 lolos verifikasi ketat:", json.dumps(SUITE_VERIFY, ensure_ascii=False))
"""),
    md("""## 9. Sampel-100 → 20 baris pertama melalui 2 rank (opsional)

`RUN_SAMPLE20=True` mengambil sampel stratifikasi 100 baris (seed kit
`20260919`), menjalankan 20 baris pertama dengan helper 2-rank secara compact
(tanpa `payload`/`raw_output`), lalu merge terverifikasi. Sampel **tidak
di-skorkan sebagai lengkap** dan bukan klaim benchmark.
"""),
    code("""RUN_SAMPLE20 = True
SAMPLE_ROWS = ROOT / "sample-100.jsonl.gz"
SAMPLE_RUN_DIR = RUNS_DIR / "next-laya-sample20"
SAMPLE_PROOF_DIR = PROOFS_DIR / "sample20"
SAMPLE_LOG = LOG_DIR / "sample20.log"
if RUN_SAMPLE20:
    run_cmd(
        [sys.executable, "-m", "decision_index", "suite", "sample",
         "--edition", SUITE_EDITION, "--dir", str(SUITE_DIR),
         "--n", "100", "--seed", "20260919", "--out", str(SAMPLE_ROWS)],
        cwd=KIT_DIR, log_path=SAMPLE_LOG,
    )
    _sample_shard_cmd = [
        *TORCHRUN_CMD, "--standalone", "--nproc_per_node=2", str(HELPER_PATH), "shard",
        "--rows", str(SAMPLE_ROWS), "--limit", "20",
        "--out-dir", str(SAMPLE_RUN_DIR),
        "--proof-out", str(SAMPLE_PROOF_DIR),
        "--engine-options-json", json.dumps(ENGINE_OPTIONS, separators=(",", ":")),
        "--compact",
    ]
    run_cmd(_sample_shard_cmd, cwd=ROOT, log_path=SAMPLE_LOG)
    run_cmd(
        [sys.executable, str(HELPER_PATH), "merge",
         "--rows", str(SAMPLE_ROWS), "--limit", "20",
         "--out-dir", str(SAMPLE_RUN_DIR),
         "--proof-out", str(SAMPLE_PROOF_DIR)],
        cwd=ROOT, log_path=SAMPLE_LOG,
    )
    _sample_results = load_jsonl(SAMPLE_RUN_DIR / "results.jsonl")
    _sample_counts = collections.Counter(r["status"] for r in _sample_results)
    if len(_sample_results) != 20:
        raise RuntimeError(f"sample20 harus 20 baris, got {len(_sample_results)}")
    for _row in _sample_results:
        if "payload" in _row or "raw_output" in _row:
            raise RuntimeError("sample20 harus compact (tanpa payload/raw_output)")
    _sample_ranks = load_json(SAMPLE_RUN_DIR / "eval-ranks.json")
    if _sample_ranks.get("verified") is not True:
        raise RuntimeError("eval-ranks sample20 tidak verified")
    combine_rank_meta(SAMPLE_RUN_DIR, merged_verified=True)
    print("sample20 baris:", len(_sample_results), "counts:", dict(_sample_counts))
    print("sample20 selesai; tidak di-skorkan sebagai lengkap")
else:
    print("RUN_SAMPLE20=False; sampel dilewati")
"""),
    md("""## 10. Run penuh publik 0.3 di 2×T4: shard + merge + skor

Seluruh public suite 0.3 (140.178 request scoreable bila lengkap: 109.759 base
+ 30.419 tambahan) dijalankan **paralel 2 rank** via
`torchrun --standalone --nproc_per_node=2 helper.py shard --compact`, lalu
`helper.py merge` memverifikasi disjoint/kelengkapan sebelum `score`.
Resume memakai rank output yang ada; sel yang sama dapat dijalankan ulang
setelah interupsi. Deadline internal 9 jam (dari start pertama yang
dipersistensi): bila tercapai, run ditandai parsial dan hasil parsial
dipertahankan. Tidak ada unggahan/papan peringkat/suite privat dan tidak ada
flag fresh.
"""),
    code("""FULL_RUN_DIR = RUNS_DIR / "next-laya-0.3"
FULL_PROOF_DIR = PROOFS_DIR / "full"
FULL_LOG = LOG_DIR / "next-laya-0.3-shard.log"
FULL_SCORE_LOG = LOG_DIR / "next-laya-0.3-score.log"
FULL_ARTIFACTS = (
    "results.jsonl",
    "environment.json",
    "status.json",
    "scores.json",
    "benchmark-summary.json",
    "index.json",
    "eval-ranks.json",
)
MAX_FULL_SECONDS = 9 * 3600
FULL_RUN_DIR.mkdir(parents=True, exist_ok=True)
_started_file = FULL_RUN_DIR / "run-started.json"
if _started_file.is_file():
    _run_started_epoch = float(load_json(_started_file).get("started_epoch"))
else:
    _run_started_epoch = time.time()
    atomic_write_json(_started_file, {
        "started_epoch": _run_started_epoch,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
_remaining = MAX_FULL_SECONDS - (time.time() - _run_started_epoch)
print(f"deadline internal penuh: {MAX_FULL_SECONDS}s; sisa={_remaining:.1f}s")
FULL_MERGED_VERIFIED = False
FULL_PARTIAL_REASON = None
if _remaining <= 0:
    FULL_PARTIAL_REASON = "deadline internal 9 jam sudah tercapai sebelum shard dimulai"
    print("PARSIAL:", FULL_PARTIAL_REASON)
    atomic_write_json(FULL_RUN_DIR / "deadline-partial.json", {
        "reason": FULL_PARTIAL_REASON,
        "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    })
else:
    _full_shard_cmd = [
        *TORCHRUN_CMD, "--standalone", "--nproc_per_node=2", str(HELPER_PATH), "shard",
        "--suite-dir", str(SUITE_DIR), "--edition", SUITE_EDITION,
        "--out-dir", str(FULL_RUN_DIR),
        "--proof-out", str(FULL_PROOF_DIR),
        "--engine-options-json", json.dumps(ENGINE_OPTIONS, separators=(",", ":")),
        "--compact",
    ]
    _shard_rc, _shard_to = run_cmd(
        _full_shard_cmd, check=False, cwd=ROOT, log_path=FULL_LOG, timeout=_remaining
    )
    if _shard_to:
        FULL_PARTIAL_REASON = "timeout internal 9 jam saat shard 2 rank"
        print("PARSIAL:", FULL_PARTIAL_REASON)
        atomic_write_json(FULL_RUN_DIR / "deadline-partial.json", {
            "reason": FULL_PARTIAL_REASON,
            "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    elif _shard_rc != 0:
        print("GAGAL shard 2 rank rc=", _shard_rc, "; hasil parsial dipertahankan untuk resume", flush=True)
        raise RuntimeError(f"shard 2 rank gagal rc={_shard_rc}; lihat {FULL_LOG}")
    else:
        run_cmd(
            [sys.executable, str(HELPER_PATH), "merge",
             "--suite-dir", str(SUITE_DIR), "--edition", SUITE_EDITION,
             "--out-dir", str(FULL_RUN_DIR),
             "--proof-out", str(FULL_PROOF_DIR)],
            cwd=ROOT, log_path=FULL_LOG,
        )
        _full_ranks = load_json(FULL_RUN_DIR / "eval-ranks.json")
        if _full_ranks.get("verified") is not True:
            raise RuntimeError(f"eval-ranks penuh tidak verified: {_full_ranks}")
        FULL_MERGED_VERIFIED = True
        _score_rc, _score_to = run_cmd(
            [sys.executable, "-m", "decision_index", "score",
             "--edition", SUITE_EDITION, "--suite-dir", str(SUITE_DIR),
             "--results", str(FULL_RUN_DIR / "results.jsonl"),
             "--out", str(FULL_RUN_DIR), "--engine", "next-laya"],
            cwd=KIT_DIR, check=False, log_path=FULL_SCORE_LOG,
        )
        if _score_rc != 0 or _score_to:
            print("PERINGATAN: scoring gagal rc=", _score_rc, "timeout=", _score_to)
if (FULL_RUN_DIR / "rank0" / "environment.json").is_file():
    combine_rank_meta(FULL_RUN_DIR, merged_verified=FULL_MERGED_VERIFIED)
print("status verifikasi merge penuh:", FULL_MERGED_VERIFIED)
"""),
    md("""## 11. Laporan jujur dan catatan run

Laporan hanya membaca artefak nyata. `scores.json.complete` adalah satu-satunya
otoritas kelengkapan; tanpa `scores.json` atau bila `complete=False`, status
ditulis **PARSIAL**. Public index bukan Full score; latensi T4 tidak dipakai
untuk klaim gate RTX PRO 6000. Isi catatan manual sebelum packaging; jangan
mengarang angka.
"""),
    code("""if not NOTES_PATH.exists():
    NOTES_PATH.write_text(
        "# Catatan run Next-Laya × Decision Index (Kaggle T4×2, isi manual)\\n\\n"
        "- Tanggal/waktu UTC mulai–selesai:\\n"
        "- Kuota Kaggle proyek yang terpakai / lama sesi:\\n"
        "- GPU/device names dan bukti kedua rank (lihat eval-ranks.json/proof):\\n"
        "- Durasi/penyebab timeout/interupsi/resume (bila ada):\\n"
        "- Apakah deadline internal 9 jam tercapai? status parsial?\\n"
        "- Versi paket/model/kit yang tercatat (lihat versions.json/environment.json):\\n"
        "- Kejadian tak terduga/error/unsupported yang perlu dicatat:\\n"
        "- Catatan lain (jangan menyalin klaim yang tidak didukung artefak):\\n",
        encoding="utf-8",
    )
print("Isi catatan manual di:", NOTES_PATH)
print(NOTES_PATH.read_text(encoding="utf-8"))

FULL_MERGED = FULL_RUN_DIR / "results.jsonl"
FULL_SCORES = FULL_RUN_DIR / "scores.json"
if FULL_MERGED.is_file():
    _report_rows = load_jsonl(FULL_MERGED)
    _report_counts = collections.Counter(r["status"] for r in _report_rows)
    _report_scope = "merged"
else:
    _report_rows = []
    for _rank in (0, 1):
        _rp = FULL_RUN_DIR / f"rank{_rank}" / "results.jsonl"
        if _rp.is_file():
            _report_rows.extend(load_jsonl(_rp))
    _report_counts = collections.Counter(r["status"] for r in _report_rows)
    _report_scope = "partial-rank-files"
print("=" * 72)
print("lingkup hasil penuh:", _report_scope, "| baris terbaca:", len(_report_rows))
print("counts terbaca:", dict(_report_counts))
if FULL_SCORES.is_file():
    _scores = load_json(FULL_SCORES)
    _complete = bool(_scores.get("complete"))
    _suite_meta = _scores.get("suite", {})
    _expected = int(_suite_meta.get("scoreable", 0)) + int(_suite_meta.get("added_requests", 0))
    _completed = _scores.get("completed")
    _pending = None
    if isinstance(_completed, int) and _expected:
        _pending = max(0, _expected - _completed)
    print("STATUS RUN:", "LENGKAP" if _complete else "PARSIAL")
    print("scores.json.complete:", _complete)
    print("completed:", _completed, "| expected scoreable+added:", _expected, "| pending_est:", _pending)
    print("counts (scores.json):", _scores.get("counts"))
    print("counts (results terbaca):", dict(_report_counts))
    print("engine:", _scores.get("engine"), "| edition:", _scores.get("edition") or SUITE_EDITION)
    print("latency_ms (T4 Kaggle; bukan gate RTX PRO 6000):", _scores.get("latency_ms"))
    if _complete:
        print("PUBLIC INDEX LENGKAP (bukan Full score):", _scores.get("decision_index"))
    else:
        print("PUBLIC INDEX PARSIAL (complete=False; bukan skor publik lengkap):", _scores.get("decision_index"))
    print("raw_index:", _scores.get("raw_index"))
    print("scores:", _scores.get("scores"))
    for _area in _scores.get("areas", []):
        print(
            "area:", _area.get("id"), "raw=", _area.get("raw"), "skill=", _area.get("skill"),
            "coverage=", _area.get("coverage"), "n=", _area.get("n"),
        )
    _bsum = FULL_RUN_DIR / "benchmark-summary.json"
    if _bsum.is_file():
        for _b in load_json(_bsum).get("benchmarks", []):
            print(
                "bench:", _b.get("catalog_id"), _b.get("dataset"),
                "requests=", _b.get("requests"), "answered=", _b.get("answered"),
                "unsupported=", _b.get("unsupported"), "errors=", _b.get("errors"),
                "abstained=", _b.get("abstained"), "pending=", _b.get("pending"),
                "metric=", _b.get("metric"), "score=", _b.get("score"),
            )
    if not _complete:
        print("CATATAN: run tidak lengkap; laporkan sebagai PARSIAL dengan counts/cakupan di atas.")
else:
    print("STATUS RUN: PARSIAL (scores.json tidak ada/belum dihitung; bukan hasil lengkap)")
    if FULL_PARTIAL_REASON:
        print("alasan parsial:", FULL_PARTIAL_REASON)
print("=" * 72)
"""),
    md("""## 12. Kemas artefak ke tarball di `/kaggle/working`

Paket memuat adapter + helper + SHA-256, pin kit/model/encoder, `versions.json`,
`suite-verify.json`, hasil smoke sintetis, sample20 compact (bila ada), hasil
penuh compact (`results.jsonl.gz`), `eval-ranks.json` + proof kedua rank,
`environment.json`/`status.json`, skor/ringkasan bila ada, log, catatan, dan
notebook bila ditemukan. **Suite/baris suite, HLE payload, bobot model, dan
file kerja besar tidak dimasukkan.** Hasil penuh/sample wajib compact; bila
memuat `payload`/`raw_output`, packaging menolak. Tarball akhir:
`/kaggle/working/next-laya-jev-decision-index-return.tar.gz`. Workspace besar
dihapus setelah packaging bila berada di bawah `/kaggle/working`. Tidak ada
unggahan otomatis; kembalikan tarball ke `results-summary/v5-jev-decision-index/`.
"""),
    code("""PACKAGE_ROOT = WORKING / "next-laya-jev-decision-index-return"
TARBALL = WORKING / "next-laya-jev-decision-index-return.tar.gz"
if PACKAGE_ROOT.exists():
    if PACKAGE_ROOT.name != "next-laya-jev-decision-index-return" or PACKAGE_ROOT.parent != WORKING:
        raise RuntimeError(f"path package tidak aman: {PACKAGE_ROOT}")
    shutil.rmtree(PACKAGE_ROOT)
PACKAGE_ROOT.mkdir(parents=True, exist_ok=True)
_missing = []


def _add_file(src, rel):
    src = Path(src)
    if not src.is_file():
        _missing.append(str(src))
        return False
    dst = PACKAGE_ROOT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _add_gzip(src, rel):
    src = Path(src)
    if not src.is_file():
        _missing.append(str(src))
        return False
    dst = PACKAGE_ROOT / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as fsrc, gzip.open(dst, "wb", compresslevel=6) as fdst:
        shutil.copyfileobj(fsrc, fdst)
    return True


def _assert_compact_results(path):
    for row in load_jsonl(path):
        if "payload" in row or "raw_output" in row:
            raise RuntimeError(f"{path}: hasil memuat payload/raw_output; menolak packaging non-compact")


for _p, _want in ((ADAPTER_PATH, ADAPTER_SHA256), (HELPER_PATH, HELPER_SHA256)):
    if sha256_file(_p) != _want:
        raise RuntimeError(f"file berubah setelah ditulis: {_p}; ulangi bagian 5")
_add_file(ADAPTER_PATH, "adapter/jev_next_laya_engine.py")
_add_file(HELPER_PATH, "helper/jev_kaggle_two_gpu.py")
(PACKAGE_ROOT / "adapter" / "jev_next_laya_engine.py.sha256").write_text(
    f"{ADAPTER_SHA256}  jev_next_laya_engine.py\\n", encoding="utf-8"
)
(PACKAGE_ROOT / "helper" / "jev_kaggle_two_gpu.py.sha256").write_text(
    f"{HELPER_SHA256}  jev_kaggle_two_gpu.py\\n", encoding="utf-8"
)
(PACKAGE_ROOT / "kit-pin.txt").write_text(f"{KIT_HEAD}\\n{KIT_URL}\\n", encoding="utf-8")
(PACKAGE_ROOT / "versions.json").write_text(
    json.dumps(
        {
            "install_info": INSTALL_INFO,
            "gpu_preflight": GPU_PREFLIGHT,
            "workspace": str(WORKSPACE),
            "before_versions": BEFORE_VERSIONS,
            "model_verify": MODEL_VERIFY,
            "adapter_sha256": ADAPTER_SHA256,
            "helper_sha256": HELPER_SHA256,
            "kernel_versions": {name: package_version(name) for name in TRACKED_PACKAGES},
        },
        indent=2, ensure_ascii=False, sort_keys=True,
    ) + "\\n", encoding="utf-8",
)
_add_file(ROOT / "suite-verify.json", "suite-verify.json")
_add_file(ROOT / "gpu-preflight.json", "gpu-preflight.json")

# Smoke synthetic artifacts (non-compact allowed only for synthetic smoke).
_add_file(SMOKE_ROWS, "smoke/smoke.jsonl")
for _name in (
    "results.jsonl", "environment.json", "status.json", "smoke-checks.json",
    "eval-ranks.json", "proof_rank0.json", "proof_rank1.json",
):
    _add_file(SMOKE_DIR / _name, f"smoke/{_name}")
for _rank in (0, 1):
    _add_file(SMOKE_PROOF_DIR / f"proof_rank{_rank}.json", f"smoke/proof_rank{_rank}.json")

# Optional sample20 (must be compact; never include sample rows/suite rows).
if SAMPLE_RUN_DIR.is_dir() and (SAMPLE_RUN_DIR / "results.jsonl").is_file():
    _assert_compact_results(SAMPLE_RUN_DIR / "results.jsonl")
    _add_file(SAMPLE_RUN_DIR / "results.jsonl", "sample20/results.jsonl")
    for _name in ("environment.json", "status.json", "eval-ranks.json"):
        _add_file(SAMPLE_RUN_DIR / _name, f"sample20/{_name}")
    for _rank in (0, 1):
        _add_file(SAMPLE_PROOF_DIR / f"proof_rank{_rank}.json", f"sample20/proof_rank{_rank}.json")
else:
    _missing.append("sample20 results (RUN_SAMPLE20=False atau belum ada)")

# Full run: prefer verified merged compact results; otherwise preserve partial rank results.
if (FULL_RUN_DIR / "results.jsonl").is_file():
    _assert_compact_results(FULL_RUN_DIR / "results.jsonl")
    _add_gzip(FULL_RUN_DIR / "results.jsonl", "full/results.jsonl.gz")
else:
    _missing.append(str(FULL_RUN_DIR / "results.jsonl"))
    for _rank in (0, 1):
        _rp = FULL_RUN_DIR / f"rank{_rank}" / "results.jsonl"
        if _rp.is_file():
            _assert_compact_results(_rp)
            _add_gzip(_rp, f"full/rank{_rank}/results.jsonl.gz")
for _name in (
    "environment.json", "status.json", "eval-ranks.json", "scores.json",
    "benchmark-summary.json", "index.json", "deadline-partial.json",
):
    _add_file(FULL_RUN_DIR / _name, f"full/{_name}")
for _rank in (0, 1):
    _add_file(FULL_PROOF_DIR / f"proof_rank{_rank}.json", f"full/proof_rank{_rank}.json")
    _add_file(FULL_RUN_DIR / f"rank{_rank}" / "environment.json", f"full/rank{_rank}/environment.json")
    _add_file(FULL_RUN_DIR / f"rank{_rank}" / "status.json", f"full/rank{_rank}/status.json")

for _log in sorted(LOG_DIR.glob("*.log")):
    _add_file(_log, f"logs/{_log.name}")
_add_file(NOTES_PATH, "notes/run-notes.md")

_next_nb = "08-jev-decision-index-kaggle.ipynb"
_nb_candidates = [WORKING / _next_nb, ROOT / _next_nb, ROOT / "notebooks" / _next_nb]
_inp = Path("/kaggle/input")
if _inp.is_dir():
    try:
        _nb_candidates.extend(sorted(_inp.rglob(_next_nb)))
    except Exception:
        pass
_found_nb = next((p for p in _nb_candidates if p.is_file()), None)
if _found_nb is not None:
    _add_file(_found_nb, f"notebook/{_next_nb}")
else:
    _missing.append(f"notebook {_next_nb} (salin ke /kaggle/working/{_next_nb} sebelum packaging)")

# Honest summary derived from artifacts at packaging time.
_pack_summary = {
    "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "kit_commit": KIT_HEAD,
    "model": MODEL_REPO,
    "model_revision": MODEL_REVISION,
    "weights_sha256": WEIGHTS_SHA256,
    "adapter_sha256": ADAPTER_SHA256,
    "helper_sha256": HELPER_SHA256,
    "suite_edition": SUITE_EDITION,
    "gpu_preflight": GPU_PREFLIGHT,
    "full_merged_exists": (FULL_RUN_DIR / "results.jsonl").is_file(),
    "full_scores_exists": (FULL_RUN_DIR / "scores.json").is_file(),
    "full_merged_verified": bool(
        (FULL_RUN_DIR / "eval-ranks.json").is_file()
        and load_json(FULL_RUN_DIR / "eval-ranks.json").get("verified") is True
    ),
    "smoke_rows": 3,
    "smoke_ok": 2,
    "smoke_unsupported": 1,
    "sample20_rows": (len(load_jsonl(SAMPLE_RUN_DIR / "results.jsonl"))
                      if (SAMPLE_RUN_DIR / "results.jsonl").is_file() else None),
    "missing_at_packaging": list(_missing),
}
if (FULL_RUN_DIR / "scores.json").is_file():
    _ps = load_json(FULL_RUN_DIR / "scores.json")
    _pack_summary.update({
        "full_scores_complete": bool(_ps.get("complete")),
        "full_decision_index": _ps.get("decision_index"),
        "full_raw_index": _ps.get("raw_index"),
        "full_completed": _ps.get("completed"),
        "full_counts": _ps.get("counts"),
        "full_index_label": "complete_public_index_not_full_score" if _ps.get("complete") else "partial",
    })
else:
    _pack_summary.update({
        "full_scores_complete": None,
        "full_decision_index": None,
        "full_raw_index": None,
        "full_index_label": "partial_unscored",
    })
atomic_write_json(PACKAGE_ROOT / "return-summary.json", _pack_summary)

_readme = (
    "Next-Laya x Decision Index exploratory external evaluation (Kaggle 2xT4)\\n"
    f"generated_utc: {_pack_summary['generated_utc']}\\n"
    f"kit_commit: {KIT_HEAD}\\n"
    f"model: {MODEL_REPO} @ {MODEL_REVISION}\\n"
    f"weights_sha256: {WEIGHTS_SHA256} ({WEIGHTS_BYTES} bytes)\\n"
    f"adapter_sha256: {ADAPTER_SHA256}\\n"
    f"helper_sha256: {HELPER_SHA256}\\n"
    f"suite_edition: {SUITE_EDITION} (public suite only; suite files and sample rows NOT included)\\n"
    "results: full/results.jsonl.gz is compact (no payload/raw_output);\\n"
    "         smoke/results.jsonl is non-compact synthetic smoke only.\\n"
    "No suite rows, no HLE payload, no work directory, no model weights are included.\\n"
    "Completion authority: full/scores.json.complete; public index is not Full score.\\n"
    "Two-rank proof: full/eval-ranks.json + proofs; no 1-GPU fallback.\\n"
    "No automatic submission; return this tarball to results-summary/v5-jev-decision-index/.\\n"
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
_inv_all = _inventory() + [(
    "MANIFEST.sha256",
    sha256_file(PACKAGE_ROOT / "MANIFEST.sha256"),
    (PACKAGE_ROOT / "MANIFEST.sha256").stat().st_size,
)]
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

# Clean the large working tree only after successful packaging.
try:
    if ROOT.is_dir():
        shutil.rmtree(ROOT, ignore_errors=True)
        print("workspace besar dibersihkan:", ROOT)
except Exception as exc:
    print("peringatan cleanup workspace:", type(exc).__name__, exc)
"""),
    md("""## 13. Ringkasan akhir (jujur dari artefak)

Sel ini hanya menampilkan ringkasan yang ditulis saat packaging dan hash
tarball nyata. Tidak ada klaim di luar isi artefak.
"""),
    code("""_summary_path = WORKING / "next-laya-jev-decision-index-return" / "return-summary.json"
print("=" * 72)
if _summary_path.is_file():
    _summary = load_json(_summary_path)
    print("kit_commit:", _summary.get("kit_commit"))
    print("model:", _summary.get("model"), "@", _summary.get("model_revision"))
    print("adapter_sha256:", _summary.get("adapter_sha256"))
    print("helper_sha256:", _summary.get("helper_sha256"))
    print("gpu_preflight:", _summary.get("gpu_preflight"))
    print("full_merged_exists:", _summary.get("full_merged_exists"))
    print("full_merged_verified:", _summary.get("full_merged_verified"))
    print("full_scores_exists:", _summary.get("full_scores_exists"))
    print("full_scores_complete:", _summary.get("full_scores_complete"))
    print("full_index_label:", _summary.get("full_index_label"))
    if _summary.get("full_decision_index") is not None:
        print("full_decision_index (public index, bukan Full score):", _summary.get("full_decision_index"))
        print("full_raw_index:", _summary.get("full_raw_index"))
        print("full_completed:", _summary.get("full_completed"))
        print("full_counts:", _summary.get("full_counts"))
    else:
        print("public index belum tersedia/tidak lengkap; laporkan PARSIAL")
    print("smoke: rows=3 ok=2 unsupported=1 (synthetic)")
    print("sample20_rows:", _summary.get("sample20_rows"))
    if _summary.get("missing_at_packaging"):
        print("missing_at_packaging:", _summary.get("missing_at_packaging"))
else:
    print("return-summary.json belum ada; jalankan sel packaging bagian 12 dulu")
_tar = WORKING / "next-laya-jev-decision-index-return.tar.gz"
if _tar.is_file():
    print("tarball:", _tar)
    print("tarball_bytes:", _tar.stat().st_size)
    print("tarball_sha256:", sha256_file(_tar))
else:
    print("tarball belum ada:", _tar)
print("Tidak ada unggahan otomatis; kembalikan tarball ke results-summary/v5-jev-decision-index/.")
print("=" * 72)
"""),
]


def build_notebook():
    rendered = []
    for cell in CELLS:
        source = "".join(cell["source"])
        source = (
            source.replace("__ADAPTER_SHA__", ADAPTER_SHA)
            .replace("__ADAPTER_B64__", ADAPTER_B64_LITERAL)
            .replace("__HELPER_SHA__", HELPER_SHA)
            .replace("__HELPER_B64__", HELPER_B64_LITERAL)
        )
        new_cell = dict(cell)
        new_cell["source"] = source.splitlines(keepends=True)
        rendered.append(new_cell)
    return {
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


def _decode_b64_block(source: str, var_name: str) -> bytes:
    """Decode the string literal assigned to ``var_name`` in a code cell."""
    tree = ast.parse(source)
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == var_name
        ):
            value = ast.literal_eval(node.value)
            if not isinstance(value, str):
                raise AssertionError(f"{var_name} is not a string literal")
            return base64.b64decode(value.encode("ascii"), validate=True)
    raise AssertionError(f"assignment to {var_name} not found")


def validate_notebook(nb):
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and nb["cells"]
    code_cells = 0
    for index, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] in ("markdown", "code"), index
        assert cell["metadata"] == {}, index
        assert isinstance(cell["source"], list), index
        if cell["cell_type"] == "code":
            code_cells += 1
            assert cell["execution_count"] is None, index
            assert cell["outputs"] == [], index
            source = "".join(cell["source"])
            neutral = []
            for line in source.splitlines():
                if line.lstrip().startswith(("%", "!")):
                    neutral.append("pass")
                else:
                    neutral.append(line)
            ast.parse("\n".join(neutral), filename=f"cell{index}.py")
    assert code_cells >= 10
    text = json.dumps(nb, ensure_ascii=False)
    for banned in ("--upload", "--fresh", "--strict", "leaderboard", "private suite"):
        assert banned not in text, f"notebook contains forbidden token {banned!r}"
    assert "dataset_info(\"cais/hle\")" not in text
    assert "dataset_info" not in text
    assert "get_hf_file_metadata" in text
    assert "hf_hub_url" in text
    assert "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29" in text
    assert "torchrun" in text
    assert "WORLD_SIZE" in text or "world_size" in text
    assert ADAPTER_SHA in text
    assert HELPER_SHA in text
    embed_cell = next(
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and "ADAPTER_B64 =" in "".join(c["source"])
    )
    assert hashlib.sha256(_decode_b64_block(embed_cell, "ADAPTER_B64")).hexdigest() == ADAPTER_SHA
    assert hashlib.sha256(_decode_b64_block(embed_cell, "HELPER_B64")).hexdigest() == HELPER_SHA
    assert _decode_b64_block(embed_cell, "ADAPTER_B64") == ADAPTER_BYTES
    assert _decode_b64_block(embed_cell, "HELPER_B64") == HELPER_BYTES


def main():
    nb = build_notebook()
    validate_notebook(nb)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", OUT)
    print("adapter sha256", ADAPTER_SHA, "bytes", len(ADAPTER_BYTES))
    print("helper sha256", HELPER_SHA, "bytes", len(HELPER_BYTES))
    print("cells", len(nb["cells"]))


if __name__ == "__main__":
    main()
