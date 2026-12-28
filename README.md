# Next-Laya

Proyek mandiri: membuat **Laya yang lebih ringan dan lebih akurat**.

Next-Laya terpisah dari proyek **Saya** (judol Bahasa Indonesia). Notebook, data,
hasil, dan klaim Next-Laya tidak dicampur dengan Saya; jangan memakai champion Saya
sebagai klaim Next-Laya dan sebaliknya.

## Tujuan

- **Lebih ringan:** kandidat encoder lebih kecil dari Laya 322M. Arm 1 & 2 memakai
  `RikkaBotan/NexteraBERTv2-base` 128,75M + kepala Laya 2 layer = **143,72M** total.
- **Lebih akurat:** target akhir adalah akurasi lebih tinggi daripada baseline Laya
  pada arena keputusan yang sama. Arm 1 adalah diagnostik before/after; arm 2
  membandingkan **arm 1 → arm 2** (skala data). Baseline Laya donor pada split yang
  sama **belum dijalankan**, jadi belum ada klaim "lebih akurat daripada Laya".

## Arena dan aturan

- Arena: **DecisionBank English** (`jgeuter/DecisionBank`, subset
  `DecisionBank-260k`, filter bahasa Inggris), split level family unseen
  (train 83 family, dev 7 family, test 7 family).
- Hanya dataset nyata; laporkan semua angka termasuk regresi, kegagalan, skip, dan
  truncation. Tidak ada cherry-picking.
- Kaggle gratis **2×T4**; run yang diparalelkan wajib benar-benar memakai 2 GPU dan
  gagal loud bila GPU < 2. Effective batch 64 dipertahankan.
- Setiap eksperimen mengubah satu variabel dibanding arm pembanding.
- Bobot/PDF/zip tidak masuk git; artefak lokal ada di `results/`
  (gitignored). Bobot belum boleh dirilis ke HF sebelum audit lisensi DecisionBank
  (campuran lisensi termasuk unknown/non-komersial).

## Status: arm 1 & arm 2 selesai (2×T4); baseline Laya donor belum

### Arm 1 — diagnostik awal, sampel 24.000 baris

Kernel: `muhammadyusufsintara/saya-english-decisionbank-nextera` (nama kernel lama,
T4×2, COMPLETE ±36 menit; artefak mentah/log masih memuat path lama
`/kaggle/working/saya-en-decisionbank` karena dibuat sebelum rename proyek).

| arena | tahap | loss | akurasi | ECE | Brier |
|---|---|---:|---:|---:|---:|
| dev (15.621) | before → after raw | 1,1040 → 0,9152 | 0,3625 → 0,5638 | 0,0261 → 0,0708 | 0,5145 → 0,3960 |
| test (21.399) | before → after raw | 1,1589 → 0,7322 | 0,3399 → **0,6662** | 0,0254 → 0,0450 | 0,5585 → 0,3235 |

Catatan arm 1: regresi `boolq` (0,6151 → 0,5086), kalibrasi suhu fit dev memburuk
di test (ECE 0,0450 → 0,0579), test 33,21% terpotong (`score` 51,96%). Rincian:
[`docs/01-arm-decisionbank-nextera.md`](docs/01-arm-decisionbank-nextera.md).

### Arm 2 — skala data penuh 213.777 baris, resep sama

Kernel: `muhammadyusufsintara/next-laya-arm2-decisionbank-nextera-full` (versi 2,
T4×2, COMPLETE ±4 jam 10 menit; percobaan 1 ERROR sebelum training karena bug alias
`_sp` di eval, sudah diperbaiki commit `5909cda`).

Satu variabel diubah dari arm 1: train 24.000 → **seluruh pool train 213.777**
(choice 137.647 / score 24.295 / noul 51.835); 0 skip, 0 gagal. DDP memakai
213.776 (1 ekor dibuang karena ganjil), 106.888/rank, 13.361 step/rank/epoch,
3.341 update/epoch, 6.682 update total; 3.340 update penuh 64 sampel + 1 update
parsial 16 sampel per epoch (ekor tidak habis dibagi 64). Training internal
13.915,1 dtk (parent 13.942,1 dtk; ±3 jam 52 menit; throughput 30,6–30,8 sampel/s
global vs arm 1 32,1–32,5). Dua T4 terbukti dipakai: rank 0 `cuda:0`, rank 1
`cuda:1`; peak teralokasi 4.383,9 / 4.385,1 MB; eval before/after masing-masing
rank memproses dev `[7811, 7810]`, test `[10700, 10699]`.

| arena | tahap | loss | akurasi | ECE | Brier |
|---|---|---:|---:|---:|---:|
| dev (15.621) | before → after raw | 1,1040 → 0,8310 | 0,3625 → **0,6374** | 0,0261 → 0,0835 | 0,5145 → 0,3417 |
| dev (15.621) | after calibrated | 0,7877 | 0,6374 | **0,0321** | **0,3247** |
| test (21.399) | before → after raw | 1,1589 → 0,5659 | 0,3399 → **0,7646** | 0,0254 → 0,0397 | 0,5585 → 0,2217 |
| test (21.399) | after calibrated | **0,5596** | **0,7646** | 0,0399 | **0,2152** |

Arm 1 → arm 2 (after raw): dev akurasi +7,36 pp, loss −0,0842, Brier −0,0543 tetapi
ECE +0,0127; test akurasi **+9,84 pp**, loss −0,1663, ECE −0,0053, Brier −0,1018.
Per baris test: +3.409 salah→benar, −1.302 benar→salah, net +2.107.

Regresi yang wajib dibaca: dev `commands` akurasi −5,16 pp (0,5091 → 0,4575; Brier
0,4817 → 0,5931); test `helpsteer3_pref` −3,92 pp (0,4537 → 0,4145); test
`prosocial_safety` −0,34 pp (0,4327 → 0,4293); `boolq` naik akurasi +8,12 pp tetapi
raw loss/ECE/Brier memburuk (0,7027→0,7654 / 0,0259→0,1036 / 0,4627→0,4859). Truncation
train naik 9,90% → 15,02%; test tetap 33,21% (`score` 51,96%). Kalibrasi dev
memperbaiki ECE/Brier dev dan Brier test, tetapi ECE test raw → calibrated sedikit
memburuk (0,0397 → 0,0399) dan per family/qtype tidak konsisten (`score` 0,0524 →
0,0704; `j11_llm_router` 0,0104 → 0,0739). Rincian lengkap:
[`docs/02-arm-decisionbank-nextera-full.md`](docs/02-arm-decisionbank-nextera-full.md).

## Isi folder

| Path | Isi |
|---|---|
| `notebooks/01-decisionbank-nextera.ipynb` | Notebook arm 1 (DDP 2 GPU training + eval paralel 2 GPU) |
| `notebooks/02-decisionbank-nextera-full.ipynb` | Notebook arm 2 (pool train penuh 213.777; guard bukti 2 GPU) |
| `results-summary/v1-decisionbank-nextera/` | Ringkasan hasil arm 1, manifest, log, status (committed) |
| `results-summary/v2-decisionbank-nextera-full/` | Ringkasan hasil arm 2 + `perbandingan-arm1-arm2.csv`, bukti rank 2 GPU (committed) |
| `docs/01-arm-decisionbank-nextera.md` | Laporan arm 1 lengkap + batasan |
| `docs/02-arm-decisionbank-nextera-full.md` | Laporan arm 2 lengkap, perbandingan arm 1→2, regresi |
| `docs/03-fresh-comparison-protocol.md` | Protokol terkunci perbandingan fresh: arm 2 vs Laya vs Julia-1 vs Bekko-68M |
| `scripts/build_manifests.py` | Builder manifest kanonik fresh (66 file, 29.284 baris) dari dataset HF terpin |
| `scripts/fresh_compare.py` | Harness eval/FT 2×T4 (arm2/laya/julia/bekko), metrik raw per sel |
| `notebooks/03-fresh-compare.ipynb` | Kernel sweep fresh (dataset privat `next-laya-fresh-compare`) |
| `results/arm1-decisionbank-nextera-hasil.zip` | Zip lokal 255 MB termasuk bobot + prediksi per baris (tidak di-commit) |
| `results/arm2-decisionbank-nextera-hasil.zip` | Zip lokal 255 MB termasuk bobot + prediksi per baris (tidak di-commit) |

## Langkah berikutnya

0. **Arena fresh (docs/03–04):** kernel v2 **COMPLETE** — sweep zero-shot/transfer
   selesai, 0 skip/error, hasil terverifikasi merge-ulang. Akurasi per sel
   (66 sel): arm2-transfer mengungguli laya-zs di 47 sel (kalah 16, seri 3),
   julia-zs 47 sel, bekko-zs 37 sel; regresi terdalam di Delvix
   `recommended_action` (−26 pp). FT target **belum** dijalankan. Rincian:
   [`docs/04-fresh-comparison-results.md`](docs/04-fresh-comparison-results.md),
   ringkasan di `results-summary/v3-fresh-compare/`.
0b. **Arena fresh (docs/03):** sweep zero-shot/transfer arm 2 vs Laya/Julia-1/Bekko-68M
   pada 6 dataset HF terpin (DecisionGator, Tamarillo routing+refusal, Chris0035,
   Delvix, LiveQA) — kernel `muhammadyusufsintara/next-laya-fresh-compare-zs`
   v1 ter-push (QUEUED 2026-12-27; dataset privat `next-laya-fresh-compare` v2
   berisi manifests + harness + checkpoint arm 2). Hasil belum ada; tidak ada
   klaim sebelum sweep selesai dan diperiksa. FT target per dataset menyusul
   sebagai run terpisah (`RUN_FT`) sesuai kuota.
   - **v1 ERROR (2026-12-28), bukan hasil:** notebook mencari folder
     `manifests/`+`arm2_model/`, padahal dataset v2 berisi `manifests.zip`+
     `arm2_model.zip` di root (upload `--dir-mode zip` tidak otomatis diekstrak
     Kaggle). Perbaikan: cell 1 kini mengekstrak zip bila folder absen +
     diagnostik `/kaggle/input`; dataset baru
     `muhammadyusufsintara/next-laya-fresh-compare-v3` (`--dir-mode tar`,
     terverifikasi via download) dan kernel **v2 QUEUED**. v1 tidak menghasilkan
     metrik apa pun.
1. **Baseline Laya donor** pada DecisionBank English split yang sama (dev/test sama,
   protokol before/after dan truncation sama) — syarat klaim "lebih ringan dan lebih
   akurat daripada Laya".
2. **Kalibrasi** protokol terpisah / per family; suhu fit dev belum bersih transfer
   ke test.
3. **Truncation/panjang** — tangani test 33,21% dan `score` 51,96% dalam batas posisi
   encoder; juga selidiki regresi `commands` dan `helpsteer3_pref`.
4. **Eksperimen lanjutan** satu variabel per run; jangan pakai test untuk seleksi.
