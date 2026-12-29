# Phase 2 — Hasil eksperimen GPU dan statistik (status berjalan)

Dokumen ini dibuat dari artefak nyata yang sudah tervalidasi. Tidak ada angka
untuk run yang belum selesai/gagal. Status per 2026-12-29 13:48 UTC:
**RUN_FT v3 12/12 complete**, **Laya donor A1 complete**, **A2 v3 COMPLETE**
(endpoint primer terhitung, `claim_allowed=true`), dan **JEV Decision Index
public suite 0.3 v4 COMPLETE** (as-scored pada suite beku; public index
**1.61**, raw 18.31, coverage 0.5078; bukan Full score; disclosure cacat SGD
di §4 wajib dibaca). **JEV v1–v3 ERROR** seluruhnya kegagalan infrastruktur
(bukan hasil). Tidak ada run JEV lain yang valid.

**Koreksi label-order A1/A2 (2026-12-29, erratum `docs/06` §14).** Review
Oracle Gate 2 memblokir A1/A2 karena metrik pra-koreksi memakai indeks label
opsi dataset untuk `noul` (target internal Laya `false/true` vs opsi dataset
`true/false`). Metrik dihitung ulang secara deterministik di CPU dari
probabilitas tersimpan (tanpa run GPU ulang; artefak lama diarsipkan di
`_archive_pre_label_fix/`). Endpoint primer berbalik arah: **Laya-FT/A2
signifikan lebih akurat daripada arm2-FT secara keseluruhan test** (Δ
`arm2−Laya` **−3,79 pp**, CI95 [−4,33, −3,27], n=21.399; §3.0–§3.2).
Angka A1/A2 pra-koreksi tidak dipakai lagi.

Tautan link Kaggle/dataset/HF: [`docs/kaggle-links.md`](kaggle-links.md).

## 1. Status run

| Eksperimen | Kernel | Status | Artefak |
|---|---|---|---|
| RUN_FT v2 (12 run) | `muhammadyusufsintara/next-laya-fresh-ft` v2 | COMPLETE, 9/12 complete; 3 sel Laya `eval_failed` (bug `act_costs` pada checkpoint FT) | `results-summary/v4-fresh-ft/v2/` |
| RUN_FT v3 (12 run) | `muhammadyusufsintara/next-laya-fresh-ft` v3 | **COMPLETE, 12/12 complete**; 0 failed/timeout/merge gagal | `results-summary/v4-fresh-ft/v3/`, `stats/`, `runs/` |
| Laya donor A1 zero-shot | `muhammadyusufsintara/next-laya-laya-donor-a1` | COMPLETE; validasi & verify-eval PASS; metrik dikoreksi label-order 2026-12-29 (§3.0) | `results-summary/v4-laya-donor-decisionbank/a1-zs/`, `a1-zs-summary.*` |
| Laya donor A2 full FT v1 | `muhammadyusufsintara/next-laya-laya-donor-a2` v1 | ERROR pada `reload-gate` sebelum training (bukan hasil) | log di `/tmp/opencode/kernel-logs/a2/`; disclosed di sini |
| Laya donor A2 full FT v2 | `muhammadyusufsintara/next-laya-laya-donor-a2` v2 | ERROR pada instalasi (`laya==0.7.0` hilang dari PyPI); sebelum data/training, bukan hasil | log di `/tmp/opencode/kernel-logs/a2v2/`; disclosed di sini |
| Laya donor A2 full FT v3 | `muhammadyusufsintara/next-laya-laya-donor-a2` v3 | **COMPLETE** 11:06:37 UTC; 2×T4 proof OK; reload-gate OK; training 2 epoch/6.682 update (15.433,6 dtk); eval test acc **0.8026** vs arm2-FT 0.7646 (Δ arm2−Laya **−3,79 pp**, Laya-FT lebih akurat; koreksi label-order §3.0) | `results-summary/v4-laya-donor-decisionbank/a2-ft/`, `stats/` |
| JEV Decision Index public suite 0.3 v1 | `muhammadyusufsintara/next-laya-jev-decision-index` v1 | ERROR 06:22:31 UTC pada `pip install -q laya==0.7.0` (pin PyPI lama; sebelum setup lain, bukan hasil) | log `/tmp/opencode/kernel-logs/jev-v1/`; tidak ada output |
| JEV Decision Index public suite 0.3 v2 | `muhammadyusufsintara/next-laya-jev-decision-index` v2 | ERROR ~30 dtk setelah mulai, `In [2]`: `ModuleNotFoundError: No module named 'decision_index'` setelah kit + wheel terpasang (bug cache import; sebelum data/model/HLE, bukan hasil) | snapshot log `/tmp/opencode/jev-v2-startup.log`; tidak ada output |
| JEV Decision Index public suite 0.3 v3 | `muhammadyusufsintara/next-laya-jev-decision-index` v3 | **ERROR** pada sel rebuild `In [7]` (bukan hasil): rebuild release-v1 sha `7068220a…` ≠ manifest `288d3720…`; `release_v2`/GSM8K dilewati; added-rows cocok `7429f3c9…`; tidak ada data/model/eval | log `/tmp/opencode/kernel-logs/jev-v3/next-laya-jev-decision-index.log`; tidak ada output |
| JEV Decision Index public suite 0.3 v4 | `muhammadyusufsintara/next-laya-jev-decision-index` v4 | **COMPLETE** 12:52:14 UTC; pin kit `9eb2dbe…` (pre-`2d7791c`) + `docs/06` §13; 2×T4 proof OK; merge 140.620 baris terverifikasi; scoring `complete=true` completed 140.178 (ok 87.640 / unsupported 52.538); public decision_index **1.61**, raw 18.31, coverage 0.5078; 43 benchmark; 0 error; bukan Full score | `results-summary/v5-jev-decision-index/` (`jev-summary.*`, `next-laya-jev-decision-index-return/`, `kernel.log`) |

Catatan kegagalan/riwayat:

- **RUN_FT v2**: 9 run complete; tiga sel Laya (`ft-laya-refusal`,
  `ft-laya-routing`, `ft-laya-decisiongator`) `eval_failed` karena
  `cfg_out` menghilangkan `act_costs` sehingga `build_model` membangun
  `act_head` 1 logit (`strict load` mismatch `[2,256]` vs `[1,256]`).
  `scripts/fresh_compare.py` diperbaiki (sha256
  `76132b640c5dc2a6a5418e0b0e8fa8ab18980f8cb1e7ccccbd5058d043123528`), lalu
  **RUN_FT v3** menjalankan ulang seluruh 12 run dari resep terkunci.
  Perbedaan kecil v2 vs v3 pada model non-bekko (nondeterminisme GPU) dicatat
  di `results-summary/v4-fresh-ft/v3/README.md`; semua statistik resmi di
  dokumen ini memakai **v3**.
- **A2 v1**: `laya.train.load_checkpoint` size mismatch
  `act_head.2.weight [2, 256]` vs `[1, 256]` di `reload-gate`, sebelum satu
  pun update optimizer; penyebab sama (`cfg_ckpt` tanpa `act_costs`). Skrip
  `scripts/laya_decisionbank_donor.py` diperbaiki (repo sha256 `2af03b5f…`,
  salinan dataset sha256 `0aaff944…`), amendemen pra-run ditambahkan di
  `docs/06-sota-hardening-protocol.md` §10 (sha256 `d0b07048…`), dataset
  `next-laya-laya-donor-input` naik ke v5, dan A2 v2 di-push. v1 bukan hasil.
- **A2 v2**: ERROR pada sel instalasi setelah ~18 dtk (`RuntimeError: pip
  install gagal: laya==0.7.0, ...`, `No matching distribution found for
  laya==0.7.0`) karena PyPI menghapus `laya==0.7.0` pada 2026-12-29 (versi
  tersisa sampai `0.6.0` dan `0.7.1`). Tidak ada data dimuat, tidak ada
  training, bukan hasil. Wheel resmi `laya-0.7.0-py3-none-any.whl` yang
  diunduh sebelum penghapusan (1.956.120 byte, sha256
  `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`)
  dipreservasi di dataset privat `muhammadyusufsintara/next-laya-laya-wheel`;
  A2 v3 dan JEV v2 memasang wheel itu dengan verifikasi SHA-256. Amendemen
  pra-run `docs/06-sota-hardening-protocol.md` §11 (prefix lama
  `d0b07048…` tidak berubah; sha baru `c951342a…`); notebook 06 sha256
  `c0298931…`; builder notebook 08 sha256 `dde62839…` → notebook 08 sha256
  `10770076…`; adapter `f5efc6aa…` dan helper `d8752cad…` tidak berubah.
- **JEV v1**: ERROR 06:22:31 UTC pada
  `pip install -q laya==0.7.0` (`No matching distribution found for
  laya==0.7.0`), sebelum kit/model/HLE dimuat; bukan hasil. Notebook 08 v1
  masih memakai pin PyPI lama. **JEV v2** (wheel + SHA guard, notebook 08
  sha256 `10770076…`) di-push 07:12:13 UTC, mulai 08:13:11 UTC dan ERROR ~30
  dtk kemudian pada sel `In [2]`: `import decision_index` →
  `ModuleNotFoundError: No module named 'decision_index'`, setelah
  `decision-index==0.3` terpasang editable (terlihat di metadata) dan wheel
  `laya 0.7.0` terverifikasi sha256 `628fd1ff…` lalu terpasang (versi
  0.7.0). Tidak ada data/model/HLE dimuat; v2 bukan hasil. Akar masalah:
  sel awal memasukkan `KIT_DIR` (`/tmp/jev-decision-index-work/decision-index`)
  ke `sys.path` sebelum direktori ada (clone terjadi di sel instalasi), dan
  CPython meng-cache entri itu sebagai `None` di `sys.path_importer_cache`
  sehingga import di proses yang sama tetap gagal meski `pip install -e`
  sukses; direproduksi lokal. Perbaikan notebook 08: bersihkan
  `sys.path_importer_cache` untuk `KIT_DIR`/`ROOT`, pastikan `KIT_DIR` di
  `sys.path`, `importlib.invalidate_caches()` sebelum `import decision_index`.
  Amendemen pra-run `docs/06` §12 (prefix lama `c951342a…` tidak berubah;
  sha baru `229d5791…`); builder notebook 08 sha `6c222b47…` → notebook 08
  sha `be5b6d2f…`; adapter `f5efc6aa…` dan helper `d8752cad…` tidak berubah;
  `scripts/test_jev_kaggle_two_gpu.py` 9 OK, `test_jev_next_laya_engine.py`
  16 OK (1 skipped). **JEV v3** di-push dengan notebook 08 hasil perbaikan.
  Setelah selesai, hanya public index suite 0.3 yang dilaporkan; bukan Full
  score; bila parsial/deadline tercapai, dilaporkan parsial.
- **JEV v3**: ERROR sekitar 10:03 UTC pada sel rebuild (`In [7]`): kit
  `suite rebuild --edition 0.3` (pin `25c6ec7b…`) membangun release-v1 dengan
  jumlah identik (`requests=132422`, `selected_cases=117764`, `fields=775202`)
  tetapi `selected_rows_sha256=7068220a…` ≠ expected `288d3720…`
  (`byte_identical=false`), sehingga kit melewati cut release-v2 dan GSM8K v3
  (`release_v2_skipped`, `gsm8k_v3_skipped`); added-rows tetap byte-identik
  (`7429f3c9…`). Tidak ada data/model/HLE/evaluasi dimuat; v3 bukan hasil.
  Akar masalah (dikonfirmasi eksperimen lokal + isu upstream #274): commit
  `2d7791c` (PR #165, 2026-10-14) mengubah builder SGD setelah suite 0.3
  dibekukan; rebuild `--only 10` pada `25c6ec7b…` menghasilkan sha SGD
  `e57d11fd…` ≠ manifest `8496e556…`, sedangkan pada commit v0.3
  `9eb2dbe2a358004c8782c66e40a83ac07b953fec` (sebelum `2d7791c`) menghasilkan
  `8496e556…` sesuai manifest. Diff `9eb2dbe..25c6ec7` tidak mengubah builder
  suite lain/scorer/runner/io/editions. Oracle pra-push APPROVE pin `9eb2dbe…`
  + amendemen `docs/06` §13 (prefix `229d5791…` utuh; sha baru `7e82fd35…`);
  builder sha `7d6532f4…` → notebook 08 sha `69756320…`; adapter `f5efc6aa…`
  dan helper `d8752cad…` tetap; tests 24 passed, 1 skipped, 38 subtests.
  **JEV v4** di-push 10:18:32 UTC (versi 4) dengan pin `9eb2dbe…` dan selesai
  COMPLETE 12:52:14 UTC; hasil di §4 (di luar v3; v3 tetap ERROR, bukan hasil).
- **A2 v3**: COMPLETE 11:06:37 UTC. Prepare OK (`train=213777, dev=15621,
  test=21399`; 1 item tail dibuang `j11g-usecase-8e93cda337`, `n_trim=213776`),
  reload-gate OK (`reload_max_diff=0.0`, `param_total=321908995`), training
  2 epoch / 6.682 update / 15.433,6 dtk (`peak_mb` 7794,2 / 7790,7; tanpa
  fallback), eval 2×T4 (rank 0/1 device 0/1, peak 1786,6/1783,1 MB; dev
  7811/7810, test 10700/10699), `verify-eval` PASS, alignment PASS. Model
  final dihapus setelah zip; sha256 `model.safetensors` `5b1be7ed…`
  (643.835.524 byte). Ringkasan hasil di §3.2.
- **Koreksi metrik A1/A2 (label-order `noul`, 2026-12-29).** Oracle Gate 2
  memblokir A1/A2 karena `_eval_record` memakai indeks `label` opsi dataset
  sebagai gold; untuk `noul`, target internal Laya berurutan `false/true`
  sedangkan opsi dataset `true/false`, sehingga `correct`, `p_gold`,
  `accuracy`, `ECE`, `brier_top1` salah. Run GPU (2×T4, training, reload-gate,
  alignment, rank proof) valid dan tidak diulang. Artefak pra-koreksi
  diarsipkan di `results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/`
  (53 file); koreksi deterministik CPU oleh
  `scripts/recompute_laya_decisionbank_eval.py` (sha256 `de4a011d…`) dari
  pred rows + baris dataset terpilih terverifikasi SHA256 (37.020 baris;
  seluruh `loss` cocok 0.0; 12.311 baris `noul` berurutan `(True, False)`
  dengan `gold=1-label`; 21.399/21.399 test cocok `correct_after_raw`
  arm2-FT; selftest PASS). `scripts/laya_decisionbank_donor.py` sha256
  `694f266f…`; `analyze` CPU dijalankan ulang. Log mentah tetap berisi
  metrik pra-koreksi sebagai jejak audit. Detail + angka: §3.0–§3.2,
  `docs/06` §14 (sha `4169fe58…`; prefix `7e82fd35…` utuh).
- **JEV v4**: COMPLETE 12:52:14 UTC (di-push 10:18:32 UTC, versi 4). Kit pin
  `9eb2dbe2a358004c8782c66e40a83ac07b953fec`; rebuild suite byte-identik
  (`suite-verify.json` semua guard cocok). 2×T4: `world_size=2`,
  `device_count=2`, rank 0 device 0 / rank 1 device 1 Tesla T4, 70.310 baris
  per rank, peak allocated 1.091,8 / 1.091,115 MB, 2.042,8 / 2.071,7 dtk;
  eval-ranks `verified=true`, `verified_disjoint=true`,
  `verified_complete=true`; tanpa fallback 1-GPU
  (`mode=torchrun_two_gpu`). Merge 140.620 baris (`run_id` unik 140.620;
  `merged_verified=true`; counts 87.655 ok / 52.965 unsupported; sha256
  merged/results `b6c37db6…`). Scoring `complete=true`, `completed=140.178`
  (ok 87.640 / unsupported 52.538; 442 baris suite `excluded`; 43 benchmark;
  0 error/abstain/pending). Public `decision_index` **1.61**, `raw_index`
  **18.31**, `breadth_skill` 1.56, `coverage` 0.5078; label
  `complete_public_index_not_full_score`. Tarball return sha256
  `443397b1…` (19.902.079 byte) cocok sidecar; detail + tabel lengkap di §4
  dan `results-summary/v5-jev-decision-index/jev-summary.md`.

## 2. RUN_FT v3 — 12 run terkunci

Protokol: 12 run `{decisiongator, routing, refusal} × {arm2, laya, julia, bekko}`,
seed `20261224`, 2.653 baris eval per model (10.612 total), 9 sel metrik per
model (36 total), 27 uji primer dalam 9 famili terkunci (ukuran 4/2/3 per
dataset×baseline; tanpa pooling). Probabilitas mentah (tanpa temperature
fitting/test selection). Semua 12 run `complete`, 0 skip, 0 error, 0 sel
hilang; bukti 2-GPU tiap run: `world_size=2`, `device_count=2`, rank 0 device
0 / rank 1 device 1, keduanya Tesla T4, peak allocated 1.830–9.695 MB.

### 2.1 Uji primer (exact two-sided paired McNemar; CI bootstrap 4.000, seed `20261228`; BH/Holm per famili)

**decisiongator (famili size 4)**

| baseline | split/task | n | acc arm2-ft | acc baseline-ft | Δ pp | CI95 pp | p McNemar | q BH | p Holm | sig BH | sig Holm |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| laya | test/yes_no | 480 | 0.743750 | 0.670833 | +7.292 | [2.083, 12.500] | 0.00755114 | 0.0302046 | 0.0302046 | True | True |
| laya | test/choices | 80 | 0.725000 | 0.612500 | +11.250 | [1.250, 21.250] | 0.0635681 | 0.0847575 | 0.127136 | False | False |
| laya | validation/yes_no | 352 | 0.772727 | 0.704545 | +6.818 | [1.136, 12.500] | 0.0236456 | 0.0472913 | 0.0709369 | True | False |
| laya | validation/choices | 34 | 0.617647 | 0.617647 | 0.000 | [-20.588, 20.588] | 1 | 1 | 1 | False | False |
| julia | test/yes_no | 480 | 0.743750 | 0.564583 | +17.917 | [12.083, 23.542] | 4.61969e-09 | 9.23937e-09 | 1.38591e-08 | True | True |
| julia | test/choices | 80 | 0.725000 | 0.475000 | +25.000 | [15.000, 36.250] | 1.09673e-05 | 1.4623e-05 | 2.19345e-05 | True | True |
| julia | validation/yes_no | 352 | 0.772727 | 0.579545 | +19.318 | [13.352, 25.284] | 2.42847e-09 | 9.23937e-09 | 9.71388e-09 | True | True |
| julia | validation/choices | 34 | 0.617647 | 0.382353 | +23.529 | [5.882, 41.176] | 0.0214844 | 0.0214844 | 0.0214844 | True | True |
| bekko | test/yes_no | 480 | 0.743750 | 0.708333 | +3.542 | [-1.047, 8.333] | 0.174532 | 0.349065 | 0.523597 | False | False |
| bekko | test/choices | 80 | 0.725000 | 0.662500 | +6.250 | [-5.000, 16.250] | 0.359283 | 0.479045 | 0.718567 | False | False |
| bekko | validation/yes_no | 352 | 0.772727 | 0.727273 | +4.545 | [-0.852, 9.943] | 0.121371 | 0.349065 | 0.485484 | False | False |
| bekko | validation/choices | 34 | 0.617647 | 0.647059 | -2.941 | [-23.529, 14.706] | 1 | 1 | 1 | False | False |

**routing / tamarillo_routing (famili size 2)**

| baseline | split/task | n | acc arm2-ft | acc baseline-ft | Δ pp | CI95 pp | p McNemar | q BH | p Holm | sig BH | sig Holm |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| laya | phi4_ood_test/routing | 334 | 0.982036 | 0.949102 | +3.293 | [1.198, 5.389] | 0.00738525 | 0.0147705 | 0.0147705 | True | True |
| laya | val/routing | 414 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| julia | phi4_ood_test/routing | 334 | 0.982036 | 0.967066 | +1.497 | [-0.599, 3.593] | 0.266846 | 0.533691 | 0.533691 | False | False |
| julia | val/routing | 414 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| bekko | phi4_ood_test/routing | 334 | 0.982036 | 0.958084 | +2.395 | [0.299, 4.790] | 0.057373 | 0.114746 | 0.114746 | False | False |
| bekko | val/routing | 414 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

**refusal / tamarillo_refusal (famili size 3)**

| baseline | split/task | n | acc arm2-ft | acc baseline-ft | Δ pp | CI95 pp | p McNemar | q BH | p Holm | sig BH | sig Holm |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| laya | synth_stress_test/refusal | 534 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| laya | phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.988095 | -24.603 | [-30.159, -19.048] | 5.99564e-17 | 1.79869e-16 | 1.79869e-16 | True | True |
| laya | synth_val/refusal | 173 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| julia | synth_stress_test/refusal | 534 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| julia | phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.654762 | +8.730 | [3.571, 13.889] | 0.00260217 | 0.00780651 | 0.00780651 | True | True |
| julia | synth_val/refusal | 173 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| bekko | synth_stress_test/refusal | 534 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| bekko | phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.785714 | -4.365 | [-10.317, 1.587] | 0.192526 | 0.577579 | 0.577579 | False | False |
| bekko | synth_val/refusal | 173 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

Ringkasan temuan jujur (per dataset, tanpa klaim pooled):

- **decisiongator**: arm2-ft vs laya: 2/4 sel signifikan BH (1/4 Holm); vs
  julia: 4/4 signifikan BH dan Holm; vs bekko: 0/4 signifikan (satu sel
  negatif -2,941 pp pada validation/choices).
- **routing**: arm2-ft vs laya: 1/2 signifikan BH/Holm (phi4_ood_test +3,293
  pp; val tie 1,0); vs julia dan bekko: 0/2 signifikan.
- **refusal**: arm2-ft vs laya: 1/3 signifikan BH/Holm berupa **regresi
  -24,603 pp** pada phi4_disclaimer_stress; vs julia: 1/3 signifikan
  (+8,730 pp); vs bekko: 0/3 signifikan (phi4_disclaimer_stress -4,365 pp
  tidak signifikan).
- Full CSV/JSON: `results-summary/v4-fresh-ft/stats/cell_tests.csv` (sha256
  `a58dfcb4…`), `summary.md` (sha256 `e7ac6dd1…`), `summary.json` (sha256
  `34f9caff…`), `validation.json` (sha256 `81234230…`).

### 2.2 Adaptasi vs `arm2-transfer` (deskriptif saja, tanpa p-value)

| dataset | split/task | n | acc arm2-ft | acc arm2-transfer | Δ pp |
|---|---|---:|---:|---:|---:|
| decisiongator | test/yes_no | 480 | 0.743750 | 0.679167 | +6.458 |
| decisiongator | test/choices | 80 | 0.725000 | 0.637500 | +8.750 |
| decisiongator | validation/yes_no | 352 | 0.772727 | 0.701705 | +7.102 |
| decisiongator | validation/choices | 34 | 0.617647 | 0.558824 | +5.882 |
| tamarillo_routing | phi4_ood_test/routing | 334 | 0.982036 | 0.494012 | +48.802 |
| tamarillo_routing | val/routing | 414 | 1.000000 | 0.512077 | +48.792 |
| tamarillo_refusal | synth_stress_test/refusal | 534 | 1.000000 | 0.668539 | +33.146 |
| tamarillo_refusal | phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.845238 | -10.317 |
| tamarillo_refusal | synth_val/refusal | 173 | 1.000000 | 0.572254 | +42.775 |

Sumber: `results-summary/v4-fresh-ft/stats/adaptation_descriptive.csv`
(sha256 `42ce1cc3…`). Ini hanya deskriptif; `arm2-transfer` adalah baseline
v3 yang sudah dipublikasikan dan tidak diuji signifikansi di sini.

### 2.3 Truncation dan kalibrasi (deskriptif, raw)

- Truncation per run: routing arm2 37/748 (4,95%), laya 33/748 (4,41%),
  julia 29/748 (3,88%), bekko 4/748 (0,53%); decisiongator dan refusal 0.
- Semua 12 run: 0 skip, 0 error, `n_rows = n_scored`.
- Kalibrasi raw (ECE/Brier) per sel ada di
  `results-summary/v4-fresh-ft/stats/model_summary.csv` (sha256 `8cee3299…`);
  tidak ada temperature fitting pada test. Contoh: decisiongator test/yes_no
  ECE arm2-ft 0.1094, bekko 0.0666, julia 0.0572, laya 0.1836; routing
  phi4_ood_test Brier arm2-ft 0.0181 vs laya 0.0424, julia 0.0488, bekko
  0.0457.
- Sensitivitas opsional (cluster bootstrap/sign-flip, selective-risk sweep,
  complete-case truncation): `not_run` — bukan bagian endpoint terkunci.

## 3. Laya donor pada DecisionBank

### 3.0 Koreksi label-order A1/A2 (2026-12-29; erratum `docs/06` §14)

Review Oracle Gate 2 memblokir A1/A2 karena `_eval_record` di
`scripts/laya_decisionbank_donor.py` memakai indeks `label` opsi dataset
untuk `correct`/`p_gold`; untuk `noul`, target internal Laya berurutan
`false/true` sedangkan opsi dataset `true/false`. Semantik referensi
(notebook 02 `prob_stats`) adalah `gold = argmax(target)`,
`p_gold = sum(p * target)`, `correct = (pred == gold)`. Yang terdampak:
`correct`, `p_gold`, `accuracy`, `ECE`, `brier_top1` (baris `noul`);
`loss`, `brier` multikelas, `mean_confidence`, `truncated`, dan semua
probabilitas tersimpan tidak berubah. Artefak pra-koreksi diarsipkan di
`results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/` (53
file); koreksi deterministik CPU dari pred rows + baris dataset terpilih
yang shard-nya terverifikasi SHA256 (37.020 baris; seluruh `loss` cocok
selisih 0.0; 12.311 baris `noul` berurutan `(True, False)` dengan
`gold = 1 - label`; 21.399/21.399 baris test cocok dengan
`correct_after_raw` arm2-FT; selftest PASS). Tidak ada run GPU ulang.
`scripts/laya_decisionbank_donor.py` sha256 `694f266f…`; skrip koreksi
`scripts/recompute_laya_decisionbank_eval.py` sha256 `de4a011d…`.
Log mentah `eval-zs.log`, `eval-after.log`, `kernel.log` tetap memuat
metrik pra-koreksi sebagai jejak audit; angka resmi di metrics/eval-summary/
manifest/`stats/`. Ringkasan A1 juga mengoreksi `arm2_truncated_ref_n` dev
dari 0 menjadi 3013 (19.288%).

### 3.1 A1 zero-shot (COMPLETE; deskriptif, beda rezim)

Model `convaiinnovations/laya-multilingual` @
`d271d5625fc09acfb6e28398584275fdbec9134f`, laya 0.7.0; DecisionBank-260k
`jgeuter/DecisionBank` @ `fbeee67758966fe78bfb008b28fc771924c0bc71`; dev
15.621 / test 21.399; tanpa temperature scaling; 2×T4 bukti rank 0/1
(device 0/1, peak 1786,6/1783,1 MB; count dev 7811/7810, test 10700/10699);
`verify-eval` PASS (dengan pemeriksaan semantik label-order setelah koreksi).

| split | n | A1 acc | A1 loss | A1 ECE | A1 Brier | trunc | arm2-FT acc (published) | Δ deskriptif (arm2−A1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 15621 | 0.4987 | 1.2619 | 0.1893 | 0.5447 | 3061 (19.60%) | 0.6374 | +13.87 pp |
| test | 21399 | 0.4906 | 1.3223 | 0.1892 | 0.5770 | 7240 (33.83%) | 0.7646 | +27.40 pp |

Test berpasangan deskriptif (bukan inferensial; beda rezim): arm2-FT benar
16.362 vs A1 10.499; arm2-only 7.995, A1-only 2.132, keduanya 8.367, tidak
keduanya 2.905; Δ arm2−A1 +27,3985 pp. qtype/family/truncation lengkap di
`results-summary/v4-laya-donor-decisionbank/a1-zs-summary.md` (sha256
`9f114075…`) dan JSON `a1-zs-summary.json` (sha256 `9eca38a6…`). Artefak
lengkap A1 (pred rows, metrics, rank proof, alignment) di
`results-summary/v4-laya-donor-decisionbank/a1-zs/`. Deskriptif: A1 lebih
tinggi dari arm2-FT pada `boolq` (0.9513 vs 0.5898) dan `mnli` (0.7053 vs
0.6017), tetapi lebih rendah pada lima family lain; tanpa klaim signifikansi.
Truncation A1: dev 3061 (19.60%; acc trunc 0.3290 vs non-trunc 0.5400,
n=12.560), test 7240 (33.83%; acc trunc 0.2837 vs non-trunc 0.5964,
n=14.159); referensi arm2 trunc dev 3013 (19.29%), test 7107 (33.21%).
Tidak ada klaim signifikansi A1 vs arm2-FT; endpoint primer pra-registrasi
adalah A2.

### 3.2 A2 full fine-tune (endpoint primer) — COMPLETE (metrik terkoreksi)

A2 v3 `COMPLETE` pada 11:06:37 UTC (wheel resmi `laya 0.7.0` + SHA guard);
A2 v1 gagal di `reload-gate` dan A2 v2 gagal di instalasi sebelum data/training
(keduanya bukan hasil). Bukti 2×T4: `device_count=2`, `world_size=2`, rank 0/1
device 0/1 Tesla T4, peak training 7.794,2/7.790,7 MB, peak eval
1.786,6/1.783,1 MB; count dev 7811/7810, test 10700/10699; `verify-eval` PASS
(dengan pemeriksaan semantik label-order setelah koreksi); alignment PASS;
reload-gate `reload_max_diff=0.0`, `param_total=321908995`.
Training 2 epoch, 6.682 update, 15.433,6 dtk, tanpa fallback; 1 item tail
dibuang (`n_train_items=213777`, `n_trim=213776`,
`j11g-usecase-8e93cda337`). Probabilitas raw tanpa temperature scaling.
`claim_allowed=true` (manifest A2 `COMPLETE`, terverifikasi; tanpa waiver).
Run GPU tidak diulang setelah koreksi label-order; hanya agregasi evaluasi
yang dihitung ulang (§3.0).

| split | n | A1 acc | A2/Laya-FT acc | arm2-FT acc | A2 loss | A2 ECE | A2 Brier | A2 trunc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 15621 | 0.4987 | 0.6723 | 0.6374 (published scalar) | 0.7860 | 0.0834 | 0.3134 | 3061 (19.60%) |
| test | 21399 | 0.4906 | 0.8026 | 0.7646 | 0.5538 | 0.0345 | 0.1984 | 7240 (33.83%) |

**Endpoint primer (pra-registrasi).** Exact two-sided paired McNemar
`arm2-FT − Laya-FT` pada 21.399 baris test, satu perbandingan tanpa koreksi
ganda: arm2-FT benar 16.362 vs Laya-FT 17.174; Δ **−3,7946 pp**; CI 95%
paired bootstrap 4.000 resampel seed `20261228` **[−4,3274, −3,2711] pp**;
diskordan `b_arm2_only=1.260`, `c_laya_only=2.072` (b+c=3.332);
`p_exact=2,8491e-45`. **Klaim sah untuk keseluruhan test:** Laya-FT/A2
(hasil fine-tune penuh donor Laya pada DecisionBank) signifikan lebih akurat
daripada arm2-FT. Klaim pra-koreksi "arm2-FT lebih akurat" tidak sah dan
sudah dicabut.

**Sekunder (test; BH/Holm dalam famili masing-masing; CI bootstrap 4.000,
seed `20261228`).** qtype (family_size=3):

| qtype | n | arm2-FT | Laya-FT | Δ pp | CI95 pp | p exact | q BH | p Holm | sig |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| choice | 9198 | 0.8503 | 0.8890 | **−3,8704** | [−4,6097, −3,1311] | 7,0068e-24 | 1,0510e-23 | 1,4014e-23 | ya |
| score | 5860 | 0.6210 | 0.5899 | +3,1058 | [2,1331, 4,0956] | 4,8448e-10 | 4,8448e-10 | 4,8448e-10 | ya |
| noul | 6341 | 0.7731 | 0.8737 | **−10,0615** | [−11,1181, −9,0364] | 7,1265e-78 | 2,1380e-77 | 2,1380e-77 | ya |

Family test (family_size=7):

| family | n | arm2-FT | Laya-FT | Δ pp | CI95 pp | p exact | q BH | p Holm | sig |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| boolq | 2094 | 0.5898 | 0.8744 | **−28,4623** | [−30,7545, −26,2178] | 1,2885e-113 | 9,0195e-113 | 9,0195e-113 | ya |
| helpsteer3_pref | 2094 | 0.4145 | 0.4589 | **−4,4413** | [−6,5903, −2,3400] | 4,8188e-05 | 8,4328e-05 | 1,9275e-04 | ya |
| imdb | 2094 | 0.9193 | 0.8988 | +2,0535 | [0,9074, 3,1996] | 7,4988e-04 | 8,7486e-04 | 1,4998e-03 | ya |
| j11_llm_router | 8835 | 0.9162 | 0.8910 | +2,5241 | [1,9468, 3,1126] | 4,2056e-17 | 9,8131e-17 | 2,1028e-16 | ya |
| mnli | 2094 | 0.6017 | 0.8214 | **−21,9675** | [−24,3075, −19,6275] | 3,5904e-67 | 1,2566e-66 | 2,1542e-66 | ya |
| prosocial_safety | 2094 | 0.4293 | 0.3926 | +3,6772 | [1,8625, 5,5396] | 1,3060e-04 | 1,8284e-04 | 3,9180e-04 | ya |
| rules_boolean | 2094 | 0.9933 | 0.9962 | −0,2865 | [−0,7163, 0,0955] | 0,2632 | 0,2632 | 0,2632 | tidak |

**Hasil jujur (semua sel dilaporkan):** Laya-FT/A2 unggul signifikan pada
qtype `choice` (−3,87 pp), `noul` (−10,06 pp), dan family `boolq`
(−28,46 pp), `helpsteer3_pref` (−4,44 pp), `mnli` (−21,97 pp); arm2-FT
unggul signifikan pada qtype `score` (+3,11 pp) dan family `imdb`
(+2,05 pp), `j11_llm_router` (+2,52 pp), `prosocial_safety` (+3,68 pp);
`rules_boolean` tidak berbeda signifikan (−0,29 pp, p=0,263). Tidak ada
klaim kemenangan seragam untuk arm2-FT; arah keseluruhan test dimenangkan
Laya-FT/A2.

**Replikasi dev:** `unavailable_no_arm2_dev_per_row` — tidak ada artefak
per-baris arm2 dev; tidak ada p-value dev yang dipancarkan (absennya bukan
bukti efek nol). Deskriptif: A2 dev 0.6723 vs arm2-FT skalar terpublikasi
0.6374 (A2 +3,49 pp lebih tinggi; tidak berpasangan). A1 vs A2 (beda rezim,
deskriptif): test +31,19 pp, dev +17,36 pp; A1 vs arm2-FT deskriptif:
test +27,40 pp, dev +13,87 pp.

**Sensitivitas (bukan pengganti primer):** cluster sign-flip `group_id`
(0 missing, fallback tidak dipakai; 19.176 klaster) overall Δ −3,7946 pp,
CI [−4,3542, −3,2495], `p_perm=4,99975e-05` (lantai MC 20.000+1); arah
slice sama dengan exact (BH/Holm per famili: hanya `rules_boolean` tidak
signifikan). Complete-case truncation (keduanya tidak terpotong):
n=14.099, Δ −5,9153 pp (Laya-FT lebih tinggi), CI [−6,5962, −5,2202],
p=4,0529e-65; crosstab test both=7.047, arm2_only=60, laya_only=193,
neither=14.099. Catatan complete-case: `helpsteer3_pref` hanya 279 baris
lengkap (86,1% truncated) dan Δ +0,72 pp tidak signifikan (p=0,911);
slice lain searah exact.

**Artefak & reproduksibilitas.** Output A2 di
`results-summary/v4-laya-donor-decisionbank/a2-ft/` (pred rows, metrics, rank
proof, alignment, manifest, `kernel.log`); statistik di
`results-summary/v4-laya-donor-decisionbank/stats/`: `primary_endpoint.csv`
sha256 `bc33a6a7…`, `secondary_slices.csv` `bdc3aebb…`,
`cluster_sensitivity.csv` `5c5bcc73…`, `truncation_sensitivity.csv`
`8751748a…`, `dev_replication.csv` `a4d40a59…`, `a1_descriptive.csv`
`64d184b4…`, `analysis-summary.json` `99807ff2…`, `summary.md` `9d3e25ee…`.
Perintah:
`python3 scripts/laya_decisionbank_donor.py analyze --a2-dir results-summary/v4-laya-donor-decisionbank/a2-ft --a1-dir results-summary/v4-laya-donor-decisionbank/a1-zs --ref-dir results/arm2-decisionbank-nextera-full/out --out results-summary/v4-laya-donor-decisionbank/stats`.
Skrip analisis sha256
`694f266f73f10af49ef14858f3e3b7c5d8d2e94ae38fa4d5974ce64e95382349`
(termasuk perbaikan label-order + selftest); skrip koreksi
`de4a011d113b9fa554441e6867d2515f1dff8abf846d0cda6c8a7c6d11d0fdf7`.
`verify-eval-zs.json` sha256 `2a86e0f9…`, `verify-eval-after.json`
`acd03c7f…`; manifest A1 `03c76745…`, A2 `908bc721…`. Ringkasan A1:
`a1-zs-summary.md` `9f114075…`, `a1-zs-summary.json` `9eca38a6…`.
Artefak pra-koreksi: `_archive_pre_label_fix/` (53 file). Sebelumnya
ditemukan dan diperbaiki bug `numpy boolean subtract` pada `delta_laya_dev`
(tidak dipakai; tanpa efek angka).

## 4. JEV Decision Index public suite 0.3 — COMPLETE (as-scored pada suite beku)

JEV v4 adalah **zero-shot evaluation only** atas bobot beku
`keinan21/next-laya` @ `11c55a83a8f7c8552911e27071a0be7d75eac527` (weights
sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`,
287.471.824 byte), pada **public suite 0.3 saja** — tidak ada
training/gradien/optimizer pada JEV, tidak ada generasi teks, tidak ada
`--upload`/leaderboard/suite privat/`--fresh`. Adapter
`scripts/jev_next_laya_engine.py` sha256 `f5efc6aa…` dan helper
`scripts/jev_kaggle_two_gpu.py` sha256 `d8752cad…` tidak memotong/menyaring
opsi; bila cap model tidak cukup, request di-raise sebagai `Unsupported`
(dihitung salah oleh scorer coverage-adjusted). Kit Decision Index dipin ke
commit pre-fix `9eb2dbe2a358004c8782c66e40a83ac07b953fec` (merge v0.3);
rebuild suite byte-identik (`suite-verify.json`: `match=true`,
`uncompressed_match=true`, added/GSM8K/exclusions/subsets cocok). Notebook 08
(`scripts/build_jev_kaggle_notebook.py` sha256 `7d6532f4…`, notebook 08
sha256 `69756320…`) + amendemen `docs/06` §13 (sha file `7e82fd35…`). v1–v3
ERROR seluruhnya kegagalan infrastruktur (bukan hasil; rincian §1). v4
di-push 10:18:32 UTC (versi 4), **COMPLETE 12:52:14 UTC**; scoring 12:53:23
UTC; packaging 12:53:36 UTC.

**Pengungkapan wajib cacat suite beku (docs/06 §13) — wajib dibaca bersama
hasil di bawah.** Suite Decision Index 0.3 beku mengandung cacat builder SGD
yang diketahui (isu upstream #274; diperbaiki setelah freeze di commit
`2d7791c`): pada `SGD-service-given-intent`, `state.history` ter-aliasing dan
terserialisasi dengan turn masa depan, bertentangan dengan prompt baris dan
membocorkan informasi setelah turn target. Kami melaporkan suite beku yang
tidak diubah, direbuild byte-identik dari commit kit pre-fix `9eb2dbe…`
(artefak suite resmi di HF tidak dapat diakses publik). Subset SGD karenanya
bukan ukuran bebas leakage dan dapat melebih-lebihkan performa pada famili
tersebut. Pada run ini 2.500 request `SGD/SGD-X†` semuanya `unsupported` (0
dijawab) dan benchmark ditampilkan tetapi tidak dihitung dalam indeks 37
benchmark; cacat tetap diungkap karena suite yang dipakai adalah suite beku
bersama. Skor agregat dilaporkan **as-scored pada suite beku** dan tidak boleh
dibaca sebagai estimasi clean-suite atau dipakai untuk klaim SOTA/keunggulan
suite bersih; skor hanya sebanding dengan run lain pada suite beku yang sama.
Bukan Full score.

### 4.1 Hasil public index 0.3 (as-scored pada suite beku)

| Metrik | Nilai |
|---|---:|
| Public decision_index 0.3 (`balanced_skill`) | **1.61** |
| Raw index (`balanced_raw`) | 18.31 |
| Breadth skill (`breadth_skill`) | 1.56 |
| Coverage | 0.5078 |
| Completed / complete | 140.178 / true |
| Counts (scoring) | ok 87.640; unsupported 52.538 |
| Benchmark | 43 (37 di indeks + 6 ditampilkan tidak dihitung) |
| Latency in-process (median / p95 / mean) | 36,2 / 62,8 / 43,3 ms |

Per area (37 benchmark di indeks; skor as-scored suite beku):

| Area | n benchmark | Raw | Skill | Coverage |
|---|---:|---:|---:|---:|
| Knowledge & Reasoning | 11 | 0.2282 | 0.0210 | 0.7365 |
| Language Understanding | 9 | 0.1920 | 0.0087 | 0.6955 |
| Retrieval & Classification | 6 | 0.1612 | 0.0002 | 0.3724 |
| Tools & Automation | 5 | 0.0942 | 0.0342 | 0.1439 |
| Arts & Human Taste | 6 | 0.2498 | 0.0217 | 0.5906 |

Benchmark dengan 0 answered (9 dari 43; 7 di indeks + 2 shown; tabel
per-benchmark lengkap 43 baris ada di `jev-summary.md`, dengan `†` pada baris
SGD):

| ID | Dataset | Req | Answered | Unsupported | In index |
|---:|---|---:|---:|---:|---|
| 3 | API-Bank | 508 | 0 | 508 | ya |
| 4 | BANKING77 | 3080 | 0 | 3080 | ya |
| 5 | CLINC150+OOS | 5500 | 0 | 5500 | ya |
| 6 | RouterBench | 10000 | 0 | 10000 | tidak (shown) |
| 9 | Home appliance simulator | 88 | 0 | 88 | ya |
| 10 | SGD/SGD-X† | 2500 | 0 | 2500 | tidak (shown) |
| 22 | POP909-CL | 2000 | 0 | 2000 | ya |
| 32 | MuSR | 752 | 0 | 752 | ya |
| 50 | Habermas Machine | 1676 | 0 | 1676 | ya |

**Rekonsiliasi hitungan (bukan kontradiksi).** Merged engine: 140.620 baris
(70.310/rank; 140.620 `run_id` unik; `merged_verified=true`), counts 87.655
`ok` + 52.965 `unsupported` (`full/eval-ranks.json`,
`full/benchmark-summary.json`, `full/status.json`). `full/scores.json`
mengecualikan 442 baris suite (`suite.excluded=442`; `suite.requests=110.201`,
`suite.scoreable=109.759`, `added_requests=30.419`; 110.201 + 30.419 =
140.620), sehingga `completed=140.178` = 87.640 `ok` + 52.538 `unsupported`
(selisih 442 = 15 `ok` + 427 `unsupported`); `scored_requests=86.958`;
`errors=0`, `abstained=0`, `pending=0`. Angka resmi scoring adalah
`completed=140.178`; 140.620 adalah baris merged engine sebelum exclusion
suite.

**Bukti 2×T4 & validasi merge.** `full/eval-ranks.json`: `verified=true`,
`verified_disjoint=true`, `verified_complete=true`, `world_size=2`,
`device_count=2`, `ranks=[0,1]`, `local_ranks=[0,1]`,
`device_indices=[0,1]`, `device_names=["Tesla T4","Tesla T4"]`. Rank 0:
device 0, 70.310 baris, ok 43.714 / unsupported 26.596, peak allocated
1.091,8 MB, peak reserved 1.700,79 MB, 2.042,8 dtk. Rank 1: device 1, 70.310
baris, ok 43.941 / unsupported 26.369, peak allocated 1.091,115 MB, peak
reserved 1.631,584 MB, 2.071,7 dtk. `mode=torchrun_two_gpu`; tanpa fallback
1-GPU. Merge sha256 = results sha256 `b6c37db6…`. Smoke 3 baris (ok 2,
unsupported 1; `two_rank_verified=true`, `validate_ok=true`,
`resume_idempotent=true`), sample20 20 baris; `MISSING.txt` hanya item
non-fatal packaging (path proof smoke, `deadline-partial.json` tidak ada
karena run selesai penuh, salinan notebook). `MANIFEST.sha256` semua file OK;
tarball sha256 `443397b1…` cocok sidecar.

**Artefak & hash.** Direktori
`results-summary/v5-jev-decision-index/`: tarball
`next-laya-jev-decision-index-return.tar.gz` sha256 `443397b1…` (lokal,
gitignored, bukan file ledger rilis; sidecar `.sha256` juga lokal); hasil
terekstrak di `next-laya-jev-decision-index-return/` dengan `full/scores.json`
`49da2731…`, `full/index.json` `0968f248…`, `full/eval-ranks.json`
`9802acc3…`, `full/status.json` `080a500a…`, `full/results.jsonl.gz`
`3b1ac5f0…` (raw per baris, lokal/gitignored, bukan ledger),
`full/environment.json` `16addf80…`,
`full/benchmark-summary.json` `3823d737…`, `suite-verify.json` `e3c7cbf1…`,
`return-summary.json` `64bf37cb…`; sample20/smoke jsonl
(`sample20/results.jsonl`, `smoke/results.jsonl`, `smoke/smoke.jsonl`) juga
lokal/gitignored, bukan ledger; `kernel.log` sha256 `9a46949a…`;
ringkasan `jev-summary.md` `fd00f459…` dan `jev-summary.json`
`72f1977d…`. Tidak ada payload HLE/baris suite/bobot model yang disalin.
Sumber: builder `7d6532f4…`, notebook 08 `69756320…`, adapter
`f5efc6aa…`, helper `d8752cad…`, `docs/06` §13 sha `7e82fd35…`.

**Batas klaim JEV.** Hanya hasil **as-scored pada public suite 0.3 beku**;
**bukan Full score** (public index adalah 20% Full score; 80% tes privat
maintainer tidak dijalankan/diakses); bukan klaim SOTA/clean-suite dan tidak
sebanding dengan suite/versi berbeda. `unsupported` dihitung salah; 37,48%
baris ter-scoring `unsupported` (52.538/140.178), sehingga indeks sangat
dipengaruhi coverage; 0 answered pada 9 benchmark. Evaluasi eksternal
eksploratif/post-hoc (`docs/06` §9), bukan endpoint primer pra-registrasi.
v1–v3 ERROR adalah kegagalan infrastruktur (bukan hasil); v4 run valid
pertama. Lisensi DecisionBank belum selesai; bobot publik HF atas arahan
pengguna dengan caveat.

## 5. Batas klaim

- **"Lebih ringan"**: didukung hitungan parameter (143,72M vs ~321,9M,
  `docs/02`), tidak berubah di Phase 2.
- **"Lebih akurat daripada Laya di DecisionBank"**: **tidak didukung** oleh
  endpoint primer pra-registrasi setelah koreksi label-order 2026-12-29
  (`docs/06` §14). Arah berbalik: **Laya-FT/A2 signifikan lebih akurat
  daripada arm2-FT pada keseluruhan test** (Δ arm2−Laya **−3,79 pp**, CI95
  [−4,33, −3,27], exact McNemar p=2,85e-45, n=21.399; Laya-FT 0.8026 vs
  arm2-FT 0.7646). arm2-FT tetap unggul signifikan pada qtype `score`
  (+3,11 pp) dan family `imdb` (+2,05), `j11_llm_router` (+2,52),
  `prosocial_safety` (+3,68); Laya-FT unggul signifikan pada qtype `choice`
  (−3,87), `noul` (−10,06) dan family `boolq` (−28,46), `helpsteer3_pref`
  (−4,44), `mnli` (−21,97); `rules_boolean` tidak signifikan (−0,29 pp,
  p=0,263). Tidak ada replikasi dev berpasangan
  (`unavailable_no_arm2_dev_per_row`; deskriptif A2 dev 0.6723 vs arm2-FT
  skalar 0.6374, A2 +3,49 pp tidak berpasangan); A1 adalah zero-shot (beda
  rezim) dan hanya deskriptif; single seed. Klaim pra-koreksi "+18,35 pp"
  tidak sah dan sudah dicabut.
- **RUN_FT**: klaim adaptasi hanya per dataset/sel yang lengkap sesuai tabel
  di atas; tidak ada klaim pooled lintas dataset; tidak ada klaim multi-seed
  (baru seed `20261224`; aturan varians butuh ≥3 seed selesai).
- Regresi dilaporkan eksplisit: refusal `phi4_disclaimer_stress` arm2-ft
  kalah dari laya (-24,603 pp, signifikan); beberapa sel lain negatif/tidak
  signifikan seperti di tabel.
- **JEV Decision Index**: hasil **as-scored pada public suite 0.3 beku**
  (v4 COMPLETE): public decision_index 1.61, raw 18.31, breadth_skill 1.56,
  coverage 0.5078; 140.178 baris ter-scoring (ok 87.640, unsupported 52.538),
  43 benchmark, 0 error; 0 answered pada 9 benchmark. **Bukan Full score**
  dan bukan klaim SOTA/clean-suite; tidak ada rescoring ad hoc sebagai hasil
  primer. Cacat historis builder SGD (`state.history` memuat future turns;
  upstream issue #274) diungkap menonjol di samping hasil (§4), di limitations
  ini, dan `†` pada baris SGD (`SGD/SGD-X`, 2.500 unsupported, shown not
  counted).
- **Lisensi**: status DecisionBank (campuran/tidak jelas) belum selesai;
  bobot publik HF atas arahan pengguna dengan caveat yang sudah didokumentasikan.

## 6. Reproduksibilitas & hash

- Analisis FT v3:
  `python3 scripts/stat_phase2_fresh_ft.py --pred-dir /tmp/opencode/ft-results-v3/results --zip results-summary/v4-fresh-ft/v3/next-laya-fresh-ft-results.zip --out-dir results-summary/v4-fresh-ft/stats --metrics-dir results-summary/v4-fresh-ft --manifests-dir data/manifests --transfer-cell-tests results-summary/v3-fresh-compare/stats/cell_tests.csv --bootstrap 4000 --seed 20261228`
- Output FT v3: zip `8b633210…` (lokal/gitignored, bukan ledger), manifest
  `28ced6d1…`, log `fd6c93ff…`;
  stats `summary.md` `e7ac6dd1…`, `cell_tests.csv` `a58dfcb4…`,
  `model_summary.csv` `8cee3299…`, `run_status.csv` `3b1bb83b…`,
  `adaptation_descriptive.csv` `42ce1cc3…`, `summary.json` `34f9caff…`,
  `validation.json` `81234230…`.
- Artefak kecil per-run (metrics.csv/json, ft-result.json, rank proof):
  `results-summary/v4-fresh-ft/runs/ft-<model>-<ds>/` (84 file, 68.673 B),
  disalin dari zip v3; prediksi mentah tetap di luar git.
- A1 (terkoreksi 2026-12-29): `a1-zs-summary.md`
  `9f114075538e1f486b503f53d8e7fd1fcfa63e749c97c3dcb7897d7337afd0a8`,
  `a1-zs-summary.json`
  `9eca38a660a80ffbd50b510bcb9ae35d5d663c2f4eebed05201895ec257a63fd`;
  `a1-zs/manifest.json` `03c76745…`, `verify-eval-zs.json` `2a86e0f9…`,
  `pred_rows_dev.jsonl.gz` `8474c7d3…`, `pred_rows_test.jsonl.gz`
  `e451bdcc…` (raw per baris, lokal/gitignored, bukan ledger), `metrics.csv`
  `c7ef29ea…`, `metrics.json` `e61920e8…`.
  Artefak pra-koreksi: `_archive_pre_label_fix/a1-zs/` (termasuk
  `pred_rows_{dev,test}.jsonl.gz` lokal/gitignored, bukan ledger).
- A2 (terkoreksi 2026-12-29): analisis `scripts/laya_decisionbank_donor.py`
  sha256 `694f266f73f10af49ef14858f3e3b7c5d8d2e94ae38fa4d5974ce64e95382349`;
  koreksi `scripts/recompute_laya_decisionbank_eval.py` sha256
  `de4a011d113b9fa554441e6867d2515f1dff8abf846d0cda6c8a7c6d11d0fdf7`;
  `analysis-summary.json` `99807ff2…`, `summary.md` `9d3e25ee…`,
  `primary_endpoint.csv` `bc33a6a7…`, `secondary_slices.csv` `bdc3aebb…`,
  `cluster_sensitivity.csv` `5c5bcc73…`, `truncation_sensitivity.csv`
  `8751748a…`, `dev_replication.csv` `a4d40a59…`, `a1_descriptive.csv`
  `64d184b4…`; `a2-ft/manifest.json` `908bc721…`,
  `verify-eval-after.json` `acd03c7f…`, `pred_rows_dev.jsonl.gz`
  `ad27a002…`, `pred_rows_test.jsonl.gz` `5fbe1627…` (raw per baris,
  lokal/gitignored, bukan ledger), `metrics.csv`
  `d4b51b49…`, `metrics.json` `13e9ab89…`. Artefak pra-koreksi:
  `_archive_pre_label_fix/a2-ft/` (termasuk `pred_rows_{dev,test}.jsonl.gz`
  lokal/gitignored) dan `_archive_pre_label_fix/stats/`.
  Checkpoint final `model.safetensors` sha256 `5b1be7ed…` (643.835.524 byte;
  dihapus dari zip setelah eval sukses).
- Lingkungan `laya 0.7.0`: wheel resmi `1.956.120 B` sha256
  `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`;
  dataset `muhammadyusufsintara/next-laya-laya-wheel` (READY); amendemen
  `docs/06` §11 (sha `c951342a…`), §12 (sha `229d5791…`), §13 (sha file
  `7e82fd35d3e5d654084544de3e32e69959f4cb09225cbd8159e23a6da81635e2`; prefix
  `229d5791…` utuh), dan §14 erratum koreksi label-order (sha file
  `4169fe58c3511ddab10c0286e2e79c88d98e3a53d4b4215fd6fbf0017849f57e`;
  prefix `7e82fd35…` utuh).
- JEV v4: builder `7d6532f4ae8af724156fcb1f34c10a135990f955c744af9c5b2c16f83e70785a`,
  notebook 08 `697563200983e081780b3f010c184a89b1c4a3974a011c6d82cb377cf51bf098`,
  adapter `f5efc6aa6a473362c15266dd67174a5eed9ee2ba17794daf0a57fa60a4548237`,
  helper `d8752cadb40b2fdae540db64056a712b27f7c64c506de9d7725e889c520406b8`;
  pinned kit commit `9eb2dbe2a358004c8782c66e40a83ac07b953fec`. Artefak:
  tarball `443397b1…` (19.902.079 B; lokal/gitignored, bukan ledger; sidecar
  `.sha256` juga lokal); `jev-summary.md` `fd00f459…`,
  `jev-summary.json` `72f1977d…`; `full/scores.json` `49da2731…`,
  `full/index.json` `0968f248…`, `full/eval-ranks.json` `9802acc3…`,
  `full/status.json` `080a500a…`, `full/results.jsonl.gz` `3b1ac5f0…` (raw
  per baris, lokal/gitignored, bukan ledger),
  `full/environment.json` `16addf80…`, `full/benchmark-summary.json`
  `3823d737…`, `suite-verify.json` `e3c7cbf1…`, `return-summary.json`
  `64bf37cb…`, `kernel.log` `9a46949a…`.
- Quota GPU Kaggle sebelum push JEV v4 (10:15 UTC): 6,07 jam terpakai / 23,93
  jam tersisa; sesaat setelah push (10:18:36 UTC): 6,12 jam terpakai / 23,88
  jam tersisa; setelah A2 v3 COMPLETE (11:07 UTC): 6,89 jam terpakai / 23,11
  jam tersisa; **setelah JEV v4 COMPLETE (13:48 UTC): 8,23 jam terpakai /
  21,77 jam tersisa** (reset 2027-01-02). Tidak ada sesi GPU aktif saat
  dokumen ditulis (FT v3, A1, A2 v3, JEV v4 COMPLETE; v1–v3 ERROR tidak
  aktif).
