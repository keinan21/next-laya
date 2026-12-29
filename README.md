# Next-Laya

![Next-Laya banner](docs/figures/gh_banner.jpeg)

Proyek mandiri: membuat **Laya yang lebih ringan dan lebih akurat**.

Next-Laya terpisah dari proyek **Saya** (judol Bahasa Indonesia). Notebook, data,
hasil, dan klaim Next-Laya tidak dicampur dengan Saya; jangan memakai champion Saya
sebagai klaim Next-Laya dan sebaliknya.

## Tujuan

- **Lebih ringan:** kandidat encoder lebih kecil dari Laya 322M. Arm 1 & 2 memakai
  `RikkaBotan/NexteraBERTv2-base` 128,75M + kepala Laya 2 layer = **143,72M** total.
- **Lebih akurat:** target akhir adalah akurasi lebih tinggi daripada baseline Laya
  pada arena keputusan yang sama. Arm 1 adalah diagnostik before/after; arm 2
  membandingkan **arm 1 → arm 2** (skala data). Baseline Laya donor sudah selesai
  (A1 zero-shot deskriptif; A2 full FT): setelah koreksi label-order 2026-12-29
  (`docs/06` §14), endpoint primer pra-registrasi `arm2-FT − Laya-FT` pada test
  DecisionBank = **−3,79 pp** (CI95 [−4,33, −3,27], exact McNemar p=2,85e-45,
  n=21.399) — **Laya-FT/A2 signifikan lebih akurat daripada arm2-FT secara
  keseluruhan test**. arm2-FT tetap unggul signifikan pada qtype `score`
  (+3,11 pp) dan family `imdb` (+2,05), `j11_llm_router` (+2,52),
  `prosocial_safety` (+3,68); Laya-FT unggul pada qtype `choice` (−3,87 pp),
  `noul` (−10,06 pp), dan family `boolq` (−28,46), `helpsteer3_pref` (−4,44),
  `mnli` (−21,97); replikasi dev berpasangan tidak tersedia
  (`unavailable_no_arm2_dev_per_row`).

Tautan link Kaggle/dataset/HF: [`docs/kaggle-links.md`](docs/kaggle-links.md).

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
  (gitignored). Bobot arm 2 dipublikasikan publik di Hugging Face
  (`https://huggingface.co/keinan21/next-laya`) **atas arahan pengguna**;
  lisensi/caveat DecisionBank (campuran, termasuk non-komersial dan unknown)
  **belum selesai** — tidak untuk komersial; lihat `docs/07` §5 dan
  `huggingface/README.md` bagian License.
- JEV Decision Index: **zero-shot evaluation only** bobot beku pada public suite
  0.3 (tanpa training/gradien/optimizer); tanpa generasi teks; adapter tidak
  memotong/menyaring opsi; tanpa `--upload`/leaderboard/private suite/`--fresh`;
  hanya dilaporkan as-scored pada suite beku, bukan Full score.

## Status: Phase 2 selesai (FT v3, Laya donor A1/A2, JEV v4); semua angka dari run COMPLETE tervalidasi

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


### Laya donor DecisionBank — A1 zero-shot (deskriptif) & A2 full fine-tune (endpoint primer)

Kernel A1: `muhammadyusufsintara/next-laya-laya-donor-a1` (COMPLETE; 2×T4 proof
rank 0/1 device 0/1, peak 1786,6/1783,1 MB; `verify-eval` PASS). Model
`convaiinnovations/laya-multilingual` @
`d271d5625fc09acfb6e28398584275fdbec9134f`, laya `0.7.0`; split DecisionBank
English yang sama (dev 15.621 / test 21.399); tanpa temperature scaling.

| Split | A1 zero-shot acc | A1 trunc | A2 (Laya-FT) acc | A2 trunc | arm2-FT acc |
|---|---:|---:|---:|---:|---:|
| dev (15.621) | 0.4987 | 19,60% | 0.6723 | 19,60% | 0.6374 (scalar terpublikasi) |
| test (21.399) | 0.4906 | 33,83% | 0.8026 | 33,83% | 0.7646 |

**Koreksi label-order A1/A2 (2026-12-29, erratum `docs/06` §14).** Review Oracle
Gate 2 memblokir A1/A2 karena `_eval_record` memakai indeks `label` opsi
dataset; untuk `noul`, target internal Laya berurutan `false/true` sedangkan
opsi dataset `true/false`, sehingga `correct`/`p_gold`/`accuracy`/`ECE`/
`brier_top1` salah. Metrik dihitung ulang deterministik di CPU dari
probabilitas tersimpan + baris dataset terverifikasi SHA256 (37.020 baris;
seluruh `loss` cocok 0.0; 12.311 baris `noul` `gold=1-label`; 21.399/21.399
test cocok `correct_after_raw` arm2-FT; tanpa run GPU ulang). Artefak
pra-koreksi diarsipkan di `_archive_pre_label_fix/` (53 file); log mentah
tetap berisi metrik pra-koreksi sebagai jejak audit.

A2 v3 (`muhammadyusufsintara/next-laya-laya-donor-a2`, COMPLETE 2026-12-29
11:06:37 UTC; A2 v1 ERROR di reload-gate dan v2 ERROR di instalasi sebelum
training — keduanya bukan hasil) dilatih 2 epoch / 6.682 update / 15.433,6 dtk,
seed `20261224`, tanpa fallback; 2×T4 proof `device_count=2`, `world_size=2`,
rank 0/1 device 0/1 Tesla T4, peak training 7.794,2/7.790,7 MB, peak eval
1.786,6/1.783,1 MB; `verify-eval` PASS; `claim_allowed=true`.

**Endpoint primer (pra-registrasi, exact two-sided paired McNemar, test
n=21.399):** arm2-FT benar 16.362 vs Laya-FT 17.174; **Δ −3,7946 pp**; CI95
paired bootstrap 4.000 resampel seed `20261228` **[−4,3274, −3,2711] pp**;
`b_arm2_only=1.260`, `c_laya_only=2.072`; `p_exact=2,8491e-45`. **Arah
berbalik: Laya-FT/A2 signifikan lebih akurat daripada arm2-FT secara
keseluruhan test.** **Hasil jujur per slice (BH dan Holm dalam famili
masing-masing):** arm2-FT unggul signifikan pada qtype `score` (+3,1058 pp)
dan family `imdb` (+2,0535), `j11_llm_router` (+2,5241), `prosocial_safety`
(+3,6772); Laya-FT unggul signifikan pada qtype `choice` (−3,8704 pp), `noul`
(−10,0615 pp), dan family `boolq` (−28,4623), `helpsteer3_pref` (−4,4413),
`mnli` (−21,9675); `rules_boolean` −0,2865 pp tidak signifikan (p=0,263).
Replikasi dev: `unavailable_no_arm2_dev_per_row` (tidak ada p-value dev;
deskriptif A2 dev 0.6723 vs arm2-FT scalar 0.6374, A2 +3,49 pp tidak
berpasangan). Sensitivitas: complete-case truncation (keduanya tidak
terpotong) n=14.099, Δ −5,9153 pp (p=4,05e−65); cluster sign-flip `group_id`
19.176 klaster, Δ −3,7946 pp, CI [−4,3542, −3,2495], `p_perm=4,99975e-05`
(lantai MC). A1 vs arm2-FT **deskriptif saja** (beda rezim): test +27,40 pp
(arm2 16.362 vs A1 10.499), dev +13,87 pp; A1 vs A2 deskriptif: test +31,19 pp,
dev +17,36 pp; tanpa p-value.
Rincian: [`docs/07-phase2-results.md`](docs/07-phase2-results.md) §3,
`results-summary/v4-laya-donor-decisionbank/stats/summary.md`.

### RUN_FT v3 — 12/12 complete (seed `20261224`, 2×T4)

Kernel `muhammadyusufsintara/next-laya-fresh-ft` v3: 12 run
`{decisiongator, routing, refusal} × {arm2, laya, julia, bekko}`, 2.653 baris
eval/model (10.612 total), 27 uji primer dalam 9 famili terkunci (ukuran
4/2/3 per dataset×baseline; tanpa pooling), 0 skip / 0 error, bukti 2-GPU tiap
run (`world_size=2`, `device_count=2`, rank 0/1 device 0/1, peak 1.830–9.695
MB). v2 (arsip) 9/12 complete; 3 sel Laya `eval_failed` karena bug `act_costs`
yang sudah diperbaiki; statistik resmi memakai v3.

- decisiongator vs laya: 2/4 BH (test/yes_no +7,292 pp q=0,0302; val/yes_no
  +6,818 pp q=0,0473); vs julia 4/4; vs bekko 0/4.
- routing vs laya: phi4_ood_test +3,293 pp q=0,0148; val tie; vs julia/bekko 0/2.
- refusal vs laya: **regresi** phi4_disclaimer_stress **−24,603 pp**
  q=1,8e−16; vs julia phi4 +8,730 pp q=0,0078; vs bekko 0/3.
- Adaptasi deskriptif vs `arm2-transfer`: routing +48,8 pp; refusal
  `phi4_disclaimer_stress` −10,317 pp. Truncation routing: arm2 37/748, laya 33,
  julia 29, bekko 4; dataset lain 0.

Rincian tabel lengkap: [`docs/07-phase2-results.md`](docs/07-phase2-results.md) §2,
`results-summary/v4-fresh-ft/stats/summary.md`.

### JEV Decision Index public suite 0.3 — v4 COMPLETE (as-scored suite beku; bukan Full score)

Kernel `muhammadyusufsintara/next-laya-jev-decision-index` v4, COMPLETE 2026-12-29
12:52:14 UTC; hanya **zero-shot evaluation** bobot beku `keinan21/next-laya`
@ `11c55a83a8f7c8552911e27071a0be7d75eac527` (weights sha256 `85f24b4c…`) pada
public suite 0.3 saja; tanpa training/gradien/optimizer, tanpa generasi teks,
tanpa `--upload`/leaderboard/suite privat/`--fresh`. Kit Decision Index dipin
`9eb2dbe2a358004c8782c66e40a83ac07b953fec` (v0.3 pre-fix); rebuild suite
byte-identik. 2×T4 proof: `world_size=2`, `device_count=2`, rank 0/1 device 0/1
Tesla T4, 70.310 baris/rank, peak 1.091,8/1.091,1 MB, `verified_disjoint=true`,
merged 140.620 baris terverifikasi, tanpa fallback 1-GPU. v1–v3 ERROR
seluruhnya kegagalan infrastruktur (bukan hasil); v4 run valid pertama.

| Metrik | Nilai |
|---|---:|
| Public decision_index 0.3 (`balanced_skill`) | **1.61** |
| Raw index (`balanced_raw`) | 18.31 |
| Breadth skill | 1.56 |
| Coverage | 0.5078 |
| Completed / complete | 140.178 / true |
| Counts (scoring) | ok 87.640; unsupported 52.538 |
| Benchmark | 43 (37 di indeks + 6 shown) |

**Pengungkapan wajib cacat suite beku (`docs/06` §13) — dibaca bersama hasil di
atas.** Suite Decision Index 0.3 beku mengandung cacat builder SGD yang
diketahui (isu upstream #274; diperbaiki setelah freeze di commit `2d7791c`):
pada `SGD-service-given-intent`, `state.history` ter-aliasing dan terserialisasi
dengan turn masa depan, bertentangan dengan prompt baris dan membocorkan
informasi setelah turn target. Kami melaporkan suite beku yang tidak diubah,
direbuild byte-identik dari commit pre-fix `9eb2dbe…` (artefak suite resmi di HF
tidak dapat diakses publik). Subset SGD bukan ukuran bebas leakage dan dapat
melebih-lebihkan performa pada famili tersebut. Pada run ini 2.500 request
`SGD/SGD-X†` semuanya `unsupported` (0 dijawab) dan benchmark ditampilkan tetapi
tidak dihitung dalam indeks 37 benchmark. Skor agregat **as-scored pada suite
beku**, bukan estimasi clean-suite, tidak boleh dipakai untuk klaim SOTA/
keunggulan suite bersih; hanya sebanding dengan run lain pada suite beku yang
sama. **Bukan Full score** (public index = 20% Full score; 80% tes privat
tidak dijalankan). `unsupported` dihitung salah; 37,48% baris ter-scoring
`unsupported`; 0 answered pada 9 benchmark (7 di indeks + 2 shown). Evaluasi
eksternal eksploratif/post-hoc (`docs/06` §9), bukan endpoint primer. Tabel
lengkap 43 benchmark (dengan `†` pada SGD/SGD-X) ada di
`results-summary/v5-jev-decision-index/jev-summary.md`.

### Perbandingan akurasi antar model (semua temuan)

Ringkasan konsolidasi seluruh temuan akurasi dari artefak committed. **Caveat
pembacaan:** semua angka berasal dari artefak terkoreksi; rezim berbeda
(zero-shot vs fine-tune; `arm2-transfer`/`arm2-ft` = DecisionBank-FT, A2 =
Laya donor FT); **tidak ada pooling lintas dataset**; **single seed**;
A1/A2 sudah dikoreksi label-order (`docs/06` §14, erratum); replikasi dev
arm2 per baris tidak tersedia (`unavailable_no_arm2_dev_per_row`).

**DecisionBank test (n=21.399), akurasi per slice:**

| Slice | n | A1 zero-shot | A2 Laya-FT | arm2-FT | Winner |
|---|---:|---:|---:|---:|---|
| overall | 21.399 | 0.4906 | 0.8026 | 0.7646 | Laya-FT |
| qtype choice | 9.198 | 0.5527 | 0.8890 | 0.8503 | Laya-FT |
| qtype score | 5.860 | 0.2206 | 0.5899 | 0.6210 | arm2-FT |
| qtype noul | 6.341 | 0.6501 | 0.8737 | 0.7731 | Laya-FT |
| family boolq | 2.094 | 0.9513 | 0.8744 | 0.5898 | A1 zs |
| family helpsteer3_pref | 2.094 | 0.1977 | 0.4589 | 0.4145 | Laya-FT |
| family imdb | 2.094 | 0.8395 | 0.8988 | 0.9193 | arm2-FT |
| family j11_llm_router | 8.835 | 0.3510 | 0.8910 | 0.9162 | arm2-FT |
| family mnli | 2.094 | 0.7053 | 0.8214 | 0.6017 | Laya-FT |
| family prosocial_safety | 2.094 | 0.3372 | 0.3926 | 0.4293 | arm2-FT |
| family rules_boolean | 2.094 | 0.5019 | 0.9962 | 0.9933 | Laya-FT (ns) |

Endpoint primer: arm2−Laya = **−3,79 pp**, CI95 [−4,33, −3,27],
b=1.260/c=2.072, p=2,85e−45. Dev deskriptif (tidak berpasangan): A1 0.4987,
A2 0.6723, arm2-FT scalar 0.6374. ECE: A2 0.0345, A1 0.1892. Truncation test:
A1 33,83%, arm2 ref 33,21%; complete-case Δ −5,92 pp (n=14.099, p=4,05e−65);
cluster 19.176 klaster Δ −3,79 pp CI [−4,35, −3,25], p_perm≈5e−5.

**Fresh v3 arena (29.194 baris berlabel, 66 sel), akurasi micro per dataset:**

| Dataset | n | arm2-transfer | laya-zs | julia-zs | bekko-zs | Best |
|---|---:|---:|---:|---:|---:|---|
| chris0035_enterprise | 1.855 | 0.6356 | 0.5472 | 0.5741 | 0.6496 | bekko |
| decisiongator | 4.346 | 0.6875 | 0.5957 | 0.5154 | 0.5676 | arm2-transfer |
| delvix_cyber | 14.538 | 0.3617 | 0.3307 | 0.3752 | 0.3911 | bekko |
| liveqa_moderation | 1.000 | 0.6270 | 0.3440 | 0.3150 | 0.4290 | arm2-transfer |
| tamarillo_refusal | 5.065 | 0.6746 | 0.5179 | 0.4956 | 0.5019 | arm2-transfer |
| tamarillo_routing | 2.390 | 0.5067 | 0.3008 | 0.4577 | 0.4707 | arm2-transfer |

Overall deskriptif micro/macro: arm2-transfer 0.5029/0.5582, bekko 0.4608/0.5150,
julia 0.4343/0.4521, laya 0.4144/0.4583. Sel berpasangan vs laya: 47 menang /
3 seri / 16 kalah (BH signifikan 35: 30+/5−; Holm 32: 28+/4−); vs julia 47/0/19
(BH 41: 31+/10−; Holm 30: 25+/5−); vs bekko 37/7/22 (BH 23: 17+/6−; Holm 18:
14+/4−). Rezim campuran (arm2-transfer FT vs lainnya zero-shot); tanpa klaim
pooled.

**FT v3, sel test/OOD kunci (12 run complete, 2×T4, 10.612 baris eval):**

| Cell | n | arm2-ft | laya-ft | julia-ft | bekko-ft | Best |
|---|---:|---:|---:|---:|---:|---|
| decisiongator test/yes_no | 480 | 0.7438 | 0.6708 | 0.5646 | 0.7083 | arm2-ft |
| decisiongator test/choices | 80 | 0.7250 | 0.6125 | 0.4750 | 0.6625 | arm2-ft |
| routing phi4_ood_test | 334 | 0.9820 | 0.9491 | 0.9671 | 0.9581 | arm2-ft |
| refusal phi4_disclaimer_stress | 252 | 0.7421 | 0.9881 | 0.6548 | 0.7857 | laya-ft |

Catatan sel validation/synth: decisiongator val/yes_no 352 (arm2 0.7727 /
laya 0.7045 / julia 0.5795 / bekko 0.7273), val/choices 34 (arm2 0.6176 /
laya 0.6176 / julia 0.3824 / bekko 0.6471); routing val (414) dan refusal
synth_stress_test (534)/synth_val (173) semua 1.0000. Berpasangan (BH per
dataset): decisiongator vs laya 2/4, vs julia 4/4, vs bekko 0/4; routing vs
laya phi4 +3,29 pp q=0,0148 (vs julia/bekko 0/2); refusal vs laya phi4
−24,60 pp q=1,8e−16 (regresi), vs julia phi4 +8,73 pp q=0,0078, vs bekko
0/3. Adaptasi vs arm2-transfer (deskriptif): routing +48,8 pp; refusal phi4
−10,32 pp. Truncation routing: arm2 37/748, laya 33, julia 29, bekko 4.

**JEV Decision Index (bukan akurasi):** public decision_index 1.61, coverage
0.5078, 43 benchmark, 0 error; bukan Full score/SOTA; pengungkapan wajib suite
beku SGD (`SGD/SGD-X†`) di bagian JEV di atas.

**Temuan hardening:**

- Erratum label-order A1/A2 membalik arah endpoint primer; artefak pra-koreksi
  diarsipkan (`_archive_pre_label_fix/`) dan log mentah tetap jejak audit.
- Kegagalan FT v2 (3 sel Laya `eval_failed`, bug `act_costs`) diperbaiki; v3
  12/12 complete yang dipakai.
- JEV v1–v3 ERROR infrastruktur, bukan hasil; v4 run valid pertama.
- Release hygiene: 111 test, MANIFEST 353 file, rilis Gate 3 commit `fb60413`;
  lisensi belum terselesaikan (NOTICE saja, bukan LICENSE), upload HF publik
  atas arahan pengguna.
- Batasan: single seed, truncation ±33%, replikasi dev tidak tersedia,
  37,48% baris scoring JEV `unsupported` (coverage 0,5078).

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
| `notebooks/04-fresh-ft.ipynb` | Notebook RUN_FT 12-run (2×T4) |
| `notebooks/05-laya-donor-a1.ipynb`, `notebooks/06-laya-donor-a2.ipynb` | Notebook Laya donor A1 zero-shot & A2 full FT (2×T4) |
| `notebooks/08-jev-decision-index-kaggle.ipynb` | Notebook JEV Decision Index public 0.3 zero-shot (2×T4, tanpa upload/privat) |
| `docs/06-sota-hardening-protocol.md` | Protokol beku + amendemen append-only (§9–§18) |
| `docs/05-statistical-analysis.md` | Analisis statistik fresh v3 (per sel, sensitivitas, kalibrasi) |
| `docs/figures/` | Gambar Pareto/heatmap (PNG+PDF) dari `stat_fresh_compare.py` |
| `docs/kaggle-links.md` | Daftar link kernel/dataset/HF + status + kuota GPU |
| `huggingface/README.md` | Sumber model card HF (`keinan21/next-laya`; diunggah ke HF) |
| `results-summary/v3-fresh-compare/stats/` | Statistik fresh v3 + `robustness/` (sensitivitas) |
| `docs/07-phase2-results.md` | Hasil Phase 2 tervalidasi (FT v3, A1/A2, JEV v4) + batas klaim |
| `notebooks/07-jev-decision-index-colab.ipynb` | Notebook Colab historis/superseded (tidak dipakai; aktif: notebook 08) |
| `results-summary/v4-fresh-ft/` | RUN_FT v3 (12/12) + stats/runs kecil committed; zip `v3/`/`v2/` lokal/gitignored (bukan ledger) |
| `results-summary/v4-laya-donor-decisionbank/` | Metrics/stats/manifest kecil A1/A2 committed; `pred_rows*.jsonl.gz` lokal/gitignored (bukan ledger) |
| `results-summary/v5-jev-decision-index/` | Ringkasan/metadata kecil committed; tarball, `.sha256`, `full/results.jsonl.gz`, sample20/smoke jsonl lokal/gitignored (bukan ledger; bukan Full score) |
| `scripts/stat_fresh_compare.py` | Statistik utama fresh v3 + 4 gambar |
| `scripts/stat_robustness.py` | Sensitivitas cluster/truncation/kalibrasi fresh v3 |
| `scripts/stat_phase2_fresh_ft.py` | Statistik RUN_FT v3 (27 uji primer) |
| `scripts/laya_decisionbank_donor.py` | Harness Laya donor A1/A2 (`prepare`/`eval-worker`/`ft-worker`/`analyze`/`selftest`) |
| `scripts/recompute_laya_decisionbank_eval.py` | Koreksi CPU deterministik metrik A1/A2 (label-order) |
| `scripts/jev_next_laya_engine.py`, `scripts/jev_kaggle_two_gpu.py` | Adapter Decision Index + helper 2-rank/merge |
| `scripts/test_jev_*.py` | Test CPU adapter & helper JEV |
| `scripts/build_*notebook*.py` | Builder notebook deterministik (hash disematkan) |
| `scripts/upload_next_laya_hf.py` | Uploader HF repo/card (guard `--public` + `--i-have-license-clearance`; token tidak dicetak) |
| `requirements-kaggle.txt`, `requirements-analysis.txt` | Pin lingkungan Kaggle T4×2 dan analisis CPU |
| `environments/kaggle-run-versions.json` | Ekstraksi versi paket dari manifest/run Kaggle |
| `scripts/build_manifest_sha256.py`, `scripts/check_release.sh` | Generator/verifikasi `MANIFEST` + cek rilis lokal |
| `tests/`, `Makefile`, `.github/workflows/checks.yml` | Unit test CPU, target lokal, CI |
| `MANIFEST.sha256`, `MANIFEST.json` | Ledger SHA-256 artefak rilis + provenance (scope/eksklusi di README) |
| `NOTICE.md` | Notice lisensi/provenance (bukan lisensi; tanpa clearance) |
| `results/arm1-decisionbank-nextera-hasil.zip` | Zip lokal 255 MB termasuk bobot + prediksi per baris (tidak di-commit) |
| `results/arm2-decisionbank-nextera-hasil.zip` | Zip lokal 255 MB termasuk bobot + prediksi per baris (tidak di-commit) |

## Reproduksi

### Analisis CPU (statistik & gambar)

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-analysis.txt
python3 scripts/stat_fresh_compare.py
python3 scripts/stat_robustness.py
python3 scripts/stat_phase2_fresh_ft.py
python3 scripts/laya_decisionbank_donor.py analyze \
  --a2-dir results-summary/v4-laya-donor-decisionbank/a2-ft \
  --a1-dir results-summary/v4-laya-donor-decisionbank/a1-zs \
  --ref-dir results/arm2-decisionbank-nextera-full/out \
  --out results-summary/v4-laya-donor-decisionbank/stats
```

- Default `--pred-dir`/`--zip` di `stat_fresh_compare.py`, `stat_robustness.py`,
  dan `stat_phase2_fresh_ft.py` menunjuk ke `/tmp/opencode/...` (lokal, tidak
  ada di repo); prediksi mentah per baris tidak di-commit/gitignored. Arahkan
  `--pred-dir`/`--zip` ke hasil kernel yang diunduh (ekstrak
  `next-laya-fresh-results.zip` / `next-laya-fresh-ft-results.zip`) atau lihat
  `--help` tiap skrip.
- `laya_decisionbank_donor.py analyze` memerlukan referensi arm2 lokal
  `results/arm2-decisionbank-nextera-full/out` (dari zip arm2 lokal,
  gitignored) atau `--ref-test-csv`; lihat `analyze --help`.
- Ringkasan yang committed (masuk ledger): CSV metrik v3 +
  `results-summary/v3-fresh-compare/stats/` (termasuk `robustness/`); artefak kecil
  RUN_FT v3 (`v3/` manifest/log, `runs/`) + `results-summary/v4-fresh-ft/stats/`;
  metrics + `stats/` terkoreksi + manifest/verify kecil di
  `results-summary/v4-laya-donor-decisionbank/`; ringkasan (`jev-summary.md/json`),
  log, dan metadata kecil di `results-summary/v5-jev-decision-index/`.
- Lokal/gitignored, bukan ledger: `results-summary/v4-fresh-ft/v3/next-laya-fresh-ft-results.zip`
  (dan `v2/` zip); `pred_rows_{dev,test}.jsonl.gz` di
  `results-summary/v4-laya-donor-decisionbank/` (termasuk `_archive_pre_label_fix/`);
  `next-laya-jev-decision-index-return.tar.gz` + `.sha256`, `full/results.jsonl.gz`,
  serta `sample20/results.jsonl`, `smoke/results.jsonl`, `smoke/smoke.jsonl` di
  `results-summary/v5-jev-decision-index/`. Semua pola `results-summary/**/*.jsonl`,
  `*.jsonl.gz`, `*.tar.gz`, `*.tar.gz.sha256`, `*.tgz` (plus `*.zip`) gitignored dan
  dikecualikan dari `MANIFEST`. Menjalankan ulang statistik fresh v3 / FT v3 dari nol
  memerlukan prediksi mentah lokal di luar repo (unduhan kernel).

### Kernel Kaggle (2×T4)

```bash
pip install -r requirements-kaggle.txt
```

- Jangan `pip install torch` di Kaggle: torch/CUDA berasal dari image Kaggle;
  notebook 04–06 dan 08 memeriksa ketat `torch == 2.11.0+cu130`,
  `transformers==5.20.2`, `laya==0.7.0`. `laya 0.7.0` dipasang dari wheel resmi
  `laya-0.7.0-py3-none-any.whl` (sha256
  `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`, dataset
  privat `next-laya-laya-wheel`) karena `0.7.0` dihapus dari PyPI.
- Latih/eval paralel wajib 2×T4: `torchrun --standalone --nproc_per_node=2`,
  tanpa fallback 1 GPU (gagal loud bila GPU < 2 atau `world_size != 2`).
- Notebook 01–02 memakai pin historis `transformers>=5` (teks beku; tidak
  diubah). Kernel ID, dataset input, dan riwayat kuota di `docs/kaggle-links.md`.

## Verifikasi artefak

```bash
python3 scripts/build_manifest_sha256.py --check
sha256sum -c MANIFEST.sha256
bash scripts/check_release.sh
python3 -m unittest discover -s tests -v
```

- Scope `MANIFEST.sha256`/`MANIFEST.json`: `README.md`, `NOTICE.md`, `.gitignore`,
  docs, figures, `data/manifests/audit.json`, `results-summary/**` dikurangi pola
  mentah `*.jsonl`, `*.jsonl.gz`, `*.tar.gz`, `*.tgz`, `*.tar.gz.sha256`, `*.zip`,
  `scripts/*.py` + `scripts/check_release.sh`, notebooks, `huggingface/README.md`,
  requirements, `environments/`, `Makefile`, CI, tests (lihat header
  `MANIFEST.json`). `MANIFEST.sha256`, `MANIFEST.json`, dan
  `scripts/build_manifest_sha256.py` dikecualikan dari ledger sendiri
  (menghindari chicken-and-egg saat regenerate).
- Eksklusi: `results/**`, `raw/**`, bobot (`*.safetensors`, `*.pt`), `*.zip`,
  dan di bawah `results-summary/` hanya file mentah/arsip duplikat (`*.jsonl`,
  `*.jsonl.gz`, `*.tar.gz`, `*.tgz`, `*.tar.gz.sha256`); plain `*.gz` lain tidak
  dikecualikan. Juga `.slim/`, `__pycache__/`, file gitignored lain, serta
  `data/manifests/*.jsonl` (gitignored; dibangun ulang dari raw terpin +
  `data/manifests/audit.json` via `scripts/build_manifests.py`, perintah:
  `python3 scripts/build_manifests.py --raw <pinned-raw-dir> --out data/manifests`).
- Hash mengesahkan byte saat generasi; regenerate `MANIFEST` setelah setiap
  edit; `MANIFEST.json` mencatat git HEAD dan status dirty.
- Verifikasi manual HF (butuh network/token, tidak di CI): bandingkan sha256
  README remote dengan `sha256sum huggingface/README.md`, mis.:
  `python3 -c 'import hashlib,pathlib; from huggingface_hub import hf_hub_download; p=hf_hub_download("keinan21/next-laya","README.md",repo_type="model"); print(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest())'`.

## Provenance data dan lisensi

- **DecisionBank** (`jgeuter/DecisionBank`) berlisensi campuran (`license: other`):
  subset `unknown`, `non-komersial`, `research-only`, `cc-by-nc`; dataset card:
  **"Do not use this data commercially."** Tidak ada izin eksplisit untuk
  redistribusi bobot turunan (derived weights); clearance belum ada.
- **Upload publik HF** (`keinan21/next-laya`) dilakukan **atas arahan pengguna**
  (2026-12-28) meskipun audit lisensi belum selesai; risiko dicatat di model
  card, `docs/06` §7, dan [`NOTICE.md`](NOTICE.md). Bukan clearance; tidak
  untuk komersial.
- **Dataset fresh v3** (arena perbandingan, tidak dipakai melatih arm 2):
  Delvix non-komersial riset, Chris0035 CC-BY-4.0, Tamarillo Apache-2.0,
  DecisionGator CC0, LiveQA CC0 (lihat tabel `docs/03`); lisensi dataset ini
  tidak tercakup lisensi bobot HF.
- **Upstream**: `RikkaBotan/NexteraBERTv2-base` MIT; model Laya dan paket
  `laya` Apache-2.0.
- Tidak ada file `LICENSE` root; kode asli repo belum dilisensikan ulang.
  Lihat [`NOTICE.md`](NOTICE.md), `docs/06` §7, dan bagian License pada
  [`huggingface/README.md`](huggingface/README.md).

## Langkah berikutnya

- **Multi-seed** (allowlist `{20261224, 20261225, 20261226}`; seed default
  `20261224`): varians hanya dilaporkan setelah ≥3 seed selesai; belum ada.
- **Truncation/panjang** — test 33,83% (Laya-A1/A2) dan 33,21% (arm2) terpotong;
  `score` tetap qtype terlemah; complete-case sensitivity mempertahankan arah.
- **Lisensi** DecisionBank campuran/unknown/non-komersial belum selesai; bobot
  publik HF atas arahan pengguna dengan caveat, bukan clearance.
- **Release hygiene Phase 3** (2026-12-29): tersedia requirements lock
  (`requirements-kaggle.txt`, `requirements-analysis.txt`), ledger
  `MANIFEST.sha256`/`MANIFEST.json` + `scripts/build_manifest_sha256.py`,
  test CPU `tests/` + `scripts/check_release.sh` + CI
  `.github/workflows/checks.yml`, `environments/kaggle-run-versions.json`, dan
  `NOTICE.md`; verifikasi di bagian "Verifikasi artefak".
- Jangan pakai test untuk seleksi ambang; JEV tetap eksploratif as-scored suite
  beku, tanpa rescoring ad hoc sebagai hasil primer.
