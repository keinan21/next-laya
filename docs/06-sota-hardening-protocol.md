# Next-Laya — Addendum protokol hardening klaim (SOTA-readiness)

Tanggal: 2026-12-28. Status: **dikunci sebelum analisis/run baru** pada addendum ini.
Dokumen ini melengkapi [`docs/03`](03-fresh-comparison-protocol.md); protokol
fresh v3 tidak diubah. Semua hasil lama di [`docs/04`](04-fresh-comparison-results.md)
dan [`docs/05`](05-statistical-analysis.md) sudah dilihat, sehingga analisis
ulang data v3 di bawah bersifat **sensitivitas / eksploratif**, bukan
konfirmatori baru. Run GPU baru di §4–§5 adalah konfirmatori untuk klaim baru.

## 1. Batas klaim yang masih berlaku

- Tidak ada klaim pooled lintas dataset. Unit utama tetap sel
  `dataset × split × task`; ringkasan overall/mikro hanya deskriptif.
- `arm2-transfer` adalah DecisionBank-FT (transfer); `laya-zs`, `julia-zs`,
  `bekko-zs` adalah zero-shot. Kedua rezim harus dilabeli eksplisit.
- Klaim "SOTA" tidak boleh dibuat dari perbandingan 4 model ini saja. Klaim
  maksimal yang boleh disusun adalah klaim relatif terhadap baseline yang
  benar-benar dijalankan, per sel/dataset, dengan ketidakpastian dan regresi
  yang dilaporkan.
- Semua sel yang gagal/skip/terpotong dilaporkan; tidak ada penggantian sel.
- Tidak ada fitting suhu/kalibrasi pada split test fresh.

## 2. Sensitivitas data fresh v3 (sudah ada; non-konfirmatori)

Metrik utama tetap akurasi argmax dari probabilitas raw. Tiga analisis
ditambahkan dan dilaporkan lengkap untuk 66 sel × 3 baseline:

### 2.1 Inferensi cluster-robust per sel

Kunci klaster per sel (satu baris = satu unit; kunci hanya pengelompokan bila
ada skenario berulang):

| dataset | kunci klaster dalam sel | catatan |
|---|---|---|
| decisiongator | `meta.group` | beberapa pertanyaan berbagi state/group |
| liveqa_moderation | `meta.session_id` | antrean moderasi per sesi |
| tamarillo_refusal | `meta.pair_id` | pasangan item refusal |
| chris0035_enterprise | `meta.case_id` | unik dalam sel; kasus sama muncul lintas task |
| delvix_cyber | `meta.case_id` | unik dalam sel; kasus sama muncul lintas task |
| tamarillo_routing | `uid` | tidak ada pengulangan dalam sel |

Asumsi baris independen pada McNemar bisa anti-konservatif untuk sel yang
berklaster. Sensitivitas: untuk tiap sel dan baseline, mis. `d_i = b_i − c_i`
adalah kontribusi klaster `i` terhadap jumlah benar arm2 − baseline; uji
**cluster sign-flip permutation dua sisi** atas `Σ_i s_i d_i`, `s_i ∈ {−1,+1}`
(semua `2^k` pola bila `k ≤ 16`; selain itu 20.000 resampel Monte Carlo seed
`20261228`, dengan koreksi `(count+1)/(n_perm+1)`), p-value dilaporkan bersama
BH dalam keluarga 66 sel per baseline. CI 95% delta memakai cluster bootstrap
4.000 resampel (seed sama). Sel dengan `k = n` identik dengan uji baris; tetap
dilaporkan. Uji ini **sensitivitas**, bukan pengganti uji utama yang sudah
dilaporkan.

**Amendemen pasca-data (2026-12-28).** Saat run sensitivitas §2.1, sel
`tamarillo_refusal / phi4_disclaimer_stress / refusal` ditemukan memiliki
`meta.pair_id` bernilai `null` pada `252/252` baris (`252` berlabel), sehingga
kunci yang terdokumentasi di tabel di atas tidak dapat dipakai. Ditambahkan
fallback terdokumentasi: gunakan `meta.topic` untuk sel tersebut → `30` klaster
(ukuran `18×6` (18 klaster × 6 baris) dan `12×12` (12 klaster × 12 baris)).
Hasil sel ini dilaporkan bersama caveat fallback ini. Amendemen ini dicatat
eksplisit dan tidak mengubah teks beku di atas; **uji utama tetap McNemar eksak
baris-level** yang sudah ada (uji cluster tetap sensitivitas, bukan pengganti).

**Amendemen implementasi `k = n` (2026-12-28, pasca-Gate 1).** Teks beku di
atas menyatakan sel dengan `k = n` identik dengan uji baris. Secara matematis
enumerasi eksak seluruh `2^k` pola sign-flip untuk klaster singleton memang
sama dengan McNemar eksak dua sisi berpasangan atas pasangan diskordan
`(b, c)`, tetapi implementasi awal script memakai 20.000 resampel Monte Carlo
untuk semua `k > 16`; karena 49 sel per baseline berklaster unik (`k = n`) dan
semuanya `n ≥ 28`, seluruh 49 sel tersebut memakai MC, sehingga p bisa berbeda
di batas dari uji baris. Implementasi diperbaiki: untuk `k = n` dipakai
`binomtest(b, b+c, 0.5).pvalue` (McNemar eksak dua sisi, `p = 1` bila
`b + c = 0`); untuk `k < n` (17 sel per baseline: 6 exact `2^k` untuk `k ≤ 16`,
11 MC 20k dengan koreksi `+1`) logika lama dipertahankan. Hasil baru (BH/Holm
dalam keluarga 66 sel per baseline; `p_method` di `cluster_tests.csv`):
`laya-zs` BH **37** (32+/5−), Holm **28** (24+/4−); `julia-zs` BH **40**
(30+/10−), Holm **28** (23+/5−); `bekko-zs` BH **23** (17+/6−), Holm **15**
(11+/4−). Perubahan vs implementasi awal hanya pada `julia-zs`: BH 39 → 40
(sel `delvix_cyber/track2/recommended_action`, Δ −5,67 pp, q_BH 0,0495 menjadi
signifikan) dan Holm 29 → 28 (sel `delvix_cyber/track3/business_impact`,
Δ +13,33 pp, q_Holm 0,0587 tidak lagi < 0,05). Teks beku di atas tidak diubah.

### 2.2 Sensitivitas truncation

Flag `truncated` per baris per model sudah tersedia di prediksi. Untuk tiap
pasangan (arm2, baseline) dan sel:

1. **Complete-case**: keluarkan baris yang terpotong pada salah satu model;
   hitung ulang `n`, akurasi kedua model, delta (pp), McNemar eksak dua sisi,
   BH dalam 66 sel per baseline. Laporkan berapa sel yang tetap signifikan dan
   apakah regresi besar bertahan.
2. **Tabulasi silang truncation** per sel: `both`, `arm2_only`, `base_only`,
   `neither`, beserta delta pada tiap strata bila n cukup.
3. Korelasi Spearman deskriptif antara `truncation_rate(arm2) −
   truncation_rate(baseline)` dan delta akurasi tingkat sel.

Tidak ada klaim baru dari subset non-truncated; ini menguji apakah perbedaan
protokol/truncation menjelaskan regresi.

### 2.3 Kalibrasi dan selective risk (deskriptif per sel)

Dari probabilitas raw: ECE 15-bin (semantik `laya.common.ece_score`), Brier
multiclass, rata-rata confidence, risiko pada coverage `{0.5, 0.7, 0.8, 0.9,
1.0}` (pilih baris paling yakin per sel; risiko = 1 − akurasi), dan AURC
(area di bawah risk–coverage). Dilaporkan per sel per model; ringkasan
perbandingan hanya hitungan sel menang/seri/kalah. Tidak ada fitting
temperature baru.

### 2.4 Diagnosis regresi (eksploratif)

Untuk sel regresi besar arm2 (Delvix `recommended_action` track1/2,
`has_prompt_injection` track1/2/4, `verdict`; Chris T3/T5) dan pembanding
yang relevan: distribusi label, confusion matrix, tingkat truncation,
irisan baris salah-benar, serta stratifikasi meta yang tersedia
(`family`, `evidence`, `question_variant`, `condition`, `mismatch`,
`injection_style`). Ini eksploratif untuk hipotesis, bukan uji konfirmatori.

## 3. Prinsip pelaporan hasil baru

- Uji utama per sel: McNemar eksak dua sisi; BH dalam keluarga sel per
  baseline; Holm dilaporkan lebih ketat. Ukuran efek (pp) + CI 95% selalu
  disertakan; signifikansi tanpa ukuran efek tidak cukup.
- Semua sel (menang, seri, kalah) dilaporkan; regresi tidak boleh disembunyikan.
- Bila ada run yang gagal/timeout/parsial: tulis apa adanya, jangan
  mengganti protokol/seed di tengah jalan.
- Klaim naratif hanya boleh menyebut arah yang didukung uji pada sel/dataset
  yang selesai; tidak ada klaim "universal" atau "state of the art" absolut.

## 4. Run baru A — baseline donor Laya di DecisionBank

Tujuan: menutup syarat klaim DecisionBank yang selama ini belum diuji.
Data dan split sama persis dengan [`docs/02`](02-arm-decisionbank-nextera-full.md):
`jgeuter/DecisionBank` @ `fbeee67758966fe78bfb008b28fc771924c0bc71`, subset
`DecisionBank-260k`, filter Inggris terkunci, split level family
(`TEST_FAMS`/`DEV_FAMS`), dev 15.621 baris dan test 21.399 baris. Verifikasi
`uid`/label/urutan baris harus identik dengan keluaran arm2.

Model: `convaiinnovations/laya-multilingual` @
`d271d5625fc09acfb6e28398584275fdbec9134f`, format native Laya
(`laya.common.build_sequence`, `MAX_LEN=512`, `HEAD_MAX_LEN=256`, potong
kanan, state dipertahankan) dan gate 2×T4 seperti protokol lain.

- **A1 — Laya donor zero-shot**: evaluasi checkpoint upstream pada dev/test
  tanpa training. Metrik: akurasi/loss/ECE/Brier per qtype dan per family,
  overall mikro test (satu dataset, bukan pooling lintas dataset). Pembanding
  arm2-FT adalah **beda rezim**; hanya deskriptif.
- **A2 — Laya donor fine-tuned (wajib untuk klaim setara)**: full fine-tune
  Laya pada pool train DecisionBank yang sama (213.777 baris), soft CE 2
  epoch, effective batch 64, seed `20261224`, `MAX_LEN=512`,
  `HEAD_MAX_LEN=256`; LR encoder/head `2,5e-5`/`1e-4`, cosine warmup 3%,
  AdamW wd 0,01, grad clip 1,0. Jika memori T4 memaksa, micro-batch boleh
  diturunkan dengan grad-accum dinaikkan agar effective batch tetap 64 dan
  dicatat eksplisit; tidak ada early stopping/selection di test. Evaluasi
  dev/test pada baris yang sama dengan arm2.

> **Amendemen pra-run A2 (2026-12-28, sebelum A2 dijalankan; teks beku di atas dipertahankan).** Resep arm2-FT aktual (`docs/02`; `notebooks/02-decisionbank-nextera-full.ipynb`) memakai `torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=1e-6)` dengan `scheduler.step()` setelah tiap update, **tanpa warmup**; `docs/02` mencatat “cosine, min LR 1e-6”. Frasa “cosine warmup 3%” pada §4 A2 adalah salah kutip dari resep FT fresh (`docs/03`), bukan resep arm2-FT. Karena endpoint A2 membandingkan arm2-FT yang sudah dilatih dengan resep aktual tersebut dan belum ada hasil A2 yang dilihat, A2 dijalankan dengan cosine tanpa warmup (`T_max=total_updates`, `eta_min=1e-6`, step per update) agar resep pelatihan identik dengan arm2-FT. Parameter lain §4 A2 tetap: 2 epoch, effective batch 64, seed `20261224`, LR encoder/head `2,5e-5`/`1e-4`, AdamW wd `0,01`, grad clip `1,0`, `MAX_LEN=512`, `HEAD_MAX_LEN=256`, tanpa early stopping/selection di test. Endpoint utama dan analisis sekunder tidak berubah. Amendemen dicatat sebelum run/result A2 ada.

**Bagian dari amendemen pra-run 2026-12-28 — pra-registrasi rencana analisis sekunder DecisionBank (sebelum run A1/A2).**

- **Primer**: McNemar eksak dua sisi berpasangan baris `arm2-FT − Laya-FT` pada 21.399 baris test, satu perbandingan utama tanpa koreksi ganda; CI 95% paired bootstrap 4.000 resampel seed `20261228`.
- **Sekunder**: per qtype (3: choice/score/noul) dan 7 family test, dengan koreksi BH (dan Holm dilaporkan) dalam keluarga masing-masing; replikasi internal pada dev memakai prosedur sama; sensitivitas cluster-robust sign-flip memakai `group_id` mentah (fallback `family`) dengan exact McNemar bila k=n, exact 2^k bila k≤16, dan 20.000 MC untuk k>16, mengikuti `scripts/stat_robustness.py` (seed `20261228`).
- **A1 (zero-shot) vs arm2-FT**: deskriptif saja, beda rezim; bukan klaim utama.

**Endpoint utama A2**: akurasi test keseluruhan arm2-FT − Laya-FT diuji
McNemar eksak dua sisi berpasangan baris (satu perbandingan utama; tanpa
koreksi ganda), CI 95% paired bootstrap 4.000 resampel seed `20261228`;
sekunder: per qtype (choice/score/noul) dan 7 family test dengan BH dalam
keluarga tersebut, serta dev sebagai replikasi internal. Jika A2 tidak
selesai, klaim "lebih akurat daripada Laya di DecisionBank" tetap **belum
sah**; A1 hanya dilaporkan sebagai referensi zero-shot.

## 5. Run baru B — fine-tune target fresh (`RUN_FT`)

Mengikuti §Fine-tune target [`docs/03`](03-fresh-comparison-protocol.md)
tanpa perubahan: 12 run `{decisiongator, routing, refusal} × {arm2, laya,
julia, bekko}`, train set sesuai `FT_SETS`, resep terkunci (2 epoch, seed
`20261224`, effective batch 64, LR native per model, tanpa seleksi test),
evaluasi pada sel eval yang ditetapkan (DecisionGator 4 sel, routing 2 sel,
refusal 3 sel), probabilitas raw.

**Endpoint utama per sel**: akurasi `arm2-ft-<ds>` − `<baseline>-ft-<ds>`
dengan McNemar eksak dua sisi; BH dalam keluarga seluruh sel eval untuk
dataset itu per baseline (4/2/3 sel), Holm dilaporkan. Perbandingan
`arm2-ft-<ds>` vs `arm2-transfer` (sebelum FT target) deskriptif untuk
mengukur adaptasi. Sel yang belum selesai ditulis belum dijalankan.

## 6. Multi-seed dan run tambahan (hanya bila kuota/waktu cukup)

- Seed yang diizinkan: `20261224` (sudah ada), `20261225`, `20261226`.
  Semua seed yang selesai dilaporkan; tidak memilih seed terbaik. Klaim
  varians antar-seed hanya bila ≥3 seed selesai untuk run yang sama.
- Run tambahan yang direncanakan hanya setelah A2/B selesai: benchmark
  latency/memori terkontrol (batch dan panjang tetap, warmup, berulang,
  tanpa preprocessing), dan baseline encoder modern. Tidak ada klaim atas
  run yang tidak selesai.

## 7. Rilis bobot dan lisensi

- Audit lisensi wajib sebelum rilis publik. `jgeuter/DecisionBank` berlabel
  `license: other (mixed)` dengan subset `unknown`, `non-commercial`,
  `research-only`, dan `cc-by-nc`; lisensi encoder NexteraBERTv2-base MIT,
  Laya Apache-2.0, tetapi data latih DecisionBank membatasi redistribusi.
- Upload bobot ke Hugging Face dilakukan sebagai repo **privat** (atau
  dibatasi) untuk kebutuhan riset sampai audit lisensi selesai; model card
  wajib mencantumkan status lisensi, batasan, hasil saat ini, dan caveat.
  Rilis publik hanya setelah ada dasar lisensi yang jelas.
- Bobot tidak di-commit ke git. Bila bobot sudah terverifikasi di HF,
  salinan lokal boleh dihapus; checksum SHA-256 dan revisi HF dicatat.

**Catatan pasca-audit (2026-12-28).** Pengguna secara eksplisit mengarahkan
upload publik meskipun audit lisensi belum selesai. Repo
https://huggingface.co/keinan21/next-laya kini **publik**; model card
mencantumkan status lisensi campuran/belum terselesaikan dan tidak ada izin
komersial/redistribusi yang jelas. Salinan lokal `model.safetensors` telah
dihapus setelah verifikasi checksum LFS SHA-256
`85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`
(287.471.824 byte). **Risiko lisensi tetap ada** dan belum terselesaikan:
kewajiban/restriksi data latih DecisionBank (`license: other (mixed)`; subset
`unknown`, `non-commercial`, `research-only`, `cc-by-nc`) dapat membatasi
penggunaan/redistribusi bobot meskipun bobot tersedia publik. Keputusan
tersebut diambil oleh pengguna; dokumen ini mencatat status apa adanya, bukan
sebagai izin lisensi.

## 8. Artefak dan reproduksi

Semua keluaran baru ditulis deterministik di
`results-summary/v3-fresh-compare/stats/` (sensitivitas) dan
`results-summary/v4-...` (run GPU baru), dengan seed tetap, skrip yang
menolak data tidak valid, serta hash artefak. Laporan diperbarui di docs/05
(sensitivitas) dan dokumen hasil baru; klaim yang tidak lolos gate ditulis
belum sah.

## 9. Amendemen pra-run — evaluasi eksternal Decision Index (eksploratif)

Tanggal: 2026-12-28. Status: **dikunci sebelum run Decision Index pertama**;
teks beku di atas tidak diubah. Bagian ini tidak mengubah protokol fresh
`docs/03` maupun endpoint konfirmatori §4–§5. Evaluasi Decision Index adalah
**eksploratif/eksternal**, bukan uji konfirmatori baru, bukan "run tambahan"
§6, dan bukan dasar klaim SOTA. Evaluasi ini dijalankan terpisah di Google
Colab memakai kuota Google Colab pengguna sendiri (bukan kuota Kaggle proyek),
tidak menunda atau mengubah endpoint §4–§5, dan hasilnya tidak boleh
memengaruhi klaim §4–§5.

### 9.1 Tujuan, pin, dan rezim

Evaluasi `keinan21/next-laya` (DecisionBank arm 2; model yang sama dengan
`arm2-transfer`) pada public suite Decision Index melalui kit
`apolinario/decision-index` commit
`25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` (merge "Decision Index 0.4";
paket default dan suite publik = edisi **0.3**, README menyatakan papan
0.4 memakai suite publik 0.3 yang sama). Pin model: repo
`keinan21/next-laya` revisi `11c55a83a8f7c8552911e27071a0be7d75eac527`,
`model.safetensors` SHA-256
`85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`
(287.471.824 byte), encoder `RikkaBotan/NexteraBERTv2-base` revisi
`4c7e93dfc8480cfd9e1d91e8070866242ea0da9c`, `laya==0.7.0`. Model tidak
dilatih pada Decision Index; rezim dilaporkan sebagai DecisionBank-FT /
transfer terhadap Decision Index, tanpa tuning per benchmark.

Engine adapter adalah `scripts/jev_next_laya_engine.py:NextLayaEngine`
(spesifikasi desain:
`.slim/deepwork/sota-hardening/jev-nextlaya-adapter-spec.md`); notebook
Colab mandiri yang menjalankan alur ini adalah
`notebooks/07-jev-decision-index-colab.ipynb` (sumber adapter disematkan
sebagai base64 + SHA-256 yang dihitung dari file aktual saat notebook
dibangun). Satu rendering native Laya tetap: `build_sequence` `MAX_LEN=512`,
`HEAD_MAX_LEN=256`, layout opsi sekuensial, state + pertanyaan dirender oleh
Laya 0.7.0. `noul` Decision Index adalah probabilitas yes/no
(`p_yes = P(true)`), bukan opsi "none of the above"; Laya memetakan urutan
kanonik `[false, true]` dan mengembalikan `noul = p[1]`. Probabilitas yang
dilaporkan adalah softmax logit **raw** pada suhu 1,0; nilai
`temperature`/kalibrasi di `rl_agent_config.json` tidak dipakai untuk metrik
utama. Tidak ada temperature fitting, prompt tuning, pemfilteran opsi, atau
pengubahan urutan/kriteria.

Hash SHA-256 adapter yang benar-benar dijalankan dicatat saat run pada paket
hasil yang dikembalikan (antara lain `versions.json` dan hash salinan
adapter); dokumen ini tidak mengeraskan hash adapter yang belum diverifikasi.
Nilai yang tercatat harus cocok dengan hash salinan adapter di paket hasil.

### 9.2 Aturan no-truncation dan penanganan kegagalan

Sesuai aturan kit (`README.md` §Rules), tidak boleh ada pemotongan state,
instruksi, atau teks opsi; semua opsi wajib diberi probabilitas. Adapter
harus menolak seluruh request dengan `Unsupported` bila: token state
terpotong; teks opsi melewati cap native 48 token; budget head memotong
opsi/instruksi; marker opsi hilang atau melewati `max_len=512`; atau dua
opsi runtuh menjadi token span yang sama (`options_distinct < options`).
Baris `unsupported` bersifat final, dihitung salah oleh coverage kit, dan
tidak boleh di-retry dengan pemendekan atau filter opsi. Error runtime
(malformed/NaN/OOM) dicatat sebagai `error` sesuai runner; jika OOM/device
error menghentikan run, hal itu dilaporkan apa adanya. Tidak ada fallback
yang mengubah protokol.

### 9.3 Suite, metrik, dan pelaporan

Run hanya memakai **public suite edisi 0.3** (37 benchmark, 5 area,
140.178 request scoreable bila lengkap: 109.759 base + 30.419 tambahan),
dengan verifikasi hash kit/suite. Run memakai GPU Google Colab T4 dan kuota
Google Colab pengguna (bukan RTX PRO 6000 dan bukan kuota Kaggle proyek);
latensi Colab tidak dipakai untuk klaim latensi papan. Semua hasil yang
selesai dilaporkan: `benchmark-summary.json`, `index.json`, `scores.json`,
`environment.json`, `status.json`, jumlah
`ok`/`unsupported`/`error`/`abstained`/`pending`, cakupan per
benchmark/area, serta `raw_index` dan public index. `scores.json.complete`
adalah satu-satunya otoritas kelengkapan; run yang tidak lengkap dilaporkan
sebagai **parsial**. **Public index bukan Full score**; bagian privat 60/40
hanya dijalankan maintainer dan tidak dijalankan di sini. Tidak ada klaim
leaderboard, peringkat, atau "SOTA" tanpa keputusan terpisah. Bila run tidak
lengkap/timeout, laporkan sebagai parsial; jangan mengganti protokol, seed,
atau batas di tengah jalan. Seed runner kit (`20260919`) dicatat; inference
eval deterministik tanpa sampling.

### 9.4 Output dan batas klaim

Keluaran disimpan di `results-summary/v5-jev-decision-index/` dengan
salinan `results.jsonl` (atau `.gz`), `benchmark-summary.json`,
`index.json`, `scores.json`, `environment.json`, `status.json`, skrip
adapter + hash, pin kit, dan log/notebook Colab; hash artefak dicatat.
Run penuh memakai mode `--compact`: `results.jsonl` tidak menyimpan
`payload`/`raw_output` (data suite tidak ikut terbawa), sedangkan field
skor/metrik tetap dihitung ulang dari `results.jsonl` compact + suite oleh
`score`/`pipeline`; uji asap sintetis tetap non-compact untuk memeriksa
`validate` dan `raw_output`. Temuan Decision Index tidak digabung sebagai
klaim pooled dengan dataset fresh v3 dan tidak mengubah klaim §1–§8; bila
dilaporkan bersama, harus dilabeli eksploratif/eksternal. Lisensi: bobot
Next-Laya berstatus other/research-only belum terselesaikan (sumber
DecisionBank campuran), sedangkan kode kit MIT dan sumber suite campuran;
suite tidak diredistribusikan, tidak ada upload publik/leaderboard tanpa
persetujuan terpisah. Bila run penuh tidak selesai dalam kuota, hasil
parsial tetap dilaporkan lengkap dengan batasnya dan tidak ada klaim
kelengkapan.

### 9.5 Amendemen pra-run — eksekusi Decision Index di Kaggle T4×2

Tanggal: 2026-12-29. Status: **dikunci sebelum run Decision Index pertama**;
teks beku di atas (termasuk §9.1–§9.4) tidak diubah. Pengguna melaporkan
Google Colab tidak dapat dipakai dan mengarahkan evaluasi Decision Index JEV
ini dijalankan di Kaggle dengan 2×T4. Seluruh batasan §9.1–§9.4 tetap
berlaku; yang berubah hanya venue/kuota dan mekanisme eksekusi: kuota yang
dipakai adalah **kuota proyek Kaggle pengguna** (bukan kuota Google Colab),
dan eksekusi wajib **paralel 2 GPU T4** melalui
`torchrun --standalone --nproc_per_node=2`. Tidak ada fallback 1 GPU; bila
GPU tidak tepat 2×T4 atau `CUDA`/`WORLD_SIZE` tidak sesuai, runner gagal
loud. Notebook Colab `notebooks/07-jev-decision-index-colab.ipynb` menjadi
historis dan tidak dipakai; notebook aktif adalah
`notebooks/08-jev-decision-index-kaggle.ipynb`, dibangun deterministik oleh
`scripts/build_jev_kaggle_notebook.py` (adapter dan helper disematkan sebagai
base64 + SHA-256 dari file aktual; pin kit, model, encoder, dan `laya==0.7.0`
sama dengan §9.1). Torch Kaggle diharapkan `2.11.0+cu130`; bila versi berbeda,
notebook gagal loud dan mencatat versi aktual.

Eksekusi 2 rank memakai `scripts/jev_kaggle_two_gpu.py`: tiap rank di bawah
torchrun memverifikasi `WORLD_SIZE==2`, `torch.cuda.is_available()`,
`device_count()==2`, rank/local_rank/device_index `{0,1}`, menetapkan
`cuda:{local_rank}`, dan menyuntikkan `device=cuda:{local_rank}` ke opsi
engine (menolak device pengguna yang tidak cocok). Baris public suite 0.3
(atau baris uji) dibagi deterministik dengan stride `indeks_kept % 2 == rank`;
dalam mode suite, `suite.verify(strict=True)` harus cocok dan
`corpus_sha256` serta `suite.row_paths` diteruskan ke kit. Tiap rank menulis
hasil ke `rank{r}/results.jsonl` dan bukti atomik `proof_rank{r}.json` berisi
rank, local_rank, world_size, device_count, device_index, nama device,
versi torch/CUDA, hitungan status, jumlah baris, peak allocated/reserved MB,
durasi, SHA-256 hasil, opsi engine tanpa rahasia, dan commit kit.
Subperintah `merge` berjalan CPU-only, memeriksa kedua bukti dan hasil,
memastikan kedua rank memproses baris >0, jumlah baris sama dengan baris
kept yang diharapkan, `run_id` kedua shard disjoint dan union-nya tepat sama
dengan `run_id` yang diharapkan tanpa duplikat, lalu menggabungkan
`results.jsonl` sesuai urutan baris yang diharapkan dan menulis
`eval-ranks.json` (`proofs`, hitungan, SHA-256 merged, `verified=true`).
Ketidakcocokan apa pun gagal loud; merge idempoten untuk resume. Bukti device
berbeda (device_index `{0,1}`) dan nama device per rank wajib tercatat.

Token Hugging Face hanya boleh berasal dari Kaggle secret `HF_TOKEN`, env
`HF_TOKEN`, atau file input privat `/kaggle/input/**/hf_token.txt`; token tidak
pernah dicetak, di-commit, atau disematkan di notebook/repo. Ketentuan HLE
(`cais/hle`) tetap harus diterima manual di browser dengan akun yang sama;
preflight memakai metadata file gated terpin (`get_hf_file_metadata` +
`hf_hub_url` untuk `data/test-00000-of-00001.parquet`, revisi
`5a81a4c7271a2a2a312b9a690f0c2fde837e4c29`), bukan metadata repo/`dataset_info`.
Workspace besar dipilih otomatis di antara `/kaggle/tmp`, `/tmp`, dan
`/kaggle/working` berdasarkan ruang kosong (minimal ~40 GB untuk rebuild suite
publik 0.3 ~7 GB unduhan + ~17 GB kerja + model); hanya artefak akhir dan
tarball yang ditulis di `/kaggle/working`, lalu workspace besar dibersihkan.
Uji asap sintetis 3 baris (2 `ok` choice/noul + 1 `unsupported` overlong)
dijalankan 2 rank + merge sebagai non-compact dan wajib lolos `validate`,
`raw_output` ada, proof kedua rank ada, serta resume idempoten. Run penuh
public suite 0.3 dijalankan 2 rank secara compact, di-merge terverifikasi,
lalu di-skorkan dengan kit; sampel-100/20 opsional tidak dianggap lengkap.
Bila deadline internal ~9 jam tercapai, run dilaporkan **parsial**, hasil
parsial tidak dihapus, dan tidak ada klaim kelengkapan. Tidak ada `--upload`,
`--fresh`, papan peringkat, atau suite privat; `scores.json.complete` tetap
satu-satunya otoritas kelengkapan dan public index tetap bukan Full score.
Paket kembali di `/kaggle/working/next-laya-jev-decision-index-return.tar.gz`
memuat adapter + helper + SHA-256, pin kit/model/encoder, `versions.json`,
`environment.json`, `status.json`, `eval-ranks.json` + proof, `scores.json`
bila ada, hasil penuh compact (`results.jsonl.gz`), log, catatan run, dan
manifest hash; baris suite/HLE/weight tidak disertakan. Keluaran akhir tetap
dikembalikan ke `results-summary/v5-jev-decision-index/` di repo.


## 10. Amendemen pra-run — preservasi config checkpoint pada A2 (v2)

Tanggal: 2026-12-29. Status: **dikunci sebelum run A2 v2**; seluruh teks beku di
atas tidak diubah. Percobaan A2 v1 (kernel
`muhammadyusufsintara/next-laya-laya-donor-a2`, versi 1) berhenti pada tahap
`reload-gate`, sebelum satu pun update optimizer, dengan kegagalan
`laya.train.load_checkpoint` (`size mismatch for act_head.2.weight: [2, 256] vs
[1, 256]`). Penyebab: skrip donor menyusun ulang `rl_agent_config.json` saat
menyimpan checkpoint tanpa kunci `act_costs` dari config dasar
`convaiinnovations/laya-multilingual`, sehingga `laya.build_model` membentuk
`n_act = len(act_costs)+1 = 1`, bukan 2. Perbaikan: kedua tempat penyimpanan
config (`reload-gate` dan checkpoint akhir training) mempertahankan seluruh
kunci config dasar (`dict(cfg)` / `dict(cfg0)`) lalu menimpa field yang
memang diubah. Resep, hiperparameter, seed (`20261224`), data, dan endpoint
A2 tidak berubah; v2 adalah eksekusi terdaftar A2, sedangkan v1 dilaporkan
jujur sebagai kegagalan pra-training (bukan hasil). Tidak ada hasil baru yang
dilihat sebelum amendemen ini ditulis.


## 11. Amendemen pra-run — wheel resmi `laya==0.7.0` terpreservasi (A2 v3, JEV v2)

Tanggal: 2026-12-29 (UTC). Status: **dikunci sebelum hasil A2/JEV apa pun**;
seluruh teks beku di atas tidak diubah.

- Pada 2026-12-29, `laya==0.7.0` dihapus dari PyPI: `pip` hanya menemukan
  versi sampai `0.6.0` dan `0.7.1`. Akibatnya A2 v2 (kernel
  `muhammadyusufsintara/next-laya-laya-donor-a2`, versi 2) berstatus ERROR
  pada tahap instalasi (`pip install gagal: laya==0.7.0, ...`,
  `No matching distribution found for laya==0.7.0`) sekitar 18 dtk setelah
  sel mulai — sebelum data dimuat dan sebelum training; A2 v2 **bukan hasil**.
  JEV v1 (kernel `muhammadyusufsintara/next-laya-jev-decision-index`, versi 1)
  di-push dengan pin `laya==0.7.0` dari PyPI sehingga akan gagal pada tahap
  instalasi yang sama; v1 **bukan hasil** dan digantikan v2.
- Wheel resmi `laya-0.7.0-py3-none-any.whl` yang diunduh dari PyPI sebelum
  penghapusan (1.956.120 byte, sha256
  `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`)
  dipreservasi sebagai dataset Kaggle privat
  `muhammadyusufsintara/next-laya-laya-wheel` (berisi wheel + `checksums.sha256`).
- A2 v3 dan JEV v2 memasang `laya 0.7.0` dari wheel tersebut di
  `/kaggle/input` dengan verifikasi SHA-256 eksak `628fd1ff…`; gagal loud bila
  file wheel tidak tepat satu atau hash berbeda. Versi pin tetap `0.7.0`;
  `laya 0.7.1` tidak dipakai. Untuk A2 tetap `pip install --no-deps` + daftar
  paket yang sama (`transformers==5.20.2`, `pyarrow`, `scikit-learn`,
  `safetensors`, `huggingface_hub`, `tqdm`). Untuk JEV, `pip install` dari path
  wheel mempertahankan resolusi dependensi yang sama seperti `laya==0.7.0`
  sebelumnya (kit dipasang lebih dulu dengan `-e [transformers,rebuild]`).
- Dataset `next-laya-laya-wheel` ditambahkan ke `dataset_sources` kernel A2
  dan JEV. Tidak ada perubahan pada data, model, resep, seed (`20261224`),
  hiperparameter, endpoint, aturan 2×T4, atau batas klaim. Tidak ada hasil
  yang dilihat sebelum amendemen ini ditulis.
- Artefak berubah: notebook 06 sha256
  `c0298931d6b11996f962c69c2f0d6a65e52ff5fb2b771a0be22237b19b03ad89`,
  notebook 08 sha256
  `10770076dcccc9406a82579d5791cfb4a28cfc897fddf854271b2290862a93d2`,
  `scripts/build_jev_kaggle_notebook.py` sha256
  `dde62839c1dd6f51501439ba90a380428e928be677906ba96e6fc2a04769a56f`.
  Adapter `scripts/jev_next_laya_engine.py` (sha256 `f5efc6aa…`) dan helper
  `scripts/jev_kaggle_two_gpu.py` (sha256 `d8752cad…`) tidak berubah.


## 12. Amendemen pra-run — perbaikan import `decision_index` di JEV (JEV v3)

Tanggal: 2026-12-29 (UTC). Status: **dikunci sebelum hasil JEV apa pun ada**;
seluruh teks beku di atas (termasuk §11) tidak diubah.

- JEV v2 (kernel `muhammadyusufsintara/next-laya-jev-decision-index` versi 2,
  notebook 08 sha256 `10770076…`) berstatus ERROR sekitar 30 dtk setelah mulai,
  pada sel instalasi (`In [2]`): setelah kit terpin `25c6ec7b…` berhasil
  dipasang editable (`decision-index==0.3` terlihat via metadata) dan wheel
  resmi `laya 0.7.0` terpasang dengan verifikasi SHA-256 `628fd1ff…`,
  `import decision_index` gagal dengan
  `ModuleNotFoundError: No module named 'decision_index'`. Tidak ada data,
  model, HLE, atau evaluasi yang dimuat; v2 **bukan hasil**.
- Akar masalah: sel awal notebook memasukkan `KIT_DIR`
  (`/tmp/jev-decision-index-work/decision-index`) ke `sys.path` sebelum
  direktori itu ada (clone baru terjadi di sel instalasi). CPython menyimpan
  `None` di `sys.path_importer_cache` untuk entri path yang tidak ada; setelah
  clone/instalasi di proses yang sama, impor tetap gagal. Direproduksi lokal
  dan diperbaiki dengan membersihkan cache importer untuk `KIT_DIR`/`ROOT`,
  memastikan `KIT_DIR` ada di `sys.path`, dan `importlib.invalidate_caches()`
  sebelum `import decision_index`.
- Tidak ada perubahan pada commit pin kit, data, model, resep, seed, scorer,
  aturan 2×T4, maupun batas klaim. JEV v3 akan di-push dengan notebook 08
  yang diperbaiki; JEV v2 tidak menghasilkan skor/artefak.
- Artefak berubah: `scripts/build_jev_kaggle_notebook.py` sha256
  `6c222b47e487722683701f7e773afbbd7ef3f4c1b1a921fbbeffda743a21a4bb`,
  notebook 08 sha256
  `be5b6d2f849fe568f68ef8de45bcbf3a1833225c92a6ff1344048f723f63d575`.
  Notebook 06 (`c0298931…`), adapter `jev_next_laya_engine.py` (`f5efc6aa…`),
  dan helper `jev_kaggle_two_gpu.py` (`d8752cad…`) tidak berubah.


## 13. Amendemen pra-run — pin kit JEV ke commit v0.3 untuk rebuild byte-identik (JEV v4)

Tanggal: 2026-12-29 (UTC). Status: **dikunci sebelum hasil JEV apa pun ada**;
seluruh teks beku di atas (termasuk §11 dan §12) tidak diubah.

- **Ruang lingkup.** Amendemen ini hanya mengganti pin commit kit Decision
  Index untuk rebuild/run JEV pada §9.1/§9.5 dari
  `25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d` menjadi
  `9eb2dbe2a358004c8782c66e40a83ac07b953fec` (merge v0.3, 2026-10-07). Semua
  batasan §9 lain dan §11–§12 tetap berlaku. A2 v3 tidak disentuh; notebook 07
  tetap historis sesuai §9.5. Tidak ada perubahan pada adapter, helper,
  aturan no-truncation, scoring/metrik, model/data/seed, aturan 2×T4,
  larangan `--upload`/`--fresh`/papan peringkat/suite privat, batas klaim
  eksploratif, maupun pembatasan ke public suite 0.3 saja.
- **Kegagalan JEV v3 (bukan hasil).** JEV v3 (notebook 08 sha `be5b6d2f…`)
  berstatus ERROR pada sel rebuild (`In [7]`): kit `suite rebuild --edition
  0.3` membangun release-v1 dengan jumlah identik (`requests=132422`,
  `selected_cases=117764`, `fields=775202`), tetapi
  `selected_rows_sha256=7068220a389197f8ee5076b388cfafd5b15fead0a8119e0234d84a5d5b6ca310`
  ≠ expected
  `288d37207a9581187bdf83eada1983aa63de6fc50b0108e2badb229547a57f99`
  (`byte_identical=false`). Kit melewati cut release-v2 dan GSM8K v3
  (`release_v2_skipped`, `gsm8k_v3_skipped`) sehingga guard notebook gagal
  loud; added-rows tetap byte-identik (`7429f3c9…`). Tidak ada data, model,
  HLE, atau evaluasi yang dimuat; v3 **bukan hasil**. JEV v1–v3 seluruhnya
  kegagalan infrastruktur; JEV v4 adalah run pertama yang layak dinilai.
- **Akar masalah dan pin baru.** Commit upstream
  `2d7791c56b3eb98e4940efc056fba28032cad54e` (PR #165, 2026-10-14) mengubah
  builder SGD setelah suite dibekukan; isu upstream #274 (masih terbuka)
  melaporkan kegagalan rebuild byte-identik yang sama. Bukti lokal: build
  `--only 10` pada `25c6ec7b…` menghasilkan sha normalized SGD
  `e57d11fd…` ≠ manifest `8496e556…`; pada `9eb2dbe2a358…` (sebelum
  `2d7791c`) menghasilkan
  `8496e556c48913d80bfff6e686585bcd7c49fc1b26fab28b4fe5c6a69f97a6e3` sesuai
  manifest. Diff `9eb2dbe..25c6ec7` tidak mengubah builder suite lain, scorer,
  runner, io, maupun editions (hanya baris SGD, tambahan vision/CLI, dan
  signature `RandomEngine`); adapter `__call__(state, questions)` kompatibel.
  Guard rebuild ketat tidak diubah; JEV v4 gagal loud bila masih tidak cocok.
  Dataset suite resmi di HF tidak dapat diakses publik (401/404), sehingga
  rebuild dengan commit pre-fix adalah satu-satunya jalur yang mereproduksi
  byte suite beku; mirror pihak ketiga yang tidak byte-identik ditolak.
- **Komitmen pengungkapan cacat suite beku.** Baris SGD suite 0.3 beku
  mengandung cacat historis aliasing: `state.history` pada
  `SGD-service-given-intent` memuat turn masa depan, bertentangan dengan
  prompt baris yang melarang memakai future turns. Pin `9eb2dbe…` sengaja
  mereproduksi byte suite beku tersebut; tidak ada baris, scoring, atau metrik
  yang diubah. Laporan akhir wajib mengungkapkan ini secara menonjol:
  paragraf/catatan kaki langsung di samping hasil/tabel JEV dan di bagian
  Limitations/data-integrity; bila abstrak/ringkasan eksekutif menyebut skor
  atau peringkat JEV, tambahkan satu kalimat di sana; bila hasil per-benchmark
  ditampilkan, tandai `SGD-service-given-intent` dengan `†` dan catatan kaki.
  Hasil dilaporkan hanya **as-scored pada suite beku**; bukan estimasi
  clean-suite, bukan klaim SOTA/keunggulan suite bersih, dan hanya
  sebanding dengan run lain pada suite beku yang sama.
- **Artefak dan kuota.** `scripts/build_jev_kaggle_notebook.py` sha256
  `7d6532f4ae8af724156fcb1f34c10a135990f955c744af9c5b2c16f83e70785a`,
  notebook 08 sha256
  `697563200983e081780b3f010c184a89b1c4a3974a011c6d82cb377cf51bf098`;
  adapter `scripts/jev_next_laya_engine.py` (`f5efc6aa…`) dan helper
  `scripts/jev_kaggle_two_gpu.py` (`d8752cad…`) tidak berubah. Sebelum push
  JEV v4 kuota Kaggle 6.07 jam terpakai / 23.93 jam tersisa (10:15 UTC; reset
  2027-01-02); JEV v4 memakai satu percobaan kuota lagi. Status dan kuota
  sebelum/sesudah push dicatat di `docs/07-phase2-results.md` dan
  `docs/kaggle-links.md`; selama JEV v4 belum selesai tidak ada angka JEV yang
  dilaporkan. Review Oracle pra-push: APPROVE pin `9eb2dbe…` + amendemen §13
  (tolak patch lokal pada `25c6ec7`).


## 14. Amendemen pasca-review — koreksi bug label-order evaluasi A1/A2 (erratum)

Tanggal: 2026-12-29. Status: **erratum pasca-run / pasca-review Oracle Gate 2**;
seluruh teks beku di atas (§1–§13) tidak diubah (prefix sha256
`7e82fd35d3e5d654084544de3e32e69959f4cb09225cbd8159e23a6da81635e2` utuh).
Amendemen ini tidak mengubah protokol, data, model, resep, seed, aturan 2×T4,
maupun batas klaim; ia mencatat koreksi deterministik atas agregasi metrik
evaluasi A1/A2 yang salah sebelum review.

- **Temuan.** Review Oracle Gate 2 memblokir A1/A2 karena bug urutan label pada
  `scripts/laya_decisionbank_donor.py::_eval_record`: `correct` dan `p_gold`
  memakai indeks `label` opsi dataset, padahal target internal Laya untuk
  `noul` berurutan `false/true` sedangkan opsi dataset berurutan
  `true/false` (`build_items`/`db_to_laya`). Referensi notebook 02
  (`prob_stats`) memakai `gold = argmax(target)`, `p_gold = sum(p * target)`,
  `correct = (pred == gold)`. Akibatnya `correct`, `p_gold`, `accuracy`,
  `ECE`, dan `brier_top1` salah untuk baris `noul`; `loss`, `brier`
  multikelas, `mean_confidence`, `truncated`, dan semua probabilitas tersimpan
  tidak terpengaruh. Run GPU A1/A2 (2×T4, training, reload-gate, alignment,
  rank proof) tetap valid; hanya agregasi evaluasi yang perlu dikoreksi.
  Ditemukan juga cacat ringkasan A1: `arm2_truncated_ref_n` dev tertulis 0,
  padahal manifest alignment menunjukkan 3013 (19.288%).
- **Koreksi deterministik (tanpa run GPU ulang).** Artefak pra-koreksi
  diarsipkan di `results-summary/v4-laya-donor-decisionbank/_archive_pre_label_fix/`
  (53 file, termasuk `a1-zs/`, `a2-ft/`, `stats/`, `a1-zs-summary.*`).
  `_eval_record` diperbaiki ke semantik referensi (`gold_internal =
  argmax(target)`, `p_gold = sum(p*target)`, `correct = pred == gold`) dan
  selftest ditambah; `verify-eval` memeriksa `gold_internal`, `correct`, dan
  `p_gold` terhadap target. Skrip
  `scripts/recompute_laya_decisionbank_eval.py` (sha256
  `de4a011d113b9fa554441e6867d2515f1dff8abf846d0cda6c8a7c6d11d0fdf7`)
  merekonstruksi target dari baris DecisionBank terpilih yang shard-nya
  terverifikasi SHA256 terhadap `SHA256SUMS` (37.020 baris dev/test), lalu
  menulis ulang `pred_rows_{dev,test}.jsonl.gz`, `metrics.csv/json`,
  `eval-summary-{zs,after}.json`, `verify-eval-{zs,after}.json`,
  `manifest.json`, dan `a1-zs-summary.json/.md`. Validasi: 37.020/37.020
  baris cocok; seluruh `loss` tersimpan cocok dengan target rekonstruksi
  (selisih maksimum 0.0); seluruh 12.311 baris `noul` dev/test berurutan opsi
  `(True, False)` dengan `gold = 1 - label`; seluruh 21.399 baris test
  `pred == argmax(target)` cocok dengan `correct_after_raw` arm2-FT
  (0 mismatch); selftest PASS termasuk dua uji baru. `scripts/laya_decisionbank_donor.py`
  sha256 `694f266f73f10af49ef14858f3e3b7c5d8d2e94ae38fa4d5974ce64e95382349`;
  `analyze` CPU dijalankan ulang dari pred rows terkoreksi. Log mentah
  `eval-zs.log`, `eval-after.log`, `kernel.log` tetap berisi baris metrik
  pra-koreksi sebagai jejak audit; angka resmi ada di metrics/eval-summary/
  manifest/`stats/`.
- **Angka terkoreksi.** A1 dev/test akurasi 0.4987/0.4906, ECE
  0.1893/0.1892; A2 (Laya-FT) dev/test akurasi 0.6723/0.8026, ECE
  0.0834/0.0345; arm2-FT 0.6374/0.7646. Endpoint primer
  `arm2-FT − Laya-FT` test: Δ **−3.7946 pp**, CI95 paired bootstrap 4.000
  seed `20261228` **[−4.3274, −3.2711] pp**, `b_arm2_only=1.260`,
  `c_laya_only=2.072`, `p_exact=2.8491e-45`. Arah berbalik: Laya-FT/A2
  signifikan lebih akurat daripada arm2-FT secara keseluruhan test. arm2-FT
  tetap unggul signifikan pada qtype `score` (+3.11 pp), family `imdb`
  (+2.05), `j11_llm_router` (+2.52), `prosocial_safety` (+3.68); Laya-FT
  unggul signifikan pada qtype `choice` (−3.87), `noul` (−10.06), family
  `boolq` (−28.46), `helpsteer3_pref` (−4.44), `mnli` (−21.97);
  `rules_boolean` −0.29 pp tidak signifikan (p=0.263). Replikasi dev tetap
  `unavailable_no_arm2_dev_per_row`; deskriptif A2 dev 0.6723 vs arm2-FT
  skalar 0.6374 (A2 +3.49 pp, tidak berpasangan). Sensitivitas cluster
  `group_id` (19.176 klaster, 0 missing, fallback tidak dipakai) Δ −3.7946 pp,
  CI [−4.3542, −3.2495], `p_perm=4.99975e-05`; complete-case truncation
  n=14.099 Δ −5.9153 pp, p=4.0529e-65. A1 vs arm2-FT deskriptif test
  +27.40 pp (arm2 16.362 vs A1 10.499 benar), dev +13.87 pp; A1 vs A2
  deskriptif test +31.19 pp, dev +17.36 pp. Klaim "arm2-FT lebih akurat
  daripada Laya-FT" pra-koreksi **tidak sah** dan digantikan angka ini.
- **Artefak & hash terkoreksi.** `a1-zs-summary.md` sha256
  `9f114075538e1f486b503f53d8e7fd1fcfa63e749c97c3dcb7897d7337afd0a8`;
  `a1-zs-summary.json` sha256
  `9eca38a660a80ffbd50b510bcb9ae35d5d663c2f4eebed05201895ec257a63fd`;
  `a1-zs/manifest.json` `03c76745555000ad1c70de28280c42cfc59be326fad5481b4c2dd811dd9b0533`;
  `a2-ft/manifest.json` `908bc721ce3f008a577d8430b3cdfbe07583481b2ef441cc2dce2df28ce35b3c`;
  `stats/summary.md` `9d3e25ee0939acef565c62e48d83c9aa5efe528e5f86db2d482ac294495cf264`;
  `stats/analysis-summary.json` `99807ff28ed1cb64f7db40e507c5976f5f42c6b2aba5e5f1558b74bb9063c1eb`;
  `stats/primary_endpoint.csv` `bc33a6a7c7f1da6b8b15aba4ac00187b90e47a11aa22ad8e96678782be108520`;
  `stats/secondary_slices.csv` `bdc3aebbb701d563c9ab88b8109ec50dd8895de48356ef94cc11f02ae52bb2a9`;
  `stats/cluster_sensitivity.csv` `5c5bcc730998eb73217700279784ae11d0ddc916d51def8745f19c59d5c71f67`;
  `stats/truncation_sensitivity.csv` `8751748ab8da6b2d3a61d78e9d846c959c723e611ff9291b1b8ebf41f845db46`;
  `stats/dev_replication.csv` `a4d40a59177f4da9bad9ffa96098f4b1d1e9ecca9c78bf46bc5c56c350f5e57e`;
  `stats/a1_descriptive.csv` `64d184b42f61f28e096a6cf45ac9a4b3959d784f4a9252dc1b607c2ab1417aa0`.
  Dokumen hasil (`docs/07`, `README.md`, `huggingface/README.md`,
  `docs/kaggle-links.md`) diperbarui dengan angka terkoreksi; README HF
  diunggah ulang setelah koreksi. Review Oracle Gate 2 diulang setelah
  koreksi.


## 15. Amendemen pasca-Phase 2 — catatan rilis/reproduksi (Phase 3)

Tanggal: 2026-12-29. Status: **catatan rilis/reproduksi pasca-Phase 2**;
seluruh teks beku di atas (§1–§14) tidak diubah (prefix sha256
`4169fe58c3511ddab10c0286e2e79c88d98e3a53d4b4215fd6fbf0017849f57e` utuh,
diverifikasi byte-wise). Amendemen ini tidak mengubah protokol, hasil, maupun
batas klaim; ia mencatat lokasi artefak, alat reproduksi, dan status lisensi
saat rilis.

- **Direktori keluaran aktual Phase 2.** `results-summary/v4-fresh-ft/`
  (`v3/`, `runs/`, `stats/`, arsip `v2/`), `results-summary/v4-laya-donor-decisionbank/`
  (`a1-zs/`, `a2-ft/`, `stats/`, arsip `_archive_pre_label_fix/`), dan
  `results-summary/v5-jev-decision-index/`; laporan `docs/07-phase2-results.md`.
- **Skrip & lingkungan.** Statistik/analisis: `scripts/stat_fresh_compare.py`,
  `scripts/stat_robustness.py`, `scripts/stat_phase2_fresh_ft.py`,
  `scripts/laya_decisionbank_donor.py`, `scripts/recompute_laya_decisionbank_eval.py`.
  JEV: `scripts/jev_next_laya_engine.py`, `scripts/jev_kaggle_two_gpu.py`,
  `scripts/build_jev_kaggle_notebook.py` (+ `scripts/build_jev_colab_notebook.py`),
  test `scripts/test_jev_*.py`. Pin lingkungan: `requirements-kaggle.txt`,
  `requirements-analysis.txt`, `environments/kaggle-run-versions.json`
  (`laya 0.7.0` dari wheel resmi sha256 `628fd1ff…`; `torch 2.11.0+cu130` dari
  image Kaggle, jangan `pip install torch`).
- **Integritas & CI.** `MANIFEST.sha256` + `MANIFEST.json` (generator
  `scripts/build_manifest_sha256.py`), verifikasi `scripts/check_release.sh`,
  unit test CPU `tests/`, CI `.github/workflows/checks.yml`; cakupan/eksklusi
  dan cara verifikasi ada di README bagian "Verifikasi artefak".
- **Lisensi.** `NOTICE.md` ditambahkan (bukan lisensi; tidak ada `LICENSE`
  root). Status DecisionBank campuran/unknown/non-komersial dan "Do not use
  this data commercially" tetap belum terselesaikan; tidak ada clearance
  redistribusi bobot turunan. Bobot publik HF (`keinan21/next-laya`) atas
  arahan pengguna (2026-12-28) dengan risiko tercatat; bukan clearance.
- **HF.** README HF diperbarui dengan hasil Phase 2 terkoreksi dan diunggah
  ulang (commit `39c5e580…`; sha256 README terkoreksi `e23ad9ab…`). README HF
  lokal kemudian diedit lagi (baris arahan pengguna + tautan `NOTICE.md` repo)
  dan akan diunggah ulang; cocokkan sha256 remote == lokal secara manual
  (butuh network/token; lihat README).
- **Verifikasi prefix.** Append §15 dilakukan hanya setelah verifikasi
  `new_bytes[:len(old)] == old` dan prefix sha256
  `4169fe58c3511ddab10c0286e2e79c88d98e3a53d4b4215fd6fbf0017849f57e`; sha256
  file baru dan jumlah baris dilaporkan di ringkasan rilis.


## 16. Catatan rilis lanjutan — unggah ulang README HF dan koreksi hash `docs/07`

Tanggal: 2026-12-29. Status: **catatan rilis**; seluruh byte §1–§15 di atas
tidak diubah (prefix sha256
`cac4cc2ad4488be1b02567260cb16d65fdb00c0c34b04227de29ce0e4756d53f` utuh,
diverifikasi byte-wise).

- **README HF.** `huggingface/README.md` (sha256
  `41619d93045649c8eb43ded22035a93a0c9e956d797834f8fe3f461c0c8563c3`, 28.893
  byte) sudah diunggah ulang ke `keinan21/next-laya` (commit
  `56ca38ed5166c4b5793a1fd1ff40195d989fac40`); sha256 remote == lokal
  terverifikasi. Pernyataan unggah atas arahan pengguna tanpa clearance
  lisensi dan tautan `NOTICE.md` repo tercantum di kartu; status lisensi tetap
  belum terselesaikan.
- **Koreksi hash `docs/07`.** Kutipan hash helper `scripts/jev_kaggle_two_gpu.py`
  di `docs/07-phase2-results.md` sebelumnya salah ketik 63 hex
  (`d8752cad40…`); dikoreksi menjadi 64 hex
  `d8752cadb40b2fdae540db64056a712b27f7c64c506de9d7725e889c520406b8` sesuai
  file aktual. Nilai hasil/klaim tidak berubah; sha256 `docs/07-phase2-results.md`
  menjadi `1747d0f69ccf391b30a8cddd59eaa0791442d494e8007451f87349eb968de308`.
  `tests/test_release_contract.py` dan `MANIFEST.sha256`/`MANIFEST.json`
  diperbarui mengikuti sha baru ini.


## 17. Koreksi higiene rilis — Oracle Gate 3 B1 (raw per-row/tarball bukan ledger)

Tanggal: 2026-12-29. Status: **catatan rilis** (append-only); seluruh byte
§1–§16 di atas tidak diubah (prefix sha256
`e025c9e4312341e217a7e348dba99598a6326682eac1b44b8656513da057b4fe` utuh,
diverifikasi byte-wise).

- **B1 — file mentah dikecualikan dari ledger.** `MANIFEST.sha256` sebelumnya
  memuat 14 file mentah/arsip duplikat: `pred_rows_{dev,test}.jsonl.gz` di
  `results-summary/v4-laya-donor-decisionbank/{a1-zs,a2-ft,_archive_pre_label_fix/{a1-zs,a2-ft}}/`
  (8 file), `results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/full/results.jsonl.gz`,
  `sample20/results.jsonl`, `smoke/results.jsonl`, `smoke/smoke.jsonl`, serta
  `next-laya-jev-decision-index-return.tar.gz` dan sidecar `.tar.gz.sha256`-nya.
  File-file itu lokal/gitignored, bukan artefak ledger rilis; angka dan klaim
  Phase 2 tidak berubah. Generator kini mengecualikan, hanya di bawah
  `results-summary/`: `*.jsonl`, `*.jsonl.gz`, `*.tar.gz`, `*.tgz`, dan
  `*.tar.gz.sha256` (plain `*.gz` lain tidak dikecualikan; `*.zip`,
  `*.safetensors`, `*.pt`, `*.pyc`, `data/manifests/*.jsonl` tetap). Pola yang
  sama ditambahkan ke `.gitignore` (`results-summary/**/...`).
- **`.gitignore` diattestasi.** `.gitignore` masuk `EXPLICIT_FILES` dan ledger
  `MANIFEST.sha256`/`MANIFEST.json` agar konfigurasi rilis ter-track ikut
  terverifikasi; `README.md` bagian "Isi folder"/"Verifikasi artefak" dan
  `docs/07-phase2-results.md` §4/§6 mengklarifikasi zip FT v3, prediksi mentah
  per baris, tarball/sidecar JEV, serta sample20/smoke jsonl sebagai artefak
  audit lokal, bukan file committed/ledger. `docs/07` sha256 baru
  `23f13a256b4ff41c22a0adc4f53f7477b2448b3f73378b00ddb8f898c3c7267c`
  (pin di `tests/test_release_contract.py` diperbarui); semua angka/hash hasil
  lain tidak berubah.
- **Verifikasi.** Ledger dibangun ulang (366 → 353 entri; 14 raw dihapus,
  `.gitignore` ditambah), `--check` dan `sha256sum -c` PASS, test rilis
  mencakup pola raw dan `.gitignore`. Ledger commit final (B2) masih menunggu
  commit atas persetujuan pengguna; catatan ini tidak mengubah §1–§16.
  Sha256 file `docs/06` pasca-§17 dan jumlah barisnya dilaporkan di ringkasan rilis.


## 18. Update ringkasan temuan di README dan kartu HF (pasca-Gate 3)

Tanggal: 2026-12-29. Status: **catatan rilis** (append-only); seluruh byte §1–§17
utuh (prefix sha256 `42b1fa071e089baaa8590a1aeb35dfdaee2de93bd34426fd38ba5bcec3cd81b0`
diverifikasi byte-wise).

- **Permintaan pengguna:** tulis semua temuan + perbandingan akurasi antar model
  ke kartu Hugging Face (`huggingface/README.md`) dan GitHub (`README.md`), plus
  prompt banner Gemini (prompt disampaikan di chat; tidak ada file gambar
  ditambahkan ke repo).
- **Perubahan dokumen:** `README.md` dan `huggingface/README.md` mendapat bagian
  konsolidasi baru (tabel DecisionBank test per slice A1/A2/arm2-FT; Fresh v3
  arena per dataset; FT v3 sel test/OOD kunci + validation/synth; catatan JEV +
  disclosure `SGD/SGD-X†`; temuan hardening + batasan). Tidak ada teks/klaim
  lama yang diubah selain koreksi rentang amendemen README `§9–§16` → `§9–§18`;
  angka hanya dari artefak committed (`results-summary/`), tanpa angka
  baru/eksperimen baru; `docs/07-phase2-results.md` tidak diubah (sha
  `23f13a25…` tetap).
- **Klarifikasi B2:** commit ledger
  `fb60413bbc27a9e4eb086bd1c43c471cfc1832f7` (`git_dirty=false`,
  `git_head=2894649ba4a81068b6e598ae4f3558ed2c5bcffb`) menutup catatan "B2
  masih menunggu" di §17; ledger 353 entri diregenerasi pada pohon commit baru
  untuk update dokumen ini.
- **Verifikasi:** test kontrak rilis + `check_release.sh` + `--check
  --require-clean` dijalankan sebelum laporan akhir; hash final `README.md`,
  `huggingface/README.md`, `docs/06`, ledger, dan commit dilaporkan di
  ringkasan/commit log. Tidak ada perubahan pada angka Phase 2, klaim, lisensi,
  atau kebijakan raw/weights.


## 19. Banner GitHub dan kartu HF (aset visual)

Tanggal: 2026-12-29. Status: **catatan rilis** (append-only); seluruh byte §1–§18
utuh (prefix sha256 `50f9b9284e68170d54122c62ae88cf21510022caa2199733c10aadc695fffc39`
diverifikasi byte-wise).

- **Permintaan pengguna:** banner `gh_banner.jpeg` (1280×640, 2:1) dan
  `hf_banner.jpeg` (1500×500, 3:1) diletakkan di root lalu dipasang di GitHub
  README dan kartu HF.
- **Aset committed:** dipindah ke `docs/figures/gh_banner.jpeg` (sha256
  `e6612350438a4438d98c21cafcb0a36307d3956bab5e65fa9254391984fb034b`,
  359 KB) dan `docs/figures/hf_banner.jpeg` (sha256
  `8fadf5ce56eba517b3ea515981ee55a63a94a89e52465e0cfdd91ffadb513a79`,
  366 KB); keduanya masuk ledger. `README.md` menampilkan banner GitHub di bawah
  H1; `huggingface/README.md` menampilkan banner HF di bawah H1 dan file yang
  sama diunggah ke repo HF di path `docs/figures/hf_banner.jpeg`.
- **Review visual:** tidak ada typo/glif rusak; tidak ada klaim SOTA/akurasi/angka
  benchmark; `143.72M`, `DecisionBank English`, `Laya-style` sesuai repo.
  Catatan: baris metadata kecil tidak terbaca di thumbnail; `DecisionBank
  English` adalah subset internal (`jgeuter/DecisionBank` filter English) dan
  caveat lisensi tetap di teks README/kartu; frasa GitHub `Reproducible
  evaluation` dicatat sebagai ringkasan pipeline evaluasi, bukan klaim replikasi
  multi-seed.
- **Tidak berubah:** angka/klaim Phase 2, `docs/07-phase2-results.md` (sha
  `23f13a25…`), bobot HF (`85f24b4c…`), kebijakan lisensi/raw. Ledger
  diregenerasi (353 → 355 entri) pada pohon commit baru; hash/commit final
  dilaporkan di ringkasan.


## 20. README dan kartu HF bahasa sederhana + chart polos

Tanggal: 2026-12-30. Status: **catatan rilis** (append-only); seluruh byte
§1–§19 utuh (prefix sha256
`87a3032f26a2d0b979966f88209136252ed8c86bb2ee24921ff35c5ffe3b0137` diverifikasi
byte-wise).

- **Permintaan pengguna:** README GitHub dan kartu HF dibuat mudah dibaca
  dengan gaya kartu `SupersonicLabs/Julia-1` dan
  `RikkaBotan/NexteraBERTv2-base`; hindari jargon `arm`/`donor`, buzzword, dan
  angka padat tanpa penjelasan; utamakan grafik; hapus penyebutan proyek lain
  ("Saya"); istilah teknis dijelaskan di paragraf sebelum tabel rinci, bukan di
  awal.
- **README (`README.md`, Bahasa Indonesia):** intro singkat, 5 chart polos,
  bagian "Di mana akurat — dan di mana masih meleset", batasan penting, cara
  memuat model, tabel audit dalam `<details>`, peta folder, reproduksi,
  verifikasi artefak, provenance/lisensi, langkah berikutnya. Semua string
  kontrak rilis tetap ada; tidak ada penyebutan "Saya"; `Laya donor` tidak lagi
  dipakai di narasi README (hanya nama path/artefak).
- **Kartu HF (`huggingface/README.md`, Inggris):** struktur paralel (intro,
  Hasil, batasan, isi checkpoint, Loading, License, project links, technical
  appendix `<details>`); YAML lisensi tetap; semua string kontrak HF tetap ada
  (termasuk `Laya-FT/A2 is significantly more accurate than arm2-FT`,
  `-3.79 pp`, `-3.7946 pp`, `unavailable_no_arm2_dev_per_row`, `143,719,641`,
  `287,471,824 bytes`, sha bobot `85f24b4c…`, `pending clearance`; `Laya donor`
  hanya di lampiran teknis). Tidak ada klaim SOTA/Full score baru.
- **Chart polos:** `scripts/build_plain_charts.py` menghasilkan 5 pasang
  PNG/PDF di `docs/figures/plain_*.{png,pdf}` hanya dari ringkasan committed
  (`a1_descriptive.csv`, `secondary_slices.csv`, `metrik-ringkas.csv` v1/v2,
  `model_summary.csv` v3/v4, `jev-summary.json` + `index.json`), tanpa prediksi
  mentah; label bahasa Inggris agar dipakai di README dan HF; PDF memakai
  metadata deterministik (tanpa timestamp) sehingga rebuild byte-identik.
- **Review visual & verifikasi:** review gambar menemukan urutan
  batang/legenda chart fresh arena dan fine-tuned selisih; diperbaiki
  (Next-Laya paling atas, header judul → subjudul → legenda, font diperbesar),
  lalu kelima PNG dinyatakan PASS tanpa clipping/overlap pada lebar ~900px.
  Rebuild script byte-identik untuk 5 PNG + 5 PDF. Unit test kontrak
  lisensi/HF/README lulus; angka dan klaim tidak berubah.
- **Tidak berubah:** angka/klaim Phase 2, `docs/07-phase2-results.md` (sha
  `23f13a25…`), bobot HF (`85f24b4c…`), lisensi/raw, banner. Ledger
  diregenerasi (355 → 366 entri) pada pohon commit baru; hash/commit final
  dilaporkan di ringkasan.

## 21. Perbandingan waktu inferensi dan Pareto (chart polos)

Tanggal: 2026-12-30. Status: **catatan rilis** (append-only); seluruh byte §1–§20
utuh (prefix sha256
`7182f4f8f672c8fbd26c249a750d6cb572b628d640be004ecb15bd5f01990a95` diverifikasi
byte-wise).

- **Permintaan pengguna:** membandingkan waktu inferensi dan garis Pareto untuk
  mengetahui apakah Next-Laya berada di frontier.
- **Sumber:** fresh arena v3 committed (`results-summary/v3-fresh-compare/stats/
  model_summary.csv`, `summary.json`; kolom `eval_seconds_max_rank`; satu run per
  model, 2×T4, 29.284 baris / 29.194 berlabel, batch 16, termasuk prapemrosesan);
  waktu test loop DecisionBank dari log v2/A1/A2 committed (run terpisah,
  deskriptif saja); latensi JEV v4 dari `jev-summary.json` committed (median
  36,2 ms, p95 62,8 ms, rata-rata 43,3 ms; tanpa model loading; tanpa baseline).
- **Chart baru:** stem `plain_inference_time` dan `plain_pareto_time_accuracy`
  (PNG+PDF deterministik, label bahasa Inggris) di `scripts/build_plain_charts.py`,
  hanya dari ringkasan committed; tanpa prediksi mentah, tanpa run GPU baru, dan
  tanpa angka waktu yang direka. Tidak mengubah `docs/07` atau angka/klaim Phase 2.
- **Temuan:** waktu 196,7 vs 203,8 / 338,7 / 418,4 detik; akurasi overall 50,29%
  vs 41,44 / 43,43 / 46,08%. Pareto waktu–akurasi hanya Next-Laya; Pareto
  parameter–akurasi Next-Laya + Bekko. Rezim campuran, akurasi overall
  deskriptif/pooled, dan waktu bukan latensi terkontrol. DecisionBank run
  terpisah 122,0 detik / 76,46% vs Laya full fine-tune 116,9 detik / 80,26%,
  sehingga Next-Laya bukan frontier di sana.
- **README/HF:** bagian 6 + audit + batasan ditambahkan; disclaimer default
  `bukan benchmark latensi terkontrol`; string kontrak rilis dipertahankan.
- **Verifikasi:** rebuild deterministik (7 PNG + 7 PDF byte-identik), review visual
  PASS tanpa clipping/overlap, test kontrak + ledger diregenerasi pada pohon
  commit baru; hash/commit final dilaporkan di ringkasan/commit log.


## 22. Pre-run amendment — exploratory zero-shot evaluation on Typed Decisions

Date: 2026-12-30 (UTC). Status: **locked before any Next-Laya inference on this benchmark**; every byte of §1–§21 is preserved (prefix sha256 `004c92e5256e89a8d2c3372f53afdf1f314f532a91fb76a2ae87babe7626ce83`).

- **User request:** check Next-Laya's capability on `LocalLLaMA/typed-decisions` before continuing the release/awesome-list work.
- **Dataset:** `LocalLLaMA/typed-decisions`, revision `1f659f4ed048febea6b5db8c6f34418d8e38e527` (Hub API on 2026-12-30), config `all`, split `test`: 400 cases and 2,000 decisions (`noul` 600, `choice` 600, `score` 800), 100 cases per workflow. Gold is the mean of three teacher samples, not ground-truth correctness; score measures agreement with the teacher.
- **Model and regime:** frozen Next-Laya `keinan21/next-laya` at revision `f5dc892b079946056dc2778a4981df22a6878102`, `model.safetensors` sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`. No training, calibration, or hyperparameter tuning on Typed Decisions. This is a zero-shot evaluation on the Typed Decisions test split by a DecisionBank-fine-tuned specialist; it is not fitted on the Typed Decisions train split. No claim is made about leaderboard category comparability until the results and mode are reported.
- **Scoring protocol:** one model request per decision (`state` + one question), because Next-Laya accepts one question at a time; this differs from the benchmark's optional case-level five-question request. State is serialized with Laya's `encode_state`; question schemas use Laya's `choice`/`score`/`noul` adapters; `max_len=512`, `head_max_len=256`; option order and option descriptions are kept as provided. Full probabilities come from the model's option logits. Score all 2,000 test decisions; any skipped/failed row is counted as an error and disclosed, never silently dropped.
- **Metrics:** follow the benchmark scorer definitions — top-label accuracy versus gold argmax, mean KL(gold||pred) with `max(p,1e-9)`, mean Brier (sum of squared differences over options), and ECE (10 equal-width confidence bins). Report overall plus per-workflow and per-question-type slices; do not pool this benchmark with prior Next-Laya results.
- **Environment:** local CPU only (no CUDA/GPU), Python 3.13.13, `torch==2.11.0+cpu`, `transformers==5.20.2`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `huggingface_hub==1.33.0`, `numpy==2.1.3`, `pyarrow==23.0.1`, `pandas==2.3.3`, official `laya==0.7.0` wheel sha256 `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`. This is not a 2×T4 GPU run; no latency/GPU claims.
- **Artifacts:** scratch script, predictions, and summary under `/tmp/opencode/typed-eval/`; no HF upload, no leaderboard submission, and no change to `docs/07-phase2-results.md`, weights, or existing claims.


## 23. Pre-run amendment — Typed Decisions evaluation moved to Kaggle 2×T4

Date: 2026-12-30 (UTC). Status: **locked before any Kaggle inference on this benchmark**; every byte of §1–§22 is preserved (prefix sha256 `bf3c0a5db226037a49712f90b8e245123db0a13c48ff19762422ac3cc2da18dc`).

- **User correction:** the run must not be a local laptop run; move it to Kaggle. The §22 local CPU attempt was interrupted by the user after 1,472/2,000 predictions were written. That partial run was never scored, is not a result, and its scratch files are discarded. Nothing from it is reused.
- **Execution:** Kaggle kernel `muhammadyusufsintara/next-laya-typed-decisions` (private, GPU `NvidiaTeslaT4`) with `torchrun --standalone --nproc_per_node=2`. Every rank must verify `torch.cuda.is_available()`, `torch.cuda.device_count() == 2`, and `world_size == 2` before loading or running the model; there is no 1-GPU fallback. Rank 0/1 each use one GPU and shard the 2,000 decisions, then merge all predictions and verify uniqueness and completeness. The kernel must abort without results if the 2×T4 proof fails.
- **Evaluation specification (unchanged from §22):** dataset `LocalLLaMA/typed-decisions` revision `1f659f4ed048febea6b5db8c6f34418d8e38e527`, config `all`, split `test` (400 cases, 2,000 decisions: 600 `noul`, 600 `choice`, 800 `score`); test parquet sha256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`. Frozen Next-Laya `keinan21/next-laya` revision `f5dc892b079946056dc2778a4981df22a6878102`, `model.safetensors` sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`. Zero-shot evaluation on the Typed Decisions test split by a DecisionBank-fine-tuned specialist; no training, calibration, or tuning on Typed Decisions. One request per decision (`state` + one question), Laya `choice`/`score`/`noul` adapters with the arm-2 `no`/`yes` noul labels, `max_len=512`, `head_max_len=256`, original option order/descriptions. Score all 2,000 decisions; any failed row is disclosed and counted as an error. Metrics exactly follow the benchmark scorer: top-label accuracy, mean KL(gold||pred), mean Brier, and 10-bin ECE, overall plus per-workflow and per-question-type. No pooled claim with prior benchmarks and no leaderboard submission.
- **Environment pins:** Kaggle `NvidiaTeslaT4` image, `torchrun` 2 ranks; Kaggle preinstalled PyTorch (`2.11.0+cu130` per committed Kaggle logs) and the §22 pins (`transformers==5.20.2`, `tokenizers==0.23.3`, `safetensors==0.8.0`, `huggingface_hub==1.33.0`, `numpy==2.1.3`, `pyarrow==23.0.1`, `pandas==2.3.3`), official `laya==0.7.0` wheel sha256 `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`; actual versions and GPU names are logged by the kernel.
- **Artifacts:** Kaggle kernel output `pred_rank0.jsonl`, `pred_rank1.jsonl`, `summary.json`, `run.log` (private); raw predictions remain local/private. No HF upload, no leaderboard submission, and no change to `docs/07-phase2-results.md`, weights, or existing claims.

## 24. Hasil zero-shot Typed Decisions (post-run, Kaggle 2×T4)

Date: 2027-01-01 (UTC). Status: **hasil final eval yang dikunci §22–§23**; semua byte §1–§23 dipertahankan (prefix sha256 `31cc8637f280f551ffee837875fba7097f2edf778a698a1cdedec89f94abe3bb`). Ini laporan hasil, bukan perubahan protokol atau resep.

- **Kernel:** `muhammadyusufsintara/next-laya-typed-decisions` (privat), versi 2 **COMPLETE**.
  Versi 1 gagal sebelum inferensi karena path wheel `/kaggle/input/next-laya-laya-wheel/...` tidak ada di mount Kaggle; tidak ada model yang dimuat dan tidak ada prediksi/angka yang diambil dari versi 1. Versi 2 menemukan wheel lewat glob mount (`*/laya-0.7.0-py3-none-any.whl` atau `datasets/*/*/...`) dengan SHA-256 pin yang sama, lalu lolos preflight 2 GPU.
- **Proof 2×T4:** kedua rank (`rank 0` dan `rank 1`) melaporkan `world_size=2`, `cuda_available=true`, `device_count=2`, `device_names=["Tesla T4","Tesla T4"]`, masing-masing 1.000 baris shard; `torchrun --standalone --nproc_per_node=2` selesai rc 0, merge rc 0. Environment: Python 3.13.16, `torch=2.11.0+cu130`, `transformers=5.20.2`, `tokenizers=0.23.3`, `safetensors=0.8.0`, `huggingface_hub=1.33.0`, `numpy=2.1.3`, `pandas=2.3.3`, `pyarrow=23.0.1`, `laya=0.7.0`; data sha256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`, weights sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`. Waktu inference ~12,5 detik per rank (bukan latensi terkontrol).
- **Coverage:** 2.000/2.000 decision lolos, 2.000 key unik, 0 failed; 34/2.000 ter-truncate (state token max 491, input length max 512). Semua 34 tetap diskor dan dilaporkan sebagai bagian dari 2.000.
- **Hasil overall:** accuracy `0.4725` (47,25%), KL(gold||pred) `0.898811`, Brier `0.374629`, ECE 10-bin `0.279250`, mean confidence `0.751750`.
- **Per workflow (n=500 masing-masing):**

| Workflow | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|
| `agent_trace_observability` | 38,40% | 1,036294 | 0,377867 | 0,327939 | 0,711939 |
| `customer_service` | 56,80% | 0,672957 | 0,275683 | 0,186010 | 0,753093 |
| `invoice_processing` | 53,60% | 0,832741 | 0,403293 | 0,220098 | 0,754962 |
| `security_incidents` | 40,20% | 1,053252 | 0,441672 | 0,385004 | 0,787004 |

- **Per tipe pertanyaan:**

| Tipe | n | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|
| `choice` | 600 | 38,50% | 1,393408 | 0,447118 | 0,313605 | 0,698605 |
| `noul` | 600 | 61,17% | 0,594342 | 0,332246 | 0,252607 | 0,864274 |
| `score` | 800 | 43,38% | 0,756214 | 0,352050 | 0,273465 | 0,707215 |

- **Interpretasi dan batasan:** ini zero-shot pada split test Typed Decisions oleh model yang sudah di-fine-tune di DecisionBank, bukan model yang dilatih di Typed Decisions; gold adalah rata-rata tiga sampel guru, bukan kebenaran absolut. Akurasi 47,25% dengan mean confidence 75,17% menunjukkan overconfidence (ECE 0,279). Tidak ada klaim SOTA, tidak ada klaim komparabilitas dengan benchmark lain, dan tidak ada penggabungan pooled dengan hasil DecisionBank/fresh/JEV. Tidak ada submission leaderboard.
- **Artefak:** `results-summary/v6-typed-decisions/summary.json`, `rank0_meta.json`, `rank1_meta.json`, `run.log`, `kernel.log`, dan ringkasan Markdown; prediksi raw (`predictions.jsonl`, `pred_rank0.jsonl`, `pred_rank1.jsonl`, sha256 `5aff103df705b445d0346f48f4c8fcd28baa2bbe359a5248db55fdee2e0bb57a`) disimpan lokal/gitignored, tidak masuk ledger dan tidak diunggah ke HF.


## 25. Pre-run amendment — Typed Decisions specialist fine-tune (Kaggle 2×T4)

Date: 2027-01-01 (UTC). Status: **locked before any training on Typed Decisions train**; every byte of §1–§24 is preserved (prefix sha256 `0603af82ca0c2048a2336537f42b0055d0c100ab9622433da9c0eb5eec4cfbb2`). User go-ahead recorded as `lanjut` after the feasibility answer.

- **Question and scope:** can Next-Laya be fine-tuned into a Typed Decisions specialist, and how does it score on the official test split compared with the zero-shot Next-Laya §24 result? This is a new specialist training/evaluation protocol; it does not change §22–§24 or `docs/07`.
- **Train data:** `LocalLLaMA/typed-decisions` at revision `a2d9c1e1871f380a52fa761f3eee0465ec208b33`, config `all`, split `train`: 1,200 cases / 6,000 decisions. Train parquet sha256 `46a58d63edfd86e23229c78afe8b72307bb4ca9fb0e8df180cabb3c67ec9dcd5`. Gold labels are soft distributions from three teacher samples, not ground-truth correctness. Test split and scoring stay pinned exactly as §22–§24: revision `1f659f4ed048febea6b5db8c6f34418d8e38e527`, test parquet sha256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`, 400 cases / 2,000 decisions.
- **Initialization:** frozen-pin base `keinan21/next-laya` revision `f5dc892b079946056dc2778a4981df22a6878102`, `model.safetensors` sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`. Start from this DecisionBank-fine-tuned checkpoint (not a fresh encoder); verify its sha256 before training.
- **Deterministic case-level split:** for each of the four workflows, sort the workflow's 300 `id` values by hex SHA-256 of `f"{20261224}|{case_id}"` ascending; first 30 cases are the calibration holdout, remaining 270 train. Totals: 120 calibration cases / 600 decisions (`choice` 180, `noul` 180, `score` 240) and 1,080 train cases / 5,400 decisions (`choice` 1,620, `noul` 1,620, `score` 2,160). No case crosses the split. The test parquet is never read during training or calibration/model selection; it is read once for final scoring only.
- **Preprocessing:** every decision (train, calibration, test) is built through the same evaluation adapter path: `to_laya_question` (arm-2 `noul` labels `{"false":"no","true":"yes"}`, trivial `yes/no/true/false` noul criteria cleaning), then `laya.train.to_internal`, `target_from_gold` for train targets, `encode_state`, and `make_item`; `max_len=512`, `head_max_len=256`, one question per item, original option order, `shuffle_options=()`. Every one of the 6,000 train decisions must yield a valid item; any skip/rejection aborts the run rather than silently dropping rows. Raw `items_from_rows` is not used because it omits the evaluation adapter's noul labels.
- **Training recipe (locked, single seed):** `soft_ce_loss`; seed `20261224`; 4 epochs; `micro_batch=8`; `grad_accum=4`; world size 2; effective batch `8 × 2 × 4 = 64`; AdamW weight decay `0.01`; encoder LR `2.5e-5`, head LR `1e-4`, `min_lr=1e-6`; cosine annealing `T_max=340` updates, no warmup, `eta_min=1e-6`; gradient clip `1.0`; CUDA fp16 autocast with `GradScaler`; encoder inner gradient checkpointing enabled plus `head_checkpointing=True`; `find_unused_parameters=True`. Global order per epoch is `random.Random(seed + epoch).shuffle(list(range(5400)))`, then rank shard `order[rank::2]` (2,700 items/rank, no tail drop); 338 micro-steps/rank/epoch, 85 optimizer updates/epoch, 340 updates total. Per-rank stochastic RNG is seeded with `seed + 1000 + rank`. Only the final epoch checkpoint is saved on rank 0 via `laya.train.save_checkpoint`; no epoch/model selection on test. Saved config preserves base keys, sets `max_len=512`, `head_max_len=256`, `option_layout="sequential"`, `fine_tuned=true`, raw `temperature=[1.0,1.0,1.0]`, and omits `temperature_by_options`; record its `model.safetensors` sha256.
- **GPU execution proof:** private Kaggle kernel on `NvidiaTeslaT4`, `torchrun --standalone --nproc_per_node=2` with NCCL for training, calibration inference, and test inference. Both ranks must verify `world_size==2`, CUDA available, `torch.cuda.device_count()==2`, and both devices are Tesla T4; any failure aborts with no 1-GPU fallback. CPU merge/temperature fit after GPU inference is allowed and is not a GPU run. Environment pins match §23/§24: Python 3.13.x, `torch=2.11.0+cu130`, `transformers=5.20.2`, `tokenizers=0.23.3`, `safetensors=0.8.0`, `huggingface_hub=1.33.0`, `numpy=2.1.3`, `pandas=2.3.3`, `pyarrow=23.0.1`, official `laya==0.7.0` wheel sha256 `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`.
- **Calibration (secondary, train-only):** after training, run fp32 logits over the 600 calibration-holdout decisions in parallel on both ranks, gather, and fit `laya.calibrate.fit_temperature_map(records)` with target soft gold distributions. With `MIN_BUCKET_N=2000`, per-bucket temperatures are expected to be omitted and type-level scalars used; record `n_by_bucket`, `temperature`, `temperature_by_options`, and `temperature_clamped` in `calibration.json`. No test row enters calibration, and calibration does not select epochs or weights.
- **Test evaluation (once, locked scorer):** run the trained checkpoint once on the 2,000 test decisions with both ranks (1,000 per rank, sorted by input length per rank as in §23), store raw option logits and alignment metadata, and merge with uniqueness/completeness checks plus rank proofs and trained-weight sha agreement. Benchmark scorer definitions are unchanged from §22: top-label accuracy vs gold argmax, mean KL(gold||pred) with `max(p,1e-9)`, mean Brier (sum of squared differences), 10-bin ECE, and mean top confidence; report overall, per workflow, and per question type. **Primary metrics use raw softmax (temperature 1.0) of the trained checkpoint**, matching §24; calibrated probabilities from the train-only fit are reported separately as secondary/descriptive. Any failed/skipped test row is counted as an error and disclosed; truncation is disclosed.
- **Reporting and scope:** single locked seed only; no variance claim (fewer than 3 seeds). Report every cell, regression, truncation, and failure; no SOTA/universal-win/leaderboard claim, no pooled comparison with other benchmarks. External fitted `convaiinnovations/laya-typed-decisions` (ModernBERT-large, fitted-on-train) is context only, not a matched comparison. Raw predictions, weights, and data remain local/private/gitignored; no HF upload, no leaderboard submission, and no modification of `docs/07` (sha256 `23f13a256b4ff41c22a0adc4f53f7477b2448b3f73378b00ddb8f898c3c7267c`). If the run aborts or fails, record the failure without taking partial numbers as a result.

## 26. Pre-run amendment — koreksi implementasi GradScaler setelah run 1 gagal (tanpa ubah resep §25)

Date: 2027-01-01 (UTC). Status: **pre-run untuk run 2**; seluruh byte §1–§25 dipertahankan (prefix sha256 `b843010d9eb558c1d896400cff4c567344148346f0e6ea9f50b3b2ffbffd756a`). Ini bukan perubahan resep, data, split, resep optimisasi, kalibrasi, atau evaluasi §25; hanya mencatat kegagalan run 1 dan koreksi implementasi agar perilaku `GradScaler` sesuai resep yang sudah dikunci.

- **Run 1 gagal (dicatat, tanpa angka hasil):** kernel privat `muhammadyusufsintara/next-laya-typed-decisions-specialist` versi 1, `torchrun --standalone --nproc_per_node=2` di 2×T4 (kedua rank melaporkan `world_size=2`, `device_count=2`, `["Tesla T4","Tesla T4"]`), gagal sebelum update optimizer pertama selesai pada epoch 1 step 4 kedua rank: `RuntimeError: non-finite grad norm epoch 1 step 4 rank 0` dan `rank 1`. Save/reload probe, split, dan preprocessing 6.000 keputusan lolos; tidak ada checkpoint final, kalibrasi, prediksi test, atau angka hasil dari run 1. Parquet test tidak diunduh/dibaca.
- **Diagnosis (kernel privat debug 2×T4, tanpa data test):** kernel `muhammadyusufsintara/next-laya-typed-decisions-specialist-debug` versi 2 (`COMPLETE`) menguji batch train nyata tanpa mengubah bobot. Dengan `autocast fp16` dan gradien tanpa scaling, semua gradien finite (rank 0: 0/284 tensor non-finite, gnorm 40,245; rank 1: 0/284, gnorm 88,651); dengan `autocast + DDP sync` juga finite (gnorm 57,835 kedua rank); fp32 juga finite. Dengan faktor scaling default `GradScaler` 65536, 222 (rank 0) dan 223 (rank 1) tensor gradien menjadi non-finite karena overflow fp16 di backward, sehingga `unscale_` tetap non-finite, `clip_grad_norm_` mengembalikan NaN, `scaler.step` melewati update (parameter tidak berubah), dan `scaler.update` menurunkan skala 65536 → 32768. Gradient checkpointing dan DDP bukan penyebab (hasil tanpa checkpointing sama; DDP sync tanpa scaling finite). Versi 1 kernel debug gagal import sebelum tes apa pun; tidak ada angka yang dipakai dari versi itu.
- **Koreksi implementasi (berlaku mulai run 2):** menghapus assertion tambahan yang mengabort saat gradien non-finite; memakai semantik standar `torch.amp.GradScaler("cuda")` dengan default `init_scale=65536`, `growth_factor=2.0`, `backoff_factor=0.5`, `growth_interval=2000`. Bila gradien setelah `unscale_` non-finite, `scaler.step(optimizer)` melewati update dan `scaler.update()` menurunkan skala; `scheduler.step()` tetap dipanggil per attempt update, dan total attempt tetap 340 (85/epoch, 4 epoch). Script mencatat setiap update yang dilewati (epoch, micro-step, attempt ke-, skala sebelum/sesudah), jumlah attempt/applied/skipped, state dan riwayat skala, serta memeriksa daftar skip identik di kedua rank; `loss` non-finite tetap mengabort. Resep §25 lain (data, split, urutan, seed, batch, epoch, LR, weight decay, clip, checkpointing, `soft_ce_loss`, kalibrasi, scorer test, model awal, pin environment) tidak berubah. Jumlah update yang benar-benar diterapkan versus dilewati wajib dilaporkan di bagian hasil post-run.
- **Batasan:** run 1 tetap dicatat sebagai kegagalan tanpa hasil parsial; run 2 memakai kernel privat yang sama (versi baru) dan akan dicatat sebagai hasil final bila selesai. Tidak ada perubahan pada `docs/07` (sha256 `23f13a256b4ff41c22a0adc4f53f7477b2448b3f73378b00ddb8f898c3c7267c`), data test, atau protokol §22–§25.

## 27. Hasil fine-tune specialist Typed Decisions (post-run, Kaggle 2×T4)

Date: 2027-01-01 (UTC). Status: **hasil final run 2 yang mengikuti protokol terkunci §25 dan amendemen implementasi §26**; seluruh byte §1–§26 dipertahankan (prefix sha256 `ac8618dee6217160625c780883a4c63a9aecd58a0ad3202f4a73528587afe8f9`). Ini laporan hasil, bukan perubahan protokol atau resep.

- **Kernel dan kegagalan run 1:** kernel privat `muhammadyusufsintara/next-laya-typed-decisions-specialist` versi 2 **COMPLETE**; script training sha256 `a5494432afec237347bf93edf508e675090d937848ccc34198ea725d152cfd4d`, script evaluasi sha256 `f3cfdf1c565f996d02b2455335c66b592204356559292981d41c3eec097f414c`. Run 1 (versi 1) gagal sebelum update optimizer pertama dan dicatat di §26 tanpa angka hasil; tidak ada output run 1 yang dipakai. Parquet test tidak disentuh selama training (`test_parquet_touched=false`); kernel mengunduh test setelah `TRAINING+SAVE+CALIBRATION COMPLETE` (log kernel: train sha pada ~36 dtk, test sha pada ~730 dtk).
- **Proof 2×T4:** training dan evaluasi masing-masing `torchrun --standalone --nproc_per_node=2`; kedua rank melaporkan `world_size=2`, `cuda_available=true`, `device_count=2`, `device_names=["Tesla T4","Tesla T4"]`, rc 0; evaluasi rank 1.000 baris/rank, merge rc 0. Environment: Python 3.13.16, `torch=2.11.0+cu130`, `transformers=5.20.2`, `tokenizers=0.23.3`, `safetensors=0.8.0`, `huggingface_hub=1.33.0`, `numpy=2.1.3`, `pandas=2.3.3`, `pyarrow=23.0.1`, `laya=0.7.0`; base revision `f5dc892b079946056dc2778a4981df22a6878102`, base weights sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`, train revision `a2d9c1e1871f380a52fa761f3eee0465ec208b33`, data train sha256 `46a58d63edfd86e23229c78afe8b72307bb4ca9fb0e8df180cabb3c67ec9dcd5`, test revision `1f659f4ed048febea6b5db8c6f34418d8e38e527`, data test sha256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`.
- **Split dan preprocessing:** split case-level deterministik §25 cocok persis: calibration 120 case / 600 decision (`choice` 180, `noul` 180, `score` 240; sha `9402f37a8bb429ca6cba7e19065189b8fe42d127d2f906400045b647ec7b1739`, 6 ter-truncate) dan train 1.080 case / 5.400 decision (`choice` 1.620, `noul` 1.620, `score` 2.160; sha `332948e7d80303a449fd764192c02d671547a3c6bac8b9055683ab271f3ad3b5`, 70 ter-truncate). Semua decision train/calibration lolos preprocessing lewat jalur adapter evaluasi yang sama; 0 gagal/skip. Gradient checkpointing aktif (`encoder.encoder.set_gradient_checkpointing(True)` + `head_checkpointing=True`).
- **Training (locked §25 + §26):** 4 epoch × 338 micro-step/rank; 85 attempt update/epoch; total **340 attempt, 333 diterapkan, 7 dilewati** oleh semantik standar `GradScaler` (init skala 65536, growth 2.0, backoff 0.5, growth_interval 2000; final skala 512, `_growth_tracker=333`). Ketujuh skip identik di kedua rank dan berurutan di epoch 1 attempt 1–7 (micro-step 4, 8, 12, 16, 20, 24, 28): skala `65536→32768→16384→8192→4096→2048→1024→512` karena gradien setelah `unscale_` non-finite; 0 skip pada 333 attempt berikutnya. `scheduler.step()` dipanggil per attempt sesuai §26; PyTorch mengeluarkan satu `UserWarning` `lr_scheduler.step()` sebelum `optimizer.step()` per rank pada attempt pertama yang di-skip. Field `lr_first_update` mencatat LR terjadwal attempt 1 (`2,5e-5` / `1e-4`) yang di-skip; update pertama yang benar-benar diterapkan (attempt 8) memakai LR cosine setelah 7 langkah scheduler ≈ `2,4975e-5` / `9,9896e-5`; update terakhir yang diterapkan (attempt 340) `1,000512e-6` / `1,002113e-6`; LR akhir setelah 340 langkah `1e-6`. Mean loss epoch 1–4: `1,0127`, `0,8508`, `0,8203`, `0,8012`. Waktu training + save + kalibrasi `676,8` detik; puncak memori rank 0/1 `3741,7` / `3741,0` MiB. Checkpoint final disimpan/di-reload sha256 `676c66b13083b25ba91f6023ff310036a104f330c9336437762c95ba82389d24` (287.471.824 byte; base sha berubah dari `85f24b...`); config tersimpan mempertahankan `max_len=512`, `head_max_len=256`, `option_layout=sequential`, `temperature=[1.0,1.0,1.0]`, `fine_tuned=true`, tanpa `temperature_by_options`.
- **Kalibrasi (sekunder, train-only):** 600 decision holdout (300 baris/rank), 0 gagal/skip, 6 ter-truncate, fp32 tanpa autocast, 7,6 detik. `fit_temperature_map` dengan `MIN_BUCKET_N=2000` tidak memasang temperature per-bucket; `temperature` per tipe (urutan `choice`, `score`, `noul`) = `1,109435`, `1,075293`, `1,207311`; `temperature_by_options={}`, `temperature_clamped={}`, `n_by_bucket={"choice:3-5":180,"noul:2":180,"score:3-5":240}`. Tidak ada baris test yang masuk kalibrasi.
- **Evaluasi test (sekali):** 2.000/2.000 decision diskor, 2.000 key unik, 0 failed; 34 ter-truncate (16 rank 0, 18 rank 1; semuanya `customer_service`, himpunan key sama dengan §24) tetap diskor. Inferensi ~10,0 detik per rank; bukan latensi terkontrol. Raw logits→softmax primer; calibrated memakai temperatures train-only. `predictions.jsonl` lokal/gitignored sha256 `4a61bac7cbcd5c2b4704d6a08985b4a0b8351dec5686c192b6a11bf0f9d8ac69`.

**Overall (n=2.000):**

| Regime | Accuracy | KL(gold\|\|pred) | Brier | ECE 10-bin | Mean conf |
|---|---:|---:|---:|---:|---:|
| Zero-shot §24 | 47,25% | 0,898811 | 0,374629 | 0,279250 | 0,751750 |
| Specialist raw (primer) | 78,60% | 0,093650 | 0,050894 | 0,135462 | 0,650538 |
| Specialist calibrated (sekunder) | 78,60% | 0,089659 | 0,048958 | 0,157871 | 0,628129 |

**Per workflow, primer raw (n=500 masing-masing; delta terhadap §24):**

| Workflow | Accuracy | Δacc | KL | ΔKL | Brier | ΔBrier | ECE | ΔECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `agent_trace_observability` | 75,00% | +36,60% | 0,078932 | -0,957362 | 0,046704 | -0,331163 | 0,173676 | -0,154263 | 0,576324 |
| `customer_service` | 78,60% | +21,80% | 0,102101 | -0,570855 | 0,052410 | -0,223273 | 0,112433 | -0,073577 | 0,673567 |
| `invoice_processing` | 82,80% | +29,20% | 0,118952 | -0,713788 | 0,061867 | -0,341426 | 0,086921 | -0,133176 | 0,753966 |
| `security_incidents` | 78,00% | +37,80% | 0,074613 | -0,978639 | 0,042596 | -0,399077 | 0,181706 | -0,203298 | 0,598294 |

**Per tipe pertanyaan, primer raw (delta terhadap §24):**

| Type | n | Accuracy | Δacc | KL | ΔKL | Brier | ΔBrier | ECE | ΔECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `choice` | 600 | 75,17% | +36,67% | 0,126036 | -1,267372 | 0,065649 | -0,381469 | 0,126230 | -0,187375 | 0,625436 |
| `noul` | 600 | 85,33% | +24,17% | 0,053982 | -0,540360 | 0,038876 | -0,293370 | 0,088049 | -0,164559 | 0,765285 |
| `score` | 800 | 76,12% | +32,75% | 0,099111 | -0,657104 | 0,048842 | -0,303208 | 0,177947 | -0,095518 | 0,583303 |

**Sekunder terkalibrasi, per workflow (deskriptif):**

| Workflow | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|
| `agent_trace_observability` | 75,00% | 0,077716 | 0,046138 | 0,195886 | 0,556052 |
| `customer_service` | 78,60% | 0,098981 | 0,050949 | 0,140165 | 0,650033 |
| `invoice_processing` | 82,80% | 0,113269 | 0,059420 | 0,097562 | 0,730438 |
| `security_incidents` | 78,00% | 0,068669 | 0,039324 | 0,204006 | 0,575994 |

**Sekunder terkalibrasi, per tipe pertanyaan (deskriptif):**

| Type | n | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|
| `choice` | 600 | 75,17% | 0,120574 | 0,062638 | 0,152920 | 0,599465 |
| `noul` | 600 | 85,33% | 0,051459 | 0,037426 | 0,114997 | 0,738336 |
| `score` | 800 | 76,12% | 0,095122 | 0,047346 | 0,194278 | 0,566972 |

- **Perbandingan dan regresi:** terhadap zero-shot §24, primary raw membaik di semua sel workflow/tipe pada accuracy, KL, Brier, dan ECE; mean confidence menurun di semua sel. Kalibrasi sekunder menurunkan KL dan Brier di semua sel (overall KL `0,093650→0,089659`, Brier `0,050894→0,048958`) tanpa mengubah accuracy, tetapi **memperburuk ECE di semua sel** (overall `0,135462→0,157871`; delta +0,010641 sampai +0,027732) dan menurunkan mean confidence ke `0,628129`; karena itu kalibrasi tetap sekunder. Subset 34 ter-truncate (semua `customer_service`): accuracy `85,29%`, KL `0,065055`, mean conf `0,662850`; 1.966 non-truncate: accuracy `78,48%`, KL `0,094144`, mean conf `0,650325` (deskriptif, bukan kausal).
- **Batasan dan cakupan:** single seed `20261224`, tanpa klaim variance (kurang dari 3 seed); gold adalah rata-rata tiga sampel guru, bukan kebenaran absolut. Model dilatih pada 1.080 case train Typed Decisions dan dievaluasi sekali pada test; 7 attempt update dilewati karena overflow fp16 GradScaler default sehingga update efektif 333/340. Tidak ada klaim SOTA, universal-win, leaderboard, atau komparasi pooled dengan benchmark lain; eksternal `convaiinnovations/laya-typed-decisions` hanya konteks. Tidak ada upload HF, tidak ada perubahan `docs/07` (sha256 `23f13a256b4ff41c22a0adc4f53f7477b2448b3f73378b00ddb8f898c3c7267c`).
- **Artefak:** `results-summary/v7-typed-decisions-specialist/` (`summary.json` sha256 `90a509de372c1f51c8608e18ea32c3a9dd06e201509fc4d0588f4793bbe3eb38`, `train-result.json`, `train-config.json`, `calibration.json`, `preprocess-summary.json`, `save-probe.json`, `final-checkpoint-meta.json`, `final-rl_agent_config.json`, `train_rank0_meta.json`, `train_rank1_meta.json`, `eval_rank0_meta.json`, `eval_rank1_meta.json`, `train.log`, `run.log`, `merge.log`, `kernel.log`, ringkasan Markdown). Prediksi raw (`predictions.jsonl`, `pred_rank0.jsonl`, `pred_rank1.jsonl`, sha256 `4a61bac7cbcd5c2b4704d6a08985b4a0b8351dec5686c192b6a11bf0f9d8ac69`) dan bobot final (`results/typed-decisions-specialist/final/`, sha256 `676c66b13083b25ba91f6023ff310036a104f330c9336437762c95ba82389d24`) disimpan lokal/gitignored, tidak masuk ledger, dan tidak diunggah ke HF.
