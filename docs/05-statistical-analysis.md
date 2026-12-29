# Next-Laya — Analisis statistik perbandingan fresh (arm 2 vs baseline)

Dokumen ini dihasilkan dari keluaran aktual `scripts/stat_fresh_compare.py`
pada data prediksi per baris arena fresh. Semua angka di bawah dapat
diperiksa ulang dari `results-summary/v3-fresh-compare/stats/` (detail per sel
ada di `cell_tests.csv`, ringkasan model di `model_summary.csv`, provenance di
`summary.json`). Tidak ada klaim yang melampaui bukti yang tersedia.

## Ringkasan eksekutif

**Jawaban jujur:** bukti statistik **memihak arm 2 (arm2-transfer) pada
mayoritas sel** dibanding ketiga baseline, tetapi **bukan dominasi universal**:
ada regresi yang signifikan, dan perbandingan ini bercampur dengan perbedaan
protokol (transfer vs zero-shot). Karena itu klaim protokol-level
"lebih akurat daripada Laya" **belum sah**, terutama untuk DecisionBank karena
baseline donor Laya belum dijalankan. Bukti arena fresh yang ada bersifat
**per sel**.

- Dari 66 sel, arm 2 menang 47, seri 3, kalah 16 vs `laya-zs`; menang 47,
  seri 0, kalah 19 vs `julia-zs`; menang 37, seri 7, kalah 22 vs `bekko-zs`
  (deskriptif berpasangan per sel).
- Uji McNemar eksak dua sisi per sel dengan koreksi Benjamini–Hochberg (BH)
  dalam keluarga 66 sel per baseline: **35 sel** signifikan vs `laya-zs`
  (30 positif, 5 negatif), **41** vs `julia-zs` (31 positif, 10 negatif),
  **23** vs `bekko-zs` (17 positif, 6 negatif). Dengan Holm yang lebih ketat:
  **32** (28 positif, 4 negatif), **30** (25 positif, 5 negatif), **18**
  (14 positif, 4 negatif).
- Akurasi mikro keseluruhan (deskriptif, pooled): arm 2 **0,5029**
  (CI 95% cluster-bootstrap 0,4111–0,5844), `laya-zs` 0,4144,
  `julia-zs` 0,4343, `bekko-zs` 0,4608. Angka pooled ini **bukan** dasar
  klaim lintas dataset.
- Regresi nyata ada, misalnya vs `laya-zs`: Delvix `track1/recommended_action`
  −26,26 pp (q_BH = 5,24e−59) dan `track2/recommended_action` −25,33 pp.
  Vs `julia-zs`/`bekko-zs`, regresi terbesar ada di Delvix
  `has_prompt_injection` (−56,80/−58,29 pp, q_BH sangat kecil).
- Sensitivitas Wilcoxon tingkat sel (sekunder, deskriptif): delta akurasi arm 2
  lebih tinggi secara statistik untuk ketiga baseline (p = 2,511e−05;
  1,618e−04; 0,011825; Holm-lintas-baseline 7,532e−05; 3,237e−04; 0,011825),
  tetapi sel bukan sampel acak independen.
- **Sensitivitas cluster-robust (non-konfirmatori; docs/06 §2.1).** Uji utama
  tetap McNemar baris-level. Dengan cluster sign-flip permutation (BH dalam
  keluarga 66 sel per baseline; 49 sel per baseline berklaster unik `k = n`
  memakai McNemar eksak dua sisi, 17 sel `k < n` memakai exact enumeration/20k
  MC), hitungan signifikan menjadi vs `laya-zs` **37** (32+/5−; Holm 28:
  24+/4−), vs `julia-zs` **40** (30+/10−; Holm 28: 23+/5−), vs `bekko-zs`
  **23** (17+/6−; Holm 15: 11+/4−). Pola kesimpulan sama dengan uji baris.
- **Sensitivitas truncation (complete-case).** Setelah mengeluarkan baris yang
  terpotong pada salah satu model, sel BH-signifikan yang tersisa (dari sel
  asli) vs `laya-zs` **34/35**, vs `julia-zs` **38/41**, vs `bekko-zs`
  **22/23**; regresi Delvix `recommended_action` vs `laya-zs` tetap signifikan
  dengan arah sama (track1 n = 497, Δ = −27,97 pp, q = 1,37e−19; track2
  n = 90, Δ = −21,11 pp, q = 0,00839). **6** sel×baseline complete-case n = 0
  (semuanya Delvix `track4` `primary_category`/`recommended_action`), sehingga
  tidak dapat diuji pada subset ini.
- **Kalibrasi & selective risk (deskriptif per sel, lower-is-better).** Arm 2
  menang lebih sering daripada kalah vs `laya-zs` pada ECE 15-bin 48/0/18,
  Brier 53/0/13, AURC 51/2/13; vs `julia-zs` menang lebih banyak lagi (ECE
  58/0/8; Brier 58/0/8); tetapi vs `bekko-zs` arm 2 **kalah** pada ECE 28/0/38
  (Brier 34/0/32). Klaim kalibrasi tidak universal.
- **Diagnosis regresi (eksploratif; docs/06 §2.4).** Mekanisme dominan yang
  terlihat: collapse opsi tunggal pada Delvix `recommended_action`; collapse
  mayoritas-kelas baseline pada `has_prompt_injection` vs bias threshold arm 2;
  polaritas mayoritas berlawanan pada `needs_human_approval`; kebingungan opsi
  berdekatan pada `soar_playbook`; preferensi kelas modal pada `verdict`;
  penekanan `approve` pada Chris T5 dan default-false pada T3. Semua label
  **eksploratif**, bukan klaim kausal; tidak ada threshold terpasang yang
  di-fit/di-deploy ke test (sweep threshold oracle pada label test hanyalah
  diagnostik post-hoc, lihat Diagnosis regresi).
- **Caveat utama:** `arm2-transfer` adalah DecisionBank-FT (transfer), sedangkan
  ketiga baseline adalah zero-shot. Tanpa baseline Laya donor di DecisionBank
  dan tanpa run FT target (`RUN_FT`), klaim kemenangan protokol belum dapat
  ditegakkan.

## Data dan validasi

Sumber: prediksi per baris `zs-{arm2-transfer,laya-zs,julia-zs,bekko-zs}`,
metrik committed `results-summary/v3-fresh-compare/zs-*-metrics.csv`
(arm2 difilter `mode == "transfer"` → 66 sel), dan `rank_info` rank 0/1.

| Pemeriksaan | Hasil |
|---|---:|
| Baris total per model | 29.284 |
| Baris berlabel (`label_index is not None`) | 29.194 |
| Sel (dataset × split × task) | 66 |
| Dataset | 6 |
| Baris tanpa label (dikeluarkan dari metrik) | 90 |
| Skip / error (semua model) | 0 / 0 |
| Set UID identik lintas 4 model | ya |
| Label (`label_index`) identik lintas 4 model | ya |
| Sel identik dengan `metrics.csv` committed | ya (66 sel per model) |
| Selisih maks. akurasi hitung-ulang vs committed | **4,983e−07** (toleransi 2e−06) |

Akurasi sel dihitung ulang dari `argmax(probs)` dibanding `label_index`, lalu
dicocokkan dengan `accuracy` di `metrics.csv`; selisih maksimum 4,983e−07
(dari pembulatan 6 desimal metrik). Validasi gagal-loud bila jumlah baris,
sel, UID, label, skip/error, atau akurasi tidak cocok.

Jumlah baris berlabel per dataset: Chris0035 Enterprise 1.855 (24 sel),
DecisionGator 4.346 (8 sel), Delvix Cyber 14.538 (22 sel), LiveQA Moderation
1.000 (5 sel), Tamarillo Refusal 5.065 (4 sel), Tamarillo Routing 2.390
(3 sel).

## Metode

1. **McNemar eksak berpasangan per sel** untuk tiap baseline. Untuk sel dengan
   n baris berlabel: `a` = keduanya benar, `b` = arm 2 benar & baseline salah,
   `c` = arm 2 salah & baseline benar, `d` = keduanya salah. `b + c` adalah
   pasangan diskordan; p dua sisi = `scipy.stats.binomtest(b, b+c, 0.5).pvalue`
   (p = 1 bila `b + c = 0`). Delta akurasi arm 2 − baseline =
   `(b − c) / n × 100` poin persen (pp).
2. **CI 95% berpasangan** untuk delta: bootstrap multinomial atas empat hitungan
   bersama `(a, b, c, d)` dengan 4.000 resampel, seed tetap 20261228, persentil
   2,5/97,5. Vektor dan deterministik.
3. **Koreksi uji berganda:** dalam setiap keluarga baseline (66 sel), dihitung
   q BH (`q_bh`) dan p Holm (`p_holm`). Bintang heatmap: `*` bila `q_bh < 0,05`;
   `**` bila `p_holm < 0,05` (lebih ketat; secara matematis mengimplikasikan
   `q_bh < 0,05`). Untuk ringkasan saja, BH/Holm global atas 198 uji juga
   dihitung.
4. **Sensitivitas tingkat sel (sekunder/deskriptif):** Wilcoxon signed-rank dua
   sisi atas 66 delta akurasi sel per baseline (`scipy.stats.wilcoxon`, opsi
   default), lalu Holm atas 3 p-value baseline. Ini **bukan** uji utama karena
   66 sel bukan sampel acak independen; hanya indikator arah.
5. **Ringkasan model:** micro accuracy = total benar / total berlabel; macro
   cell accuracy = rata-rata akurasi 66 sel (atau sel dalam dataset). CI 95%
   micro memakai **cluster bootstrap per sel** (resampel sel dengan
   pengembalian, 4.000 rep, bobot n sel; untuk scope dataset, resampel hanya
   sel dataset itu), seed tetap. Parameter (juta): arm2-transfer 143,72;
   laya-zs 321,9; julia-zs 144,29; bekko-zs 68,0. Waktu evaluasi = `seconds`
   maksimum rank 0/1; memori = `peak_allocated_mb` maksimum rank 0/1.
6. **Pareto:** himpunan non-dominated dengan meminimalkan x (jumlah parameter
   atau waktu evaluasi) dan memaksimalkan y (akurasi mikro keseluruhan atau
   dalam dataset).
7. **Mengapa bukan t-test pooled:** baris tidak independen (variasi pertanyaan/
   state berulang dalam satu sel), ukuran sel sangat timpang (n dari 18 sampai
   4.106), dan protokol melarang klaim pooled lintas dataset. Uji berpasangan
   per sel memakai pasangan baris yang sama sehingga variasi antar-sel tidak
   mengaburkan efek; ringkasan pooled hanya dilaporkan sebagai deskripsi.
   Asumsi McNemar: baris dalam sel independen (sebenarnya berklaster, sehingga
   p bisa anti-konservatif); asumsi CI bootstrap: sel adalah unit sampling.

### Sensitivitas pasca-data (docs/06 §2.1–2.3; non-konfirmatori)

Semua analisis di bawah ini adalah **sensitivitas**, dijalankan pada prediksi/
manifest fresh v3 yang sama, deterministik dengan seed `20261228`, 20.000
resampel permutasi, dan 4.000 resampel bootstrap. Uji utama yang dilaporkan
tetap McNemar baris-level di atas.

#### 2.1 Sensitivitas cluster-robust per sel

Untuk tiap sel dan baseline, kontribusi klaster `i` adalah
`d_i = (# arm2 benar & baseline salah) − (# arm2 salah & baseline benar)`.
Uji **cluster sign-flip permutation dua sisi** atas `Σ_i s_i d_i`,
`s_i ∈ {−1,+1}`:

- bila `k = n` (semua klaster singleton; 49 sel per baseline, n ≥ 28), p
  dihitung dengan **McNemar eksak dua sisi berpasangan**
  `binomtest(b, b+c, 0.5).pvalue` atas pasangan diskordan `(b, c)`; ini setara
  dengan enumerasi eksak seluruh `2^k` pola sign-flip singleton, dan `p = 1`
  bila `b + c = 0`;
- bila `k < n` (17 sel per baseline): semua `2^k` pola dievaluasi eksak bila
  `k ≤ 16`, selain itu 20.000 resampel Monte Carlo dengan koreksi
  `(count+1)/(n_perm+1)`; `p = 1` bila semua `d_i = 0`.

CI 95% delta memakai **cluster bootstrap** 4.000 resampel klaster dengan
pengembalian di dalam sel (persentil 2,5/97,5). Nilai p dikoreksi BH dan Holm
**di dalam keluarga 66 sel per baseline** (bukan lintas dataset).

Kunci klaster mengikuti docs/06 §2.1 (`meta.group`, `meta.session_id`,
`meta.pair_id`, `meta.case_id`, `uid`). **Diskrepansi terdokumentasi:** pada sel
`tamarillo_refusal / phi4_disclaimer_stress / refusal`, `meta.pair_id` bernilai
`null` pada `252/252` baris (`252` berlabel), berbeda dari docs/06 §2.1. Analisis
memakai fallback `meta.topic` → `30` klaster (ukuran `18×6` (18 klaster × 6
baris) dan `12×12` (12 klaster × 12 baris)); hasil sel ini bergantung pada
pilihan fallback tersebut (lihat catatan amendemen docs/06 §2.1).

#### 2.2 Sensitivitas truncation

Flag `truncated` per baris per model dipakai untuk:

1. **Complete-case:** hanya baris berlabel yang **tidak** terpotong pada kedua
   model (arm 2 dan baseline). `n`, akurasi, delta (pp), dan McNemar eksak dua
   sisi dihitung ulang; BH dalam 66 sel per baseline. Penyebut dilaporkan
   eksplisit: **29.194** baris berlabel vs **29.284** baris total (90 baris tanpa
   label dikeluarkan dari metrik). Sel dengan complete-case `n = 0` memiliki
   akurasi/delta `NA` dan `p = 1` untuk BH keluarga. Selisih/strata delta hanya
   dilaporkan bila `n ≥ 20`.
2. **Tabulasi silang truncation** per sel atas baris berlabel: `neither`,
   `arm2_only`, `base_only`, `both`.
3. **Korelasi Spearman** deskriptif lintas 66 sel antara
   `trunc_rate_arm2 − trunc_rate_baseline` dan delta akurasi baris-level (pp).
4. **Inventaris truncation semua baris** (29.284): jumlah dan persentase baris
   terpotong per model.

#### 2.3 Kalibrasi dan selective risk (deskriptif per sel)

Dihitung dari probabilitas raw, hanya baris berlabel, **per sel per model**
(tanpa pooling lintas sel, tanpa fitting suhu/kalibrasi):

- **ECE 15-bin** dengan semantik yang sama dengan `laya.common.ece_score`
  (kalibrasi ulang cocok dengan metrik committed, selisih maks. < 1e−06).
- **Brier multiclass** dengan target distribusi label (bukan one-hot
  hard-label approximation).
- **Mean confidence** = rata-rata probability maksimum.
- **Risk@coverage** untuk coverage `{0.5, 0.7, 0.8, 0.9, 1.0}`: pilih baris
  paling yakin per sel (sort deterministik, tie-break `uid`), risiko =
  `1 − akurasi` pada subset terpilih.
- **AURC** trapezoidal dari kurva risk–coverage.

Ringkasan perbandingan hanya **hitungan sel menang/seri/kalah (W/T/L)**;
**lower is better** untuk ECE, Brier, AURC, dan risk@coverage.

## Hasil

### Ringkasan model (deskriptif)

| Model | Peran | Micro acc | Macro cell acc | CI 95% micro | Parameter (juta) | Waktu maks. rank (dtk) | Peak memori (MB) |
|---|---|---:|---:|---|---:|---:|---:|
| arm2-transfer | DecisionBank-FT (transfer) | 0,5029 | 0,5582 | 0,4111–0,5844 | 143,72 | 196,7 | 1.245,3 |
| laya-zs | zero-shot | 0,4144 | 0,4583 | 0,3343–0,4781 | 321,90 | 203,8 | 1.790,2 |
| julia-zs | zero-shot | 0,4343 | 0,4521 | 0,3501–0,5101 | 144,29 | 338,7 | 951,3 |
| bekko-zs | zero-shot | 0,4608 | 0,5150 | 0,3763–0,5418 | 68,00 | 418,4 | 2.120,3 |

Semua n = 29.194 baris berlabel, 66 sel. Angka di atas adalah ringkasan
deskriptif; CI lebar karena variasi antar-sel besar.

### Agregat per baseline (arm 2 − baseline)

| Baseline | Menang/Seri/Kalah sel | Median Δ (pp) | Mean Δ (pp) | Sig. BH (+/−) | Sig. Holm (+/−) | Wilcoxon p | p Holm lintas baseline |
|---|---:|---:|---:|---|---|---:|---:|
| laya-zs | 47/3/16 | +9,39 | +9,99 | 35 (30/5) | 32 (28/4) | 2,511e−05 | 7,532e−05 |
| julia-zs | 47/0/19 | +10,59 | +10,61 | 41 (31/10) | 30 (25/5) | 1,618e−04 | 3,237e−04 |
| bekko-zs | 37/7/22 | +1,93 | +4,32 | 23 (17/6) | 18 (14/4) | 0,011825 | 0,011825 |

Catatan: +/- adalah jumlah sel signifikan dengan delta positif/negatif.
Wilcoxon adalah sensitivitas sekunder/deskriptif. Global 198 uji: BH
signifikan 99 (79 positif, 20 negatif); Holm signifikan 74 (63 positif,
11 negatif).

### Kemenangan dan regresi teratas (signifikan BH, q_BH < 0,05)

**Arm 2 vs `laya-zs` — 5 kemenangan terbesar**

| Dataset | Split | Task | n | Acc arm2 | Acc laya | Δ (pp) | q_BH | p_Holm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| delvix_cyber | track3 | adversarial_tampering | 300 | 0,770 | 0,107 | +66,33 | 1,91e−44 | 7,28e−44 |
| chris0035_enterprise | d1_dev | T2 | 60 | 0,800 | 0,233 | +56,67 | 7,14e−08 | 9,54e−07 |
| liveqa_moderation | test | duplicate_of | 200 | 0,805 | 0,330 | +47,50 | 3,33e−16 | 2,38e−15 |
| delvix_cyber | track4 | severity | 240 | 0,379 | 0,000 | +37,92 | 1,07e−26 | 5,01e−26 |
| liveqa_moderation | test | safe | 200 | 0,635 | 0,285 | +35,00 | 3,18e−07 | 4,53e−06 |

**Arm 2 vs `laya-zs` — 5 regresi terbesar**

| Dataset | Split | Task | n | Acc arm2 | Acc laya | Δ (pp) | q_BH | p_Holm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| delvix_cyber | track1 | recommended_action | 1683 | 0,099 | 0,362 | −26,26 | 5,24e−59 | 1,03e−58 |
| delvix_cyber | track2 | recommended_action | 300 | 0,120 | 0,373 | −25,33 | 4,81e−10 | 5,69e−09 |
| delvix_cyber | track2 | needs_human_approval | 300 | 0,423 | 0,593 | −17,00 | 0,0064 | 0,109 |
| delvix_cyber | track3 | soar_playbook | 300 | 0,143 | 0,267 | −12,33 | 0,00121 | 0,0205 |
| delvix_cyber | track1 | needs_human_approval | 1683 | 0,452 | 0,567 | −11,53 | 4,22e−06 | 6,60e−05 |

**Arm 2 vs `julia-zs` — regresi teratas (BH signifikan)**

| Dataset | Split | Task | n | Acc arm2 | Acc julia | Δ (pp) | q_BH | p_Holm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| delvix_cyber | track2 | has_prompt_injection | 300 | 0,277 | 0,857 | −58,00 | 6,96e−29 | 3,86e−28 |
| delvix_cyber | track1 | has_prompt_injection | 1683 | 0,304 | 0,872 | −56,80 | 6,40e−165 | 6,40e−165 |
| chris0035_enterprise | d2_dev | T5 | 56 | 0,125 | 0,446 | −32,14 | 0,00305 | 0,0515 |
| chris0035_enterprise | d1_heldout | T5 | 120 | 0,192 | 0,375 | −18,33 | 0,0128 | 0,214 |
| delvix_cyber | track3 | soar_playbook | 300 | 0,143 | 0,320 | −17,67 | 2,91e−06 | 4,46e−05 |

**Arm 2 vs `bekko-zs` — regresi teratas (BH signifikan)**

| Dataset | Split | Task | n | Acc arm2 | Acc bekko | Δ (pp) | q_BH | p_Holm |
|---|---|---|---:|---:|---:|---:|---:|---:|
| delvix_cyber | track2 | has_prompt_injection | 300 | 0,277 | 0,867 | −59,00 | 1,14e−29 | 4,34e−29 |
| delvix_cyber | track1 | has_prompt_injection | 1683 | 0,304 | 0,887 | −58,29 | 2,22e−174 | 2,22e−174 |
| chris0035_enterprise | d2_dev | T5 | 56 | 0,125 | 0,357 | −23,21 | 0,0420 | 0,644 |
| delvix_cyber | track2 | verdict | 300 | 0,420 | 0,560 | −14,00 | 0,0107 | 0,155 |
| delvix_cyber | track1 | verdict | 1683 | 0,431 | 0,543 | −11,23 | 8,91e−08 | 8,91e−07 |

Kemenangan terbesar arm 2 vs `julia-zs` dan `bekko-zs` (LiveQA
`kind`/`duplicate_of`, Delvix `adversarial_tampering`/`has_prompt_injection`
track4, Chris `T2`) top-5-nya ada di `summary.json`; seluruh sel ada di
`cell_tests.csv`.
Perhatikan bahwa sebagian sel "signifikan BH" tidak lolos Holm (mis. vs
`laya-zs` `track2/needs_human_approval` q = 0,0064 tetapi p_Holm = 0,109);
kolom Holm disertakan agar tidak terbaca berlebihan.

### Akurasi mikro per dataset (deskriptif dalam dataset, tanpa pooling)

| Dataset | n baris | n sel | arm2-transfer | laya-zs | julia-zs | bekko-zs |
|---|---:|---:|---:|---:|---:|---:|
| chris0035_enterprise | 1855 | 24 | 0,6356 | 0,5472 | 0,5741 | 0,6496 |
| decisiongator | 4346 | 8 | 0,6875 | 0,5957 | 0,5154 | 0,5676 |
| delvix_cyber | 14538 | 22 | 0,3617 | 0,3307 | 0,3752 | 0,3911 |
| liveqa_moderation | 1000 | 5 | 0,6270 | 0,3440 | 0,3150 | 0,4290 |
| tamarillo_refusal | 5065 | 4 | 0,6746 | 0,5179 | 0,4956 | 0,5019 |
| tamarillo_routing | 2390 | 3 | 0,5067 | 0,3008 | 0,4577 | 0,4707 |

Arm 2 memimpin micro dalam dataset di DecisionGator, LiveQA,
Tamarillo Refusal, dan Tamarillo Routing; **tidak** memimpin di Chris0035
(Bekko di depan) maupun Delvix (Bekko lalu Julia di depan). Ini menegaskan
bahwa keunggulan arm 2 tidak universal. Tabel lengkap micro/macro/CI per
dataset ada di `model_summary.csv`.

### Sensitivitas robustness (non-konfirmatori)

Sumber: `results-summary/v3-fresh-compare/stats/robustness/summary.md` dan
`robustness_summary.json`. Semua angka di bawah adalah sensitivitas; **uji
utama tetap McNemar baris-level** (BH 35/41/23, Holm 32/30/18 seperti di atas).

#### Cluster-robust sign-flip permutation

| Baseline | BH baris (sig +/−) | BH cluster (sig +/−) | Holm cluster (+/−) | Sel k<n |
|---|---:|---:|---:|---:|
| laya-zs | 35 (30+/5−) | **37 (32+/5−)** | 28 (24+/4−) | 17 |
| julia-zs | 41 (31+/10−) | **40 (30+/10−)** | 28 (23+/5−) | 17 |
| bekko-zs | 23 (17+/6−) | **23 (17+/6−)** | 15 (11+/4−) | 17 |

Catatan: ± adalah jumlah sel signifikan dengan delta positif/negatif; BH/Holm
di dalam keluarga 66 sel per baseline. Untuk `bekko-zs` hasil cluster identik
dengan baris-level. Untuk `laya-zs`, jumlah sel BH-signifikan naik dari 35 ke
37 (30+/5− → 32+/5−, net dua sel positif) pada sensitivitas cluster; arah
kesimpulan tidak berubah. Untuk `julia-zs`, koreksi `k = n` menjadi McNemar
eksak (49 sel per baseline; 17 sel sisanya `k < n` exact/20k MC) menaikkan BH
cluster 39 → **40** (sel `delvix_cyber/track2/recommended_action`, Δ −5,67 pp,
q_BH 0,0495) dan menurunkan Holm cluster 29 → **28** (sel
`delvix_cyber/track3/business_impact`, Δ +13,33 pp, q_Holm 0,0587 tidak lagi
< 0,05); `laya-zs` dan `bekko-zs` tidak berubah karena koreksi ini (lihat
amendemen implementasi docs/06 §2.1).
**Diskrepansi kunci:** sel `tamarillo_refusal / phi4_disclaimer_stress /
refusal` memakai fallback `meta.topic` (30 klaster: `18×6` (18 klaster × 6
baris), `12×12` (12 klaster × 12 baris)) karena
`meta.pair_id` null 252/252; hasilnya kondisional pada fallback ini.

#### Sensitivitas truncation — complete-case

| Baseline | BH asli | Tetap sig (dari asli) | Hilang sig | Baru sig | Perubahan arah (semua/asli sig) | Regresi asli tetap sig |
|---|---:|---|---:|---:|---:|---:|
| laya-zs | 35 | **34** (29+/5−) | 1 | 1 | 0 / 0 | 5/5 |
| julia-zs | 41 | **38** (29+/9−) | 3 | 1 | 0 / 0 | 9/10 |
| bekko-zs | 23 | **22** (16+/6−) | 1 | 4 | 3 / 0 | 6/6 |

Catatan: kolom "Perubahan arah" menghitung perubahan arah delta termasuk dari
0,00 ke negatif (mis. `bekko-zs` `track3/soar_playbook` 0,00 → −0,69), bukan
hanya flip tanda literal +↔−.

Detail loss/sign change (delta asli → complete-case, `n` complete-case):
- `laya-zs` hilang: Delvix `track4/primary_category` +19,58 → NA (n = 0).
- `julia-zs` hilang: Delvix `track2/recommended_action` −5,67 → −6,67
  (n = 90); `track4/primary_category` +38,33 → NA (n = 0);
  `track4/recommended_action` +10,83 → NA (n = 0).
- `bekko-zs` hilang: Delvix `track4/primary_category` +13,33 → NA (n = 0).
  Perubahan arah (semua `bekko-zs`, bukan asli-sig): `track3/soar_playbook`
  0,00 → −0,69 (n = 290); `track4/severity` +1,67 → −1,29 (n = 233);
  `track4/verdict` −3,33 → +100,00 (n = 80, sangat kecil).

Complete-case `n = 0` (6 sel×baseline, semua dari Delvix `track4`): Delvix
`track4/primary_category` dan `track4/recommended_action`, masing-masing vs
`laya-zs`, `julia-zs`, `bekko-zs` (n asli 240; pada subset non-truncated tidak
ada baris tersisa).

Pemeriksaan regresi Delvix `recommended_action` vs `laya-zs` (baris-level):

| Split | n asli | Δ asli (q_BH) | n complete-case | Δ complete-case (q_BH) | Sign change |
|---|---:|---|---:|---|---|
| track1 | 1683 | −26,26 pp (5,24e−59) | 497 | **−27,97 pp (1,37e−19)** | tidak |
| track2 | 300 | −25,33 pp (4,81e−10) | 90 | **−21,11 pp (0,00839)** | tidak |
| track4 | 240 | −2,92 pp (0,629) | 0 | NA (q = 1) | tidak |

Korelasi Spearman lintas 66 sel (`x = trunc_rate_arm2 − trunc_rate_baseline`,
`y = delta_pp` baris-level):

| Baseline | ρ | p | n |
|---|---:|---:|---:|
| laya-zs | −0,1325 | 0,289 | 66 |
| julia-zs | −0,2642 | 0,03209 | 66 |
| bekko-zs | 0,0673 | 0,5913 | 66 |

Truncation tidak menjelaskan regresi utama (Delvix `recommended_action` tetap
turun pada complete-case; korelasi hanya modest vs `julia-zs`).

Tabulasi silang truncation (total baris berlabel 29.194, semua 66 sel):

| Baseline | neither | arm2_only | base_only | both | total |
|---|---:|---:|---:|---:|---:|
| laya-zs | 24.884 | 669 | 155 | 3.486 | 29.194 |
| julia-zs | 24.916 | 1.537 | 123 | 2.618 | 29.194 |
| bekko-zs | 25.039 | 4.111 | 0 | 44 | 29.194 |

Inventaris truncation semua baris (29.284): arm2-transfer **4.155** (14,19%;
4.155 berlabel, 14,23%), `laya-zs` **3.641** (12,43%; 12,47%), `julia-zs`
**2.741** (9,36%; 9,39%), `bekko-zs` **44** (0,15%; 0,15%). Perhatikan
`bekko-zs` hampir tanpa truncation, sehingga strata truncation tidak simetris
antar-model.

#### Kalibrasi dan selective risk per sel

Median per model (66 sel, baris berlabel):

| Model | Median ECE 15-bin | Median Brier | Median AURC | Median mean conf |
|---|---:|---:|---:|---:|
| arm2-transfer | 0,2257 | 0,5555 | 0,2651 | 0,7515 |
| laya-zs | 0,3174 | 0,7323 | 0,4760 | 0,8003 |
| julia-zs | 0,4558 | 0,9309 | 0,5119 | 0,8855 |
| bekko-zs | 0,1705 | 0,6191 | 0,3481 | 0,6623 |

Per-cell W/T/L arm 2 vs baseline (lower is better; 66 sel; format
menang/seri/kalah):

| Metrik | vs laya-zs | vs julia-zs | vs bekko-zs |
|---|---|---|---:|
| ECE 15-bin | 48/0/18 | 58/0/8 | **28/0/38** |
| Brier | 53/0/13 | 58/0/8 | **34/0/32** |
| AURC | 51/2/13 | 54/0/12 | 40/2/24 |
| risk@0.5 | 47/5/14 | 50/2/14 | 37/7/22 |
| risk@0.7 | 45/3/18 | 47/3/16 | 38/6/22 |
| risk@0.8 | 46/4/16 | 49/0/17 | 39/6/21 |
| risk@0.9 | 47/3/16 | 46/0/20 | 39/7/20 |
| risk@1.0 | 47/3/16 | 47/0/19 | 37/7/22 |

Catatan: `bekko-zs` memiliki median ECE/Brier/AURC lebih rendah (lebih baik)
daripada arm 2, dan arm 2 kalah pada mayoritas sel ECE/Brier vs `bekko-zs`.
Semua metrik ini deskriptif per sel; tidak ada klaim pooled maupun fitting
suhu.

#### Diagnosis regresi (eksploratif, bukan konfirmatori)

Sumber: `.slim/deepwork/sota-hardening/regression-exploration.md` (read-only).
Ringkasan di bawah **eksploratif** untuk hipotesis; bukan uji konfirmatori dan
tidak menyimpulkan kausalitas. Semua angka pada subset baris yang sama dengan
sel yang dirujuk.

- **Delvix `recommended_action` — collapse opsi tunggal.** Arm 2 memprediksi
  `contain_identity_pending_approval` pada `1.666/1.683` baris track1 dan
  `300/300` track2 (base rate 161/1.683 dan 36/300); akurasi ≈ prior opsi
  (0,099/0,120), wrong-confidence ≈ 0,80/0,82. Collapse tetap ada pada baris
  non-truncated arm 2 (`497/497` track1, `90/90` track2), sehingga truncation
  bukan penjelasan cukup. Hipotesis: tarikan leksikal kata "containment",
  bias posisi indeks-1, dan head overconfident pada skema 6-opsi. Perlu uji
  permutasi urutan opsi / ablation teks (belum dilakukan).
- **Delvix `has_prompt_injection` — collapse mayoritas-false baseline vs bias
  threshold arm 2.** Track1/2 (`10,8%`/`13,3%` true): `julia-zs`/`bekko-zs`
  memprediksi false pada hampir semua baris (TPR track1 `5/182` dan `4/182`;
  track2 `0/40` dan `1/40`) sehingga akurasi ~87–89% mengikuti mayoritas
  false. Arm 2 recall tinggi (`176/182 = 96,7%` track1; `40/40` track2) tetapi
  over-predict true (TNR 22,3%/16,5%); AUC arm 2 `.829` (track1), `.868`
  (track2), `.871` (track4). Sweep threshold oracle post-hoc pada label test
  (diagnostik eksploratif, **bukan** threshold yang di-fit/di-deploy, tanpa
  validasi) memberi akurasi ≈ 0,901@0,912 (track1) dan 0,893@0,865 (track2);
  angka ini tidak boleh dibaca sebagai hasil terdeploy atau izin tuning
  threshold di test. Pada track4 (mayoritas true) arm 2 menang (+8,8/+37,1/
  +40,4 pp vs ketiga baseline). Regresi track1/2 sebagian besar konsisten
  dengan base-rate + threshold, bukan sinyal yang hilang; tetap perlu uji
  prevalence-matched/threshold pada split terpisah.
- **Delvix `needs_human_approval` — collapse mayoritas berlawanan.** Arm 2
  false ~98% (`1.656/1.683`, `294/300`), `laya-zs` true ~98% (`1.643/1.683`,
  `295/300`). Akurasi mengikuti prior (arm 2 0,452/0,423; laya 0,567/0,593);
  balanced accuracy ~0,51–0,57 untuk semua model; AUC arm 2 ~0,627/0,626.
  Selisih akurasi ≠ skill (balanced ~chance).
- **Delvix `track3/soar_playbook` — confusion opsi berdekatan.** Arm 2 top-1
  0,143 (43/300), sama dengan bekko, di bawah laya 0,267/julia 0,320, tetapi
  **top-2 0,670** tertinggi (laya 0,520/julia 0,467/bekko 0,627). Confusion
  utama `page_ir→block` 94 dan `dismiss→queue` 66; truncation kecil (arm 2
  10/300).
- **Delvix `verdict` track1/2 — preferensi kelas modal.** Arm 2 condong
  `false_pos`/`benign`, baseline condong `malicious`; track1 akurasi 0,431 vs
  bekko 0,543, tetapi balanced accuracy ~0,487 arm 2 vs 0,485 bekko (julia
  0,333; laya 0,305). Track2 serupa (balanced 0,504 vs 0,484).
- **Chris T5/T3.** T5: arm 2 hampir tidak pernah memprediksi `approve`
  (2/355 baris lintas empat sel T5; recall `1/117` gold-approve); akurasi
  d2_dev 0,125 vs julia 0,446/bekko 0,357. T3: polaritas default-false (arm 2
  true 1/88 d1_heldout; gold true 58/88); pola sama dengan
  `needs_human_approval`. Hipotesis termasuk bias aman/transfer dan kemungkinan
  kebisingan label; perlu audit buta label gold-approve (belum dilakukan).
- **Truncation/confidence associations (66 sel, deskriptif).** Selain Spearman
  truncation di atas, `Δacc` vs `Δmean_confidence` lintas 66 sel
  (`spearman_delta_pp_vs_delta_mean_confidence` di `robustness_summary.json`;
  eksploratif): laya ρ = −0,0253 (p = 0,8403); julia ρ = 0,3139 (p = 0,0103);
  bekko ρ = 0,0940 (p = 0,4530). Asosiasi tidak konsisten lintas baseline dan
  bukan kausal.

Semua klaim di atas **tidak** boleh dibaca sebagai bukti kausal atau sebagai
dasar threshold/kalibrasi baru. Threshold/calibration fitting pada split test
dilarang oleh protokol (docs/06 §1) sebagai klaim terpasang/terdeploy; sweep
threshold oracle pada label test hanya diagnostik post-hoc, bukan threshold
yang di-fit/di-deploy dan tanpa validasi.

### Gambar

1. **Pareto parameter & waktu vs akurasi** — `figures/pareto_params_accuracy.png`
   ([PDF](figures/pareto_params_accuracy.pdf)).
   Panel A (parameter vs akurasi mikro keseluruhan): frontier non-dominated =
   arm2-transfer dan bekko-zs; arm2 akurasi tertinggi (0,5029) pada 143,72 juta
   parameter, bekko 68 juta parameter pada 0,4608. Panel B (waktu loop
   evaluasi maks. per rank vs akurasi): hanya arm2-transfer non-dominated
   (196,7 detik, akurasi 0,5029); ini bukan benchmark latensi terkontrol.
   Batang galat = CI 95% cluster-bootstrap per sel. Judul/catatan menegaskan
   ringkasan deskriptif, larangan klaim pooled, transfer-vs-zero-shot, dan
   waktu termasuk preprocessing.

   ![Pareto parameter dan waktu vs akurasi](figures/pareto_params_accuracy.png)

2. **Pareto per dataset (2×3 facet)** — `figures/pareto_per_dataset.png`
   ([PDF](figures/pareto_per_dataset.pdf)).
   Tiap facet memakai akurasi mikro dalam dataset sendiri dengan frontier
   Pareto di dalam facet: Chris0035 → bekko; Delvix → bekko; DecisionGator,
   LiveQA, Tamarillo Refusal, Tamarillo Routing → arm2 dan bekko. Ini lebih
   sesuai protokol tanpa pooling.

   ![Pareto per dataset](figures/pareto_per_dataset.png)

3. **Heatmap delta akurasi per sel** — 66 sel × 3 baseline
   (`vs laya-zs`, `vs julia-zs`, `vs bekko-zs`), nilai = Δ akurasi (pp) arm 2 −
   baseline, skala divergen simetris berpusat 0 (merah = arm 2 lebih akurat;
   biru = baseline lebih akurat), anotasi 1 desimal + `*`/`**`; baris
   dikelompokkan per dataset dengan garis pemisah.
   `figures/heatmap_delta_accuracy.png`
   ([PDF](figures/heatmap_delta_accuracy.pdf)).

   ![Heatmap delta akurasi per sel](figures/heatmap_delta_accuracy.png)

4. **Heatmap akurasi absolut per sel** — 66 sel × 4 model, skala sekuensial,
   anotasi 3 desimal, tebal + `†` = model terbaik per sel (seri ditandai
   semua; `†` bukan penanda signifikansi). `figures/heatmap_model_accuracy.png`
   ([PDF](figures/heatmap_model_accuracy.pdf)).

   ![Heatmap akurasi absolut per sel](figures/heatmap_model_accuracy.png)

## Batasan klaim dan langkah lanjut

- **Belum ada baseline donor Laya di DecisionBank.** Tanpa itu, klaim
  "lebih akurat daripada Laya" pada domain DecisionBank belum dapat dibuat.
  Yang didukung data saat ini hanya perbandingan per sel di arena fresh.
- **FT target (`RUN_FT`) belum dijalankan.** Tidak ada klaim adaptasi
  per-dataset; 12 run FT masih terkunci di protokol.
- **Confound transfer vs zero-shot.** `arm2-transfer` sudah di-FT pada
  DecisionBank, sedangkan `laya-zs`, `julia-zs`, `bekko-zs` benar-benar
  zero-shot. Perbandingan ini mengukur posisi praktis model, bukan isolasi
  kualitas arsitektur.
- **Baris berklaster.** Baris dalam satu sel berbagi pertanyaan/varian state;
  McNemar mengasumsikan independensi baris sehingga p-value bisa
  anti-konservatif. Sensitivitas cluster-robust (sign-flip permutation +
  cluster bootstrap) sudah dijalankan (docs/06 §2.1) dan tidak mengubah arah
  kesimpulan, tetapi hasilnya **kondisional pada kunci klaster**. Khususnya,
  sel `tamarillo_refusal / phi4_disclaimer_stress / refusal` memakai fallback
  `meta.topic` (30 klaster: `18×6` (18 klaster × 6 baris), `12×12` (12 klaster
  × 12 baris)) karena `meta.pair_id` null 252/252;
  hasil sel ini perlu dibaca dengan caveat fallback tersebut. Unit yang lebih
  aman tetap sel/klaster, dan jumlah sel hanya 66 serta tidak acak.
- **Complete-case bisa kosong.** Sensitivitas truncation complete-case
  menghasilkan **6 sel×baseline dengan n = 0** (semuanya Delvix `track4`
  `primary_category`/`recommended_action`), sehingga sel-sel tersebut tidak
  dapat diuji pada subset non-truncated. Sel complete-case kecil (mis.
  Delvix `track4/verdict` n = 80 dengan perubahan tanda −3,33 → +100,00)
  harus dibaca bersama `n`-nya, bukan sebagai klaim baru.
- **Uji berganda post-hoc.** BH/Holm dihitung atas 66 sel per baseline dan
  bersifat post-hoc; sel signifikan harus dibaca bersama ukuran efek, CI, dan
  arah regresi, bukan sekadar bintang. Beberapa sel signifikan BH tidak lolos
  Holm (lebih ketat); laporkan keduanya. BH/Holm adalah koreksi dalam keluarga
  66 sel per baseline, **bukan** lintas dataset.
- **Kalibrasi deskriptif per sel.** ECE/Brier/AURC/risk@coverage dihitung
  per sel dari probabilitas raw dengan definisi tetap (ECE 15-bin semantik
  `laya.common.ece_score`; Brier target distribusi label; AURC trapezoidal);
  tidak ada pooling lintas sel dan tidak ada temperature/threshold fitting
  terpasang/terdeploy (sweep threshold oracle tetap diagnostik post-hoc).
  Selisih kecil antarmetrik dapat berasal dari pembulatan 6 desimal metrik
  committed, bukan perbedaan metodologi.
- **Dataset bukan sampel acak.** Enam dataset dipilih berdasarkan ketersediaan;
  generalisasi ke dataset lain tidak dijamin. Wilcoxon tingkat sel hanya
  sekunder/deskriptif.
- **Waktu dan memori bukan benchmark.** Waktu = satu run 2×T4 termasuk
  preprocessing; memori = peak allocated per rank; tidak mengontrol caching,
  panjang truncation, atau optimasi implementasi.
- **Tanpa pooling.** Ringkasan overall/Pareto hanya deskriptif; protokol
  melarang klaim pooled lintas dataset. Bukti utama adalah per sel dan per
  dataset.
- **Diagnosis regresi masih eksploratif.** Mekanisme yang diuraikan
  (collapse opsi, bias threshold, preferensi kelas modal, dll.) adalah
  hipotesis dari data yang sama, bukan hasil uji konfirmatori; tidak ada klaim
  kausal dan tidak ada threshold/kalibrasi terpasang yang di-fit ke test;
  sweep threshold oracle adalah diagnostik post-hoc semata.

Langkah lanjut: (1) jalankan baseline Laya donor di DecisionBank English
dengan split sama (run A1/A2, docs/06 §4) — klaim "lebih akurat daripada Laya"
tetap **belum sah** sampai A2 selesai; (2) jalankan `RUN_FT` sebagai kernel
terpisah dan laporkan per sel (docs/06 §5); (3) tindak lanjuti hipotesis
regresi secara pre-registered pada split terpisah: audit threshold/balanced
accuracy `has_prompt_injection`/`needs_human_approval`, permutasi urutan opsi
`recommended_action`/`soar_playbook`/T5, audit label gold-approve Chris T5,
ablation prompt/instruksi (docs/06 §2.4); (4) sensitivitas cluster-robust
sudah dilakukan untuk data v3; ekstensi ke bootstrap klaster pertanyaan/state
pada dataset baru tetap perlu dirancang sebelum klaim baru.

## Reproduksi

Jalankan dari root repo:

```bash
python3 scripts/stat_fresh_compare.py
```

Default CLI: `--pred-dir /tmp/opencode/kernel-out2/results`,
`--zip /tmp/opencode/kernel-out2/next-laya-fresh-results.zip`,
`--metrics-dir results-summary/v3-fresh-compare`,
`--rank-info-dir results-summary/v3-fresh-compare`,
`--out-dir results-summary/v3-fresh-compare/stats`,
`--fig-dir docs/figures`, `--bootstrap 4000`, `--seed 20261228`.
Script deterministik (dua kali run menghasilkan CSV/JSON/PNG/PDF identik byte);
gagal-loud bila validasi data tidak cocok.

Keluaran:

- `results-summary/v3-fresh-compare/stats/cell_tests.csv` — 198 baris
  (66 sel × 3 baseline) berisi hitungan bersama, McNemar p, q_BH, p_Holm, CI,
  delta, dan flag signifikansi.
- `results-summary/v3-fresh-compare/stats/model_summary.csv` — 4 model ×
  (overall + 6 dataset): n, micro/macro, CI cluster-bootstrap, parameter,
  waktu, memori.
- `results-summary/v3-fresh-compare/stats/summary.json` — provenance, validasi,
  metode, agregat per baseline, ringkasan model, uji global, caveat.
- `docs/figures/pareto_params_accuracy.{png,pdf}`,
  `docs/figures/pareto_per_dataset.{png,pdf}`,
  `docs/figures/heatmap_delta_accuracy.{png,pdf}`,
  `docs/figures/heatmap_model_accuracy.{png,pdf}`.

Sensitivitas robustness (docs/06 §2.1–2.3) dijalankan dari root repo dengan:

```bash
python3 scripts/stat_robustness.py
```

Script deterministik (seed `20261228`, 20.000 permutasi, 4.000 bootstrap),
gagal-loud bila validasi baris/sel/akurasi/joint-count/bh tidak cocok. Enam
keluaran di `results-summary/v3-fresh-compare/stats/robustness/`:

- `cluster_tests.csv` — 198 baris (66 sel × 3 baseline): p sign-flip cluster
  (`p_method`: McNemar eksak dua sisi untuk `k = n`; untuk `k < n`: exact
  enum `2^k` bila `k ≤ 16`, 20k MC bila `k > 16`), q_BH, p_Holm, CI cluster
  bootstrap, jumlah klaster `k`, `n`.
- `truncation_complete_case.csv` — 198 baris: `n` complete-case, akurasi/delta,
  McNemar eksak, q_BH, flag signifikansi dan perubahan tanda.
- `truncation_crosstab.csv` — strata `neither`/`arm2_only`/`base_only`/`both`
  per sel × baseline.
- `calibration_cells.csv` — 264 baris (66 sel × 4 model): ECE 15-bin, Brier,
  AURC, mean confidence, risk@coverage 0.5/0.7/0.8/0.9/1.0.
- `summary.md` — ringkasan tabel sensitivitas + caveat.
- `robustness_summary.json` — provenance, validasi, metode, agregat
  (termasuk `spearman_delta_pp_vs_delta_mean_confidence`), determinisme (hash
  artefak), caveat.

### Artefak model

Bobot arm 2 yang di-FT (arm2-transfer) kini tersedia publik di
https://huggingface.co/keinan21/next-laya. Repo tersebut **publik** dan model
card mencantumkan peringatan lisensi campuran/belum terselesaikan (termasuk
keterbatasan data latih DecisionBank; tanpa izin komersial/redistribusi yang
jelas) — lihat docs/06 §7 untuk risiko lisensi. Setelah verifikasi checksum
LFS SHA-256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`
(287.471.824 byte), salinan lokal `model.safetensors` dihapus.

## Addendum Phase 2 (2026-12-29)

Ditambahkan tanpa mengubah badan analisis v3 di atas.

- **Statistik Phase 2 selesai:** `results-summary/v4-fresh-ft/stats/` (RUN_FT
  v3, 27 uji primer dalam 9 famili terkunci, tanpa pooling) dan
  `results-summary/v4-laya-donor-decisionbank/stats/` (endpoint primer A2 vs
  arm2-FT + slice + sensitivitas). Ringkasan lintas eksperimen:
  `docs/07-phase2-results.md`.
- **Koreksi label-order A1/A2 (2026-12-29, erratum `docs/06` §14).** Setelah
  rekomputasi deterministik CPU (tanpa run GPU ulang), endpoint primer test
  n=21.399: `arm2-FT − Laya-FT` = **−3,79 pp** (CI95 [−4,33, −3,27], exact
  McNemar p=2,85e−45) — Laya-FT/A2 signifikan lebih akurat daripada arm2-FT
  secara keseluruhan test. arm2-FT unggul pada `score` (+3,11), `imdb` (+2,05),
  `j11_llm_router` (+2,52), `prosocial_safety` (+3,68); Laya-FT unggul pada
  `choice` (−3,87), `noul` (−10,06), `boolq` (−28,46), `helpsteer3_pref`
  (−4,44), `mnli` (−21,97); `rules_boolean` ns; replikasi dev tidak tersedia.
- **Batasan:** pernyataan "FT target belum dijalankan" dan "baseline Laya donor
  belum ada" di atas adalah status historis saat analisis v3 ditulis; kini
  keduanya selesai (lihat `docs/07`). Confound transfer-vs-zero-shot, klaster,
  dan larangan pooling tetap berlaku.
- **Reproduksi:** default `--pred-dir`/`--zip` (`/tmp/opencode/...`) adalah
  path lokal eksternal, tidak ada di repo; gunakan `--help` dan arahkan ke
  hasil kernel yang diunduh. Lihat README bagian Reproduksi.
- **Lisensi:** lihat [`NOTICE.md`](../NOTICE.md) dan `docs/06` §7; DecisionBank
  "Do not use this data commercially", bobot turunan belum ada clearance,
  publik HF atas arahan pengguna.
