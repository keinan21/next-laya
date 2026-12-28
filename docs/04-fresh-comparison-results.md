# Next-Laya — Hasil perbandingan fresh zero-shot/transfer (kernel v2)

Proyek mandiri **Next-Laya**. Protokol: [`docs/03`](03-fresh-comparison-protocol.md)
(terkunci sebelum run). Laporan ini melaporkan **hanya** run yang benar-benar
selesai; cell yang belum dijalankan (FT target) ditulis apa adanya.

## Artefak dan bukti run

- Kernel: `muhammadyusufsintara/next-laya-fresh-compare-zs` **versi 2 COMPLETE**
  (dataset privat `next-laya-fresh-compare-v3`, `--dir-mode tar`).
- Kernel v1 **ERROR sebelum model apa pun dimuat** (notebook mencari folder
  `manifests/`, padahal dataset v2 berisi `manifests.zip`); tidak menghasilkan
  metrik apa pun. Perbaikan + bukti di commit `7aec7ea`.
- Ringkasan committed: `results-summary/v3-fresh-compare/`
  (`zs-*-metrics.csv` ×4, `zs-*-rank_info_rank*.json` ×8, `manifest.json`,
  `kernel.log`). Zip hasil kernel (`next-laya-fresh-results.zip`) lokal di
  `/tmp/opencode/kernel-out2/`.
- **Audit independen:** `fresh_compare.py merge` dijalankan ulang lokal dari
  file prediksi terunduh mereproduksi seluruh `metrics.csv` keempat model
  persis (0 selisih termasuk suhu terpasang arm 2 sekunder). Metrik di bawah
  adalah probabilitas **raw**.
- Bukti 2×T4: kedelapan rank_info `Tesla T4`, `world_size=2`, device 0/1,
  peak memori > 0 (951–2120 MB); tiap rank memproses 14.648/14.636 baris
  (total 29.284 = seluruh manifest). **0 skip, 0 error** di keempat model.
- Label run: `arm2-transfer` (DecisionBank-FT, **transfer bukan zero-shot**),
  `laya-zs`, `julia-zs`, `bekko-zs` (zero-shot sejati). FT target **belum
  dijalankan** (`RUN_FT=False`).

## Bacaan per sel: siapa di depan (akurasi, 66 sel)

Tidak ada pooling lintas dataset. Hitungan "menang sel" adalah deskripsi
perbandingan berpasangan per sel yang sama, bukan klaim agregat:

| perbandingan (akurasi) | arm 2 menang | seri | arm 2 kalah |
|---|---:|---:|---:|
| arm2-transfer vs laya-zs | 47 | 3 | 16 |
| arm2-transfer vs julia-zs | 47 | 0 | 19 |
| arm2-transfer vs bekko-zs | 37 | 7 | 22 |

Model terbaik per sel (dari 66): arm2-transfer 33, bekko-zs 16, laya-zs 11,
julia-zs 6.

Per dataset, arm2 vs laya (menang-kalah-seri): DecisionGator 7-1-0,
Tamarillo routing 3-0-0, Tamarillo refusal 4-0-0, LiveQA 5-0-0,
Chris0035 14-7-3, Delvix 14-8-0. Kelemahan terkonsentrasi di Delvix dan
Chris0035 (lihat regresi).

## Regresi arm 2 di belakang Laya (wajib dibaca)

| dataset/split/task | arm2 | laya | Δ |
|---|---:|---:|---:|
| delvix track1 recommended_action | 0,0992 | 0,3619 | −26,26 pp |
| delvix track2 recommended_action | 0,1200 | 0,3733 | −25,33 pp |
| chris d1_heldout T3 | 0,3523 | 0,5455 | −19,32 pp |
| delvix track2 needs_human_approval | 0,4233 | 0,5933 | −17,00 pp |
| chris d1_dev T3 | 0,3864 | 0,5455 | −15,91 pp |
| chris d2_dev T5 | 0,1250 | 0,2500 | −12,50 pp |
| delvix track3 soar_playbook | 0,1433 | 0,2667 | −12,33 pp |
| delvix track1 needs_human_approval | 0,4522 | 0,5674 | −11,53 pp |

Kemenangan terbesar arm 2 atas Laya: delvix track3 adversarial_tampering
0,7700 vs 0,1067 (+66,33 pp), chris d1_dev T2 0,8000 vs 0,2333 (+56,67 pp),
liveqa duplicate_of 0,8050 vs 0,3300 (+47,50 pp), delvix track4 severity
0,3792 vs 0,0000 (+37,92 pp), liveqa safe 0,6350 vs 0,2850 (+35,00 pp).

## Catatan per dataset (raw; detail penuh di CSV)

- **DecisionGator** (yes_no+choices, semua split): arm2-transfer di depan
  laya-zs hampir di semua sel (7-1); bekko kompetitif di sebagian sel pilihan.
- **Tamarillo routing:** arm2 menang 3-0 atas laya (train/val/phi4_ood_test);
  loss dihitung terhadap soft target — baca dengan celah kalibrasi besar
  (ECE ±0,25–0,28 di semua model).
- **Tamarillo refusal:** arm2 menang 4-0 atas laya.
- **LiveQA:** arm2 menang 5-0 atas laya; dua sel terbesar ada di sini.
- **Chris0035:** 14-7-3 vs laya; T3 (noul) adalah sel lemah arm 2 (−19,3 pp
  heldout). T3 berlabel parsial (90 baris unlabeled dikeluarkan dari metrik,
  tercatat per sel).
- **Delvix:** 14-8-0 vs laya; `recommended_action` (choice 6 opsi) adalah
  regresi terdalam di seluruh arena; `severity` track4 laya 0,0000
  (loss 3,1258) — bukan artefak skip (0 skip), benar-benar prediksi salah semua.

## Truncation (arena 512 token, semua baris termasuk unlabeled)

| model | baris terpotong | % dari 29.284 |
|---|---:|---:|
| arm2-transfer | 4.155 | 14,19 |
| laya-zs | 3.641 | 12,43 |
| julia-zs | 2.741 | 9,36 |
| bekko-zs | 44 | 0,15 |

Bekko hampir tidak terpotong pada estimasi query/kandidatnya — keunggulan
struktural adaptive-v1, bukan skill; tetap dicatat apa adanya.

## Batasan dan yang belum dijalankan

- **FT target belum dijalankan** (12 run terkunci di docs/03; kuota terpisah).
  Tidak ada klaim apa pun tentang adaptasi per-dataset.
- Baseline donor Laya pada DecisionBank (docs/02 langkah 1) tetap belum
  dijalankan — klaim "lebih akurat daripada Laya" tetap belum sah; yang
  didukung data hanyalah perbandingan per sel di atas pada arena fresh ini.
- Suhu terpasang arm 2 hanya metrik sekunder di CSV (`transfer-secondary`);
  angka utama di laporan ini raw. Bekko memakai autocast bf16 native-nya;
  arm2/laya/julia fp16.
- Bobot arm 2 tetap lokal/gitignored; dataset Kaggle privat. Rilis HF tetap
  menunggu audit lisensi DecisionBank.

## Langkah berikutnya

1. Putuskan scope FT (per-dataset 12 run terkunci vs gabungan 4 run) lalu
   jalankan `RUN_FT` sebagai kernel terpisah; laporkan per sel termasuk gagal.
2. Baseline Laya donor di DecisionBank English (split sama) untuk klaim
   domain DecisionBank.
3. Selidiki regresi Delvix `recommended_action` dan Chris T3 sebelum klaim
   yang lebih luas.
