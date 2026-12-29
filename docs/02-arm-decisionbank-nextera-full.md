# Next-Laya arm 2 — DecisionBank English + NexteraBERTv2-base, data latih penuh (2026-12-25)

Proyek mandiri **Next-Laya**: membuat Laya yang lebih ringan dan lebih akurat.
Laporan ini tidak memakai arena atau champion Saya/judol.

## Tujuan dan posisi arm 2

- Satu variabel diubah dari arm 1: data latih **24.000 → seluruh pool train 213.777
  baris** (8,91× baris); model, optimizer, LR, seed, panjang, batch efektif, epoch,
  split dev/test, dan prosedur evaluasi tetap sama.
- Model tetap `RikkaBotan/NexteraBERTv2-base` (128,75M) + kepala Laya 2 layer =
  **143,72M** total, full fine-tune soft CE 2 epoch.
- Arm 2 adalah uji skala data internal arm 1 → arm 2. **Baseline Laya donor pada
  split yang sama belum dijalankan**, jadi belum ada klaim "lebih akurat daripada
  Laya"; klaim yang didukung data baru "lebih akurat daripada arm 1 sendiri".

## Artefak

- Notebook: `notebooks/02-decisionbank-nextera-full.ipynb`
- Kernel Kaggle: `muhammadyusufsintara/next-laya-arm2-decisionbank-nextera-full`
  (versi 2, COMPLETE; T4×2; ±14.980 dtk / ±4 jam 10 menit)
- Ringkasan committed: `results-summary/v2-decisionbank-nextera-full/`
  (`metrik.csv`, `metrik-ringkas.csv`, `perbandingan-arm1-arm2.csv`,
  `kalibrasi.json`, `manifest.json`, `train-result.json`, `training-history.json`,
  `eval-ranks_before.json`, `eval-ranks_after.json`, `eval-before.log`,
  `eval-after.log`, `train-ddp.log`, `data-audit.json`, `data-siap.csv`,
  `sampling-plan.csv`, `split-families.json`, `rl_agent_config-final.json`,
  `status-run.csv`, README)
- Artefak lokal lengkap (tidak di-commit): `results/arm2-decisionbank-nextera-full/`
  dan `results/arm2-decisionbank-nextera-hasil.zip` (255 MB; termasuk bobot final,
  `test-per-baris.csv` 21.399 baris, dan seluruh log/konfigurasi).
- Catatan historis saat run dibuat: bobot belum diunggah ke HF. Lisensi
  DecisionBank campuran termasuk unknown/non-komersial.
- **Catatan pasca-audit (2026-12-28):** bobot arm 2 sekarang diunggah **publik**
  di https://huggingface.co/keinan21/next-laya atas arahan eksplisit pengguna
  meskipun lisensi DecisionBank campuran (`license: other (mixed)`) belum
  terselesaikan; tidak ada izin komersial/redistribusi yang jelas. Model card
  mencantumkan risiko ini; lihat `docs/06` §7. Salinan lokal `model.safetensors`
  telah dihapus setelah verifikasi SHA-256
  `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`
  (287.471.824 byte).

## Protokol (identik arm 1 kecuali skala data)

- Data: `jgeuter/DecisionBank` @ `fbeee67758966fe78bfb008b28fc771924c0bc71`,
  subset `DecisionBank-260k`, English filter `language == "en"` atau
  (`language is None` dan `family != "j11_multilingual"`) = 250.797/261.561 baris.
  Enam shard train SHA256 cocok di manifest.
- Split level family unseen:
  - train 83 family = **213.777** baris: choice 137.647 / score 24.295 / noul 51.835
    (tanpa subsampling/cap);
  - dev 7 family = 15.621 baris: choice 4.764 / score 4.887 / noul 5.970;
  - test 7 family = 21.399 baris: choice 9.198 / score 5.860 / noul 6.341.
- Trimming DDP: 213.777 ganjil → 213.776 dipakai, **1 sampel ekor dibuang**;
  106.888 item/rank. 0 item skip saat konversi di ketiga split; 0 gagal/ditolak.
- Full fine-tune encoder + head, soft CE, 2 epoch, LR encoder 2,5e-5 / head 1e-4,
  cosine, min LR 1e-6, AdamW wd 0,01, grad clip 1,0, fp16 autocast, gradient
  checkpointing encoder dalam + head, `MAX_LEN=512`, `HEAD_MAX_LEN=256`, seed
  20261224, shuffle per epoch seed+epoch, tanpa LoRA/frozen encoder/augmentasi.
- DDP 2 GPU: `torchrun --standalone --nproc_per_node=2`, micro 8/GPU × world 2 ×
  accum 4 = effective batch 64, `find_unused_parameters=True`, `no_sync()` pada
  microstep non-update. Eval before/after paralel 2 GPU: sharding urut panjang
  `order[rank::2]`, merge balik per indeks asli, batch/GPU 16, AMP.
- Anggaran: 106.888 item/rank = **13.361 step/rank/epoch**; 3.341 update/epoch
  (6.682 total). Catatan ekor: 3.340 jendela/epoch penuh 64 sampel; update terakhir
  tiap epoch adalah jendela parsial 1 microstep = 16 sampel global karena 213.776
  tidak habis dibagi 64. Batch efektif nominal tetap 64; tidak ada perubahan resep.

## Bukti 2×T4 benar-benar dipakai

- Guard parent + script: butuh `torch.cuda.device_count() >= 2`, `world_size == 2`,
  `local_rank == rank`, `current_device == local_rank`; gagal = `RuntimeError`.
- Training: rank 0 `cuda:0` Tesla T4, rank 1 `cuda:1` Tesla T4; kedua rank punya
  peak memory > 0:
  - rank 0: `peak_allocated_mb=4383,9`, `peak_reserved_mb=4624,2`;
  - rank 1: `peak_allocated_mb=4385,1`, `peak_reserved_mb=4630,5`;
  - total memori per GPU 15.636 MB; `ddp_world_size=2`; smoke fwd+bwd DDP lolos di
    kedua rank (`loss=1,1276`, grad norm encoder 0,2349, 253 grad encoder, 31 grad
    head).
- Eval before dan after: rank 0 `cuda:0`, rank 1 `cuda:1`; jumlah record diproses
  per rank dan di-assert parent:
  - dev `[7811, 7810]` (total 15.621), test `[10700, 10699]` (total 21.399),
    sama untuk before dan after; kedua count > 0.
- Bukti tersimpan: `out/train-result.json` (`rank_devices`),
  `out/eval-ranks_before.json`, `out/eval-ranks_after.json`, manifest `gates`.
- Gate save/reload: `reload_max_diff=9,49204e-06`, `reload_ok=true`, tokenizer
  special sama, 143.719.641 parameter (encoder 128.750.294 + head 14.969.347).

## Kegagalan dan peringatan

- Percobaan kernel versi 1 **ERROR sebelum training** saat eval-before: di fungsi
  eval, variabel loop `_sp` menimpa alias `subprocess as _sp`, memicu
  `UnboundLocalError` lokal. Data penuh, split, gate save/reload, dan deteksi 2 GPU
  sudah lolos; tidak ada training/hasil dari percobaan 1. Perbaikan: rename variabel
  loop menjadi `_split_name` (commit `5909cda`); versi 2 COMPLETE.
- 0 skip konversi item, 0 gagal/ditolak, 0 loss non-finite. Satu-satunya sampel tidak
  terpakai adalah 1 ekor DDP di atas.
- Warning non-fatal: urutan `scheduler.step()`/`optimizer.step()` PyTorch (muncul
  juga di arm 1; kode dan resep sama, tidak menggagalkan run), peringatan NCCL
  `barrier()` dan HF unauthenticated (sama seperti arm 1).

## Metrik overall (dev & test, family unseen)

| split | tahap | n | loss | akurasi | mean conf | ECE | Brier | Brier top1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | before (head acak) | 15.621 | 1,1040 | 0,3625 | 0,3701 | 0,0261 | 0,5145 | 0,2072 |
| dev | after raw | 15.621 | 0,8310 | 0,6374 | 0,7208 | 0,0835 | 0,3417 | 0,1729 |
| dev | after calibrated | 15.621 | 0,7877 | 0,6374 | 0,6443 | **0,0321** | **0,3247** | **0,1638** |
| test | before (head acak) | 21.399 | 1,1589 | 0,3399 | 0,3544 | 0,0254 | 0,5585 | 0,2049 |
| test | after raw | 21.399 | 0,5659 | **0,7646** | 0,8043 | 0,0397 | 0,2217 | 0,1194 |
| test | after calibrated | 21.399 | **0,5596** | **0,7646** | 0,7347 | 0,0399 | **0,2152** | **0,1171** |

Sebelum (encoder pretrained + kepala acak) identik dengan arm 1 di seluruh 216 baris
metrik (dev/test, qtype, family, part). Angka before rendah ECE karena distribusi
dekat uniform, bukan skill kalibrasi.

## Perbandingan langsung arm 1 → arm 2 (setelah training)

| split | kalibrasi | metrik | arm 1 | arm 2 | delta |
|---|---|---:|---:|---:|---:|
| dev | raw | loss | 0,9152 | 0,8310 | -0,0842 |
| dev | raw | akurasi | 0,5638 | 0,6374 | **+0,0736** |
| dev | raw | ECE | 0,0708 | 0,0835 | +0,0127 (memburuk) |
| dev | raw | Brier | 0,3960 | 0,3417 | -0,0543 |
| dev | calibrated | loss | 0,8863 | 0,7877 | -0,0986 |
| dev | calibrated | akurasi | 0,5638 | 0,6374 | +0,0736 |
| dev | calibrated | ECE | 0,0386 | 0,0321 | -0,0065 |
| dev | calibrated | Brier | 0,3852 | 0,3247 | -0,0605 |
| test | raw | loss | 0,7322 | 0,5659 | -0,1663 |
| test | raw | akurasi | 0,6662 | 0,7646 | **+0,0984** |
| test | raw | ECE | 0,0450 | 0,0397 | -0,0053 |
| test | raw | Brier | 0,3235 | 0,2217 | -0,1018 |
| test | calibrated | loss | 0,7405 | 0,5596 | -0,1809 |
| test | calibrated | akurasi | 0,6662 | 0,7646 | +0,0984 |
| test | calibrated | ECE | 0,0579 | 0,0399 | -0,0180 |
| test | calibrated | Brier | 0,3252 | 0,2152 | -0,1100 |

Semua 216 baris + delta ada di `perbandingan-arm1-arm2.csv`.

Transisi per baris test terhadap arm 1 (raw, argmax tidak berubah oleh suhu):
arm 1 benar 14.255 → arm 2 benar 16.362; **+3.409 salah→benar, −1.302 benar→salah,
net +2.107 item benar**. Per family net: rules_boolean +1.014, j11_llm_router +653,
mnli +323, boolq +170, imdb +36, prosocial_safety -7, helpsteer3_pref -82.

## Per qtype (setelah training)

| split | qtype | n | arm 1 raw acc | arm 2 raw acc | arm 2 raw loss | arm 2 raw ECE | arm 2 raw Brier | arm 2 cal ECE | arm 2 cal Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | choice | 4.764 | 0,7076 | 0,7777 | 0,5630 | 0,0849 | 0,2705 | 0,0348 | 0,2530 |
| dev | score | 4.887 | 0,3849 | 0,4316 | 1,3486 | 0,1216 | 0,3844 | 0,0817 | 0,3643 |
| dev | noul | 5.970 | 0,5955 | 0,6940 | 0,6210 | 0,0551 | 0,3637 | 0,0197 | 0,3495 |
| test | choice | 9.198 | 0,7158 | 0,8503 | 0,3651 | 0,0408 | 0,1675 | 0,0337 | 0,1640 |
| test | score | 5.860 | 0,5852 | 0,6210 | 0,9537 | 0,0524 | 0,2620 | 0,0704 | 0,2573 |
| test | noul | 6.341 | 0,6690 | 0,7731 | 0,4988 | 0,0362 | 0,2631 | 0,0383 | 0,2506 |

Akurasi naik di semua qtype dev/test. `score` tetap tipe terlemah (test 0,6210;
dev 0,4316) dan ECE test-nya justru naik setelah kalibrasi (0,0524 → 0,0704).

## Per family unseen (setelah training, raw)

| split | family | n | arm 1 raw acc | arm 2 raw acc | Δacc pp | arm 2 raw loss | arm 2 raw ECE | arm 2 raw Brier | arm 2 cal ECE | arm 2 cal Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | commands | 2.094 | 0,5091 | 0,4575 | **-5,16** | 1,0627 | 0,2632 | 0,5931 | 0,1784 | 0,5139 |
| dev | helpsteer2 | 2.094 | 0,4389 | 0,4537 | +1,48 | 1,4088 | 0,1360 | 0,4194 | 0,0631 | 0,3813 |
| dev | j11_fairness | 3.474 | 0,7594 | 0,8535 | +9,41 | 0,4169 | 0,0355 | 0,2103 | 0,0640 | 0,2089 |
| dev | qnli | 2.094 | 0,5258 | 0,7736 | +24,78 | 0,4902 | 0,0505 | 0,2787 | 0,1169 | 0,3087 |
| dev | rte | 1.677 | 0,5569 | 0,6768 | +11,99 | 0,6403 | 0,0463 | 0,3866 | 0,0506 | 0,3814 |
| dev | sst2 | 2.094 | 0,8577 | 0,9016 | +4,39 | 0,2456 | 0,0307 | 0,1119 | 0,0257 | 0,1096 |
| dev | stsb | 2.094 | 0,1686 | 0,2106 | +4,20 | 1,7873 | 0,1519 | 0,4879 | 0,0839 | 0,4567 |
| test | boolq | 2.094 | 0,5086 | 0,5898 | +8,12 | 0,7654 | 0,1036 | 0,4859 | 0,0629 | 0,4573 |
| test | helpsteer3_pref | 2.094 | 0,4537 | 0,4145 | **-3,92** | 1,3751 | 0,0415 | 0,3754 | 0,0387 | 0,3685 |
| test | imdb | 2.094 | 0,9021 | 0,9193 | +1,72 | 0,1808 | 0,0293 | 0,0830 | 0,0248 | 0,0838 |
| test | j11_llm_router | 8.835 | 0,8423 | 0,9162 | +7,39 | 0,2730 | 0,0104 | 0,1263 | 0,0739 | 0,1325 |
| test | mnli | 2.094 | 0,4475 | 0,6017 | +15,42 | 0,9040 | 0,1152 | 0,4011 | 0,0420 | 0,3815 |
| test | prosocial_safety | 2.094 | 0,4327 | 0,4293 | **-0,34** | 1,3772 | 0,1216 | 0,3747 | 0,0720 | 0,3337 |
| test | rules_boolean | 2.094 | 0,5091 | 0,9933 | +48,42 | 0,0284 | 0,0047 | 0,0124 | 0,0252 | 0,0153 |

Per part (raw):

| split | part | n | arm 1 raw acc | arm 2 raw acc | Δacc pp | arm 2 raw loss | arm 2 raw ECE | arm 2 raw Brier | arm 2 cal ECE | arm 2 cal Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | decider | 10.053 | 0,5785 | 0,6516 | +7,31 | 0,7749 | 0,0859 | 0,3567 | 0,0213 | 0,3372 |
| dev | human_soft | 2.094 | 0,1686 | 0,2106 | +4,20 | 1,7873 | 0,1519 | 0,4879 | 0,0839 | 0,4567 |
| dev | j11_written | 3.474 | 0,7594 | 0,8535 | +9,41 | 0,4169 | 0,0355 | 0,2103 | 0,0640 | 0,2089 |
| test | decider | 12.564 | 0,5423 | 0,6580 | +11,57 | 0,7718 | 0,0606 | 0,2887 | 0,0215 | 0,2734 |
| test | j11_written | 8.835 | 0,8423 | 0,9162 | +7,39 | 0,2730 | 0,0104 | 0,1263 | 0,0739 | 0,1325 |

## Kalibrasi temperature (fit di dev, uji di test family unseen)

- Temperatur qtype `[choice, score, noul]`: before ≈ `[0,999994, 1,000006, 0,999993]`;
  after `[1,547870, 1,590514, 1,714920]`.
- Dev: ECE 0,0835 → 0,0321, Brier 0,3417 → 0,3247, loss 0,8310 → 0,7877 (membaik).
- Test: akurasi tetap 0,7646; Brier 0,2217 → 0,2152 dan Brier top1 0,1194 → 0,1171
  membaik, loss 0,5659 → 0,5596; tetapi **ECE 0,0397 → 0,0399 sedikit memburuk**.
- Transfer kalibrasi tetap tidak bersih: di test, ECE `score` 0,0524 → 0,0704,
  `noul` 0,0362 → 0,0383, family `j11_llm_router` 0,0104 → 0,0739 (Brier 0,1263 →
  0,1325), `boolq` ECE 0,1036 → 0,0629 membaik tetapi Brier 0,4859 → 0,4573.
  Kesimpulan: suhu fit dev memperbaiki Brier test secara agregat dibanding raw dan
  dibanding arm 1 calibrated, tetapi bukan jaminan ECE per family/qtype.

## Temuan negatif dan regresi (wajib dibaca)

- **Dev `commands` regresi tajam**: akurasi 0,5091 → 0,4575 (−5,16 pp), raw loss
  0,8979 → 1,0627, raw ECE 0,0883 → 0,2632, raw Brier 0,4817 → 0,5931; calibrated
  pun memburuk (ECE 0,0572 → 0,1784, Brier 0,4655 → 0,5139).
- **Test `helpsteer3_pref` turun** 0,4537 → 0,4145 (−3,92 pp; 218 naik vs 300 turun
  per baris); loss/ECE/Brier agregat tetap membaik, tetapi akurasi tidak.
- **Test `prosocial_safety` sedikit turun** 0,4327 → 0,4293 (−0,34 pp; 174 naik vs
  181 turun); Brier/loss membaik.
- **`boolq` membaik akurasi tetapi memburuk raw loss/ECE/Brier**:
  0,7027 → 0,7654 / 0,0259 → 0,1036 / 0,4627 → 0,4859; calibrated Brier sedikit
  membaik 0,4594 → 0,4573 tetapi ECE 0,0177 → 0,0629 dan loss 0,6981 → 0,7027.
- **Dev `helpsteer2`**: akurasi +1,48 pp, tetapi raw loss 1,3333 → 1,4088, ECE
  0,0897 → 0,1360, Brier 0,3983 → 0,4194; calibrated Brier 0,3789 → 0,3813.
- **Dev overall raw ECE memburuk** 0,0708 → 0,0835 (conf 0,6344 → 0,7208); baru
  membaik setelah kalibrasi (0,0386 → 0,0321). Test raw ECE membaik tipis
  0,0450 → 0,0397; calibrated 0,0399.
- **`stsb`/human_soft tetap sangat lemah**: akurasi dev 0,2106, raw loss 1,7873,
  raw ECE 0,1519, Brier 0,4879 (naik dari arm 1 tetapi jauh dari siap).
- **`score` tetap terlemah**: test akurasi 0,6210; dev 0,4316; test 51,96% item
  terpotong dan train 42,57% terpotong.
- **Truncation latih naik** 9,90% → 15,02%; dev/test tidak berubah (19,29% / 33,21%).
- **Biaya naik**: training internal 1.489,1 → 13.915,1 dtk (9,36×; 3 jam 52 menit);
  throughput global 32,1–32,5 → 30,6–30,8 sampel/s (±4,5% lebih lambat).

## Truncation (`MAX_LEN=512`, `HEAD_MAX_LEN=256`)

| split | qtype | n | terpotong | % |
|---|---|---:|---:|---:|
| train | choice | 137.647 | 15.481 | 11,25 |
| train | score | 24.295 | 10.342 | 42,57 |
| train | noul | 51.835 | 6.286 | 12,13 |
| train | total | 213.777 | 32.109 | **15,02** |
| dev | choice | 4.764 | 813 | 17,07 |
| dev | score | 4.887 | 1.514 | 30,98 |
| dev | noul | 5.970 | 686 | 11,49 |
| dev | total | 15.621 | 3.013 | **19,29** |
| test | choice | 9.198 | 2.326 | 25,29 |
| test | score | 5.860 | 3.045 | 51,96 |
| test | noul | 6.341 | 1.736 | 27,38 |
| test | total | 21.399 | 7.107 | **33,21** |

Test tetap lebih terpotong daripada train/dev; semua angka test adalah hasil di
bawah protokol terpotong ini. Arm 1 train 9,90% (choice 7,65%, score 30,54%, noul
6,20%); dev/test identik.

## Bacaan apa adanya

- Skala data penuh memberi kenaikan bersih besar dibanding arm 1 pada arena yang
  sama: test akurasi 0,6662 → 0,7646 (+9,84 pp), soft CE 0,7322 → 0,5659, Brier
  0,3235 → 0,2217; dev akurasi 0,5638 → 0,6374 (+7,36 pp), loss 0,9152 → 0,8310.
  Per baris test: +3.409 benar, −1.302 salah, net +2.107 dari 21.399.
- Kenaikan tidak merata. `rules_boolean` melonjak ke 0,9933 yang mendominasi
  sebagian kenaikan test, `mnli` +15,42 pp, `j11_llm_router` +7,39 pp; sebaliknya
  `helpsteer3_pref` turun −3,92 pp, `prosocial_safety` −0,34 pp, dan dev `commands`
  turun −5,16 pp dengan kalibrasi/Brier memburuk.
- Arm 2 lebih akurat daripada arm 1, tetapi tetap belum dibandingkan dengan baseline
  Laya donor. Jangan mengklaim "lebih akurat daripada Laya" sebelum baseline itu
  dijalankan pada split DecisionBank English yang sama.
- **Status rilis (pasca-audit 2026-12-28):** bobot arm 2 sudah diunggah
  **publik** di https://huggingface.co/keinan21/next-laya atas arahan eksplisit
  pengguna meskipun audit lisensi DecisionBank campuran belum selesai; tidak ada
  izin komersial/redistribusi yang jelas dan risiko lisensi tetap belum
  terselesaikan. Model card mencantumkan risiko ini; lihat `docs/06` §7.
  Salinan lokal `model.safetensors` telah dihapus setelah verifikasi SHA-256
  `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`
  (287.471.824 byte). Zip lokal tetap gitignored.

## Langkah berikutnya

1. **Baseline Laya donor** pada split DecisionBank English yang sama (dev/test sama,
  before/after dan protokol truncation sama) — syarat klaim "lebih akurat".
2. Protokol kalibrasi terpisah / per family, karena suhu fit dev belum bersih
  transfernya ke test.
3. Tangani truncation test 33,21% / score 51,96% (dalam batas posisi encoder) dan
  regresi `commands` / `helpsteer3_pref`.
4. Eksperimen lanjutan satu variabel per run; jangan ubah split test untuk seleksi.

## Addendum pasca-audit (2026-12-29)

- **Koreksi arah endpoint primer.** Baseline Laya donor sudah dijalankan
  (A1/A2, `docs/06` §4); metrik A1/A2 dikoreksi 2026-12-29 atas bug
  label-order `noul` (`docs/06` §14, erratum). Test (n=21.399): A2/Laya-FT
  **0.8026** > arm2-FT **0.7646**; `arm2-FT − Laya-FT` = **−3,79 pp**
  (CI95 [−4,33, −3,27], exact McNemar p=2,85e−45). **Klaim "arm2-FT lebih
  akurat daripada Laya-FT" tidak sah dan dibatalkan**; secara keseluruhan
  test Laya-FT lebih akurat.
- **Slice yang tetap unggul untuk arm2-FT (BH dan Holm dalam famili):** qtype
  `score` (+3,11 pp), family `imdb` (+2,05), `j11_llm_router` (+2,52),
  `prosocial_safety` (+3,68). **Laya-FT unggul:** qtype `choice` (−3,87 pp),
  `noul` (−10,06 pp); family `boolq` (−28,46), `helpsteer3_pref` (−4,44),
  `mnli` (−21,97). `rules_boolean` −0,29 pp tidak signifikan (p=0,263).
- **Batasan:** replikasi dev berpasangan tidak tersedia
  (`unavailable_no_arm2_dev_per_row`; deskriptif A2 dev 0.6723 vs arm2-FT
  skalar 0.6374); hanya satu seed; truncation dan kalibrasi tetap seperti di
  atas. Rincian: `docs/07-phase2-results.md` §3,
  `results-summary/v4-laya-donor-decisionbank/stats/summary.md`.
- **Lisensi:** lihat [`NOTICE.md`](../NOTICE.md) dan `docs/06` §7. Bobot arm 2
  publik HF atas arahan pengguna (bukan clearance; "Do not use this data
  commercially"); SHA-256 `model.safetensors`
  `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`
  (287.471.824 byte) sesuai model card.
