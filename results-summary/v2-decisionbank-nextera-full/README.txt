Next-Laya arm 2 -- DecisionBank + NexteraBERTv2-base (data latih penuh 213.777)
tujuan: membuat Laya lebih ringan dan lebih akurat; proyek mandiri terpisah dari Saya/judol
dataset: jgeuter/DecisionBank @ fbeee67758966fe78bfb008b28fc771924c0bc71 (DecisionBank-260k, filter bahasa Inggris)
split: level family unseen; full train pool 213.777 item (tanpa cap), dev 15.621, test 21.399; skip 0
perbandingan: arm 1 24.000 -> arm 2 213.777 baris latih (satu variabel: skala data; resep lain identik)
model: RikkaBotan/NexteraBERTv2-base @ 4c7e93dfc8480cfd9e1d91e8070866242ea0da9c + head Laya 2 layer, 143,72M total
latih: full fine-tune encoder+head, soft CE 2 epoch, LR encoder 2.5e-5 / head 1e-4, cosine, AdamW, wd 0.01, clip 1.0
paralel: DDP 2 GPU (micro 8/GPU x 2 x accum 4 = effective batch 64); eval before/after sharded 2 GPU
bukti 2 GPU: rank 0 cuda:0 + rank 1 cuda:1; rank_devices (device_index, peak_allocated_mb) di manifest gates; eval-ranks_*.json
data eksekusi: 213.776 dipakai DDP (1 ekor ganjil dibuang; 106.888/rank); 13.361 step/rank/epoch; 3.341 update/epoch; 6.682 total
catatan batch: 3.340 update penuh 64 sampel + 1 update parsial 16 sampel per epoch (ekor 213.776 tidak habis dibagi 64)
waktu: training internal 13.915,1 dtk / parent 13.942,1 dtk (3 jam 52 menit); throughput 30,6-30,8 sampel/s global
epoch: mean loss 0,7304 -> 0,4417; kernel v2 COMPLETE (T4x2); percobaan 1 ERROR sebelum training (bug alias _sp)
catatan lisensi: campuran lisensi termasuk unknown/non-komersial; bobot arm 2 diunggah publik ke HF (https://huggingface.co/keinan21/next-laya) atas arahan pengguna, bukan clearance; lihat catatan pasca-audit di bawah + NOTICE.md.
kalibrasi: temperature per qtype fit di dev -> kalibrasi.json

Ringkas metrik overall (n, loss, akurasi, conf, ECE, Brier, Brier top1):
dev  before raw        15621 1.1040 0.3625 0.3701 0.0261 0.5145 0.2072
dev  after raw         15621 0.8310 0.6374 0.7208 0.0835 0.3417 0.1729
dev  after calibrated  15621 0.7877 0.6374 0.6443 0.0321 0.3247 0.1638
test before raw        21399 1.1589 0.3399 0.3544 0.0254 0.5585 0.2049
test after raw         21399 0.5659 0.7646 0.8043 0.0397 0.2217 0.1194
test after calibrated  21399 0.5596 0.7646 0.7347 0.0399 0.2152 0.1171

Arm 1 -> arm 2 (after raw):
dev  loss 0.9152 -> 0.8310, acc 0.5638 -> 0.6374 (+7,36 pp), ECE 0.0708 -> 0.0835 (memburuk), Brier 0.3960 -> 0.3417
test loss 0.7322 -> 0.5659, acc 0.6662 -> 0.7646 (+9,84 pp), ECE 0.0450 -> 0.0397, Brier 0.3235 -> 0.2217
After calibrated:
dev  ECE 0.0386 -> 0.0321, Brier 0.3852 -> 0.3247;
test ECE 0.0579 -> 0.0399, Brier 0.3252 -> 0.2152 (tetapi test ECE raw 0.0397 -> cal 0.0399 sedikit memburuk).
Temperature after fit dev [choice, score, noul] = [1.547870, 1.590514, 1.714920].
Transfer kalibrasi tidak bersih: test score ECE 0.0524 -> 0.0704; j11_llm_router ECE 0.0104 -> 0.0739; boolq raw loss 0.7027 -> 0.7654.

Test per qtype (arm1 raw acc -> arm2 raw acc; arm2 raw loss/ECE/Brier):
choice 9198 0.7158 -> 0.8503; 0.3651 / 0.0408 / 0.1675
score  5860 0.5852 -> 0.6210; 0.9537 / 0.0524 / 0.2620
noul   6341 0.6690 -> 0.7731; 0.4988 / 0.0362 / 0.2631

Test per family (arm1 raw acc -> arm2 raw acc; Δacc pp):
boolq            2094 0.5086 -> 0.5898 (+8.12); loss 0.7654 ECE 0.1036 Brier 0.4859 (loss/ECE/Brier raw regresi)
helpsteer3_pref  2094 0.4537 -> 0.4145 (-3.92); loss 1.3751 ECE 0.0415 Brier 0.3754
imdb             2094 0.9021 -> 0.9193 (+1.72); loss 0.1808 ECE 0.0293 Brier 0.0830
j11_llm_router   8835 0.8423 -> 0.9162 (+7.39); loss 0.2730 ECE 0.0104 Brier 0.1263
mnli             2094 0.4475 -> 0.6017 (+15.42); loss 0.9040 ECE 0.1152 Brier 0.4011
prosocial_safety 2094 0.4327 -> 0.4293 (-0.34); loss 1.3772 ECE 0.1216 Brier 0.3747
rules_boolean    2094 0.5091 -> 0.9933 (+48.42); loss 0.0284 ECE 0.0047 Brier 0.0124

Dev family regression: commands acc 0.5091 -> 0.4575 (-5.16 pp), raw loss 0.8979 -> 1.0627, ECE 0.0883 -> 0.2632, Brier 0.4817 -> 0.5931; calibrated ECE 0.0572 -> 0.1784.
Dev helpsteer2: acc 0.4389 -> 0.4537, tetapi raw loss 1.3333 -> 1.4088, ECE 0.0897 -> 0.1360, Brier 0.3983 -> 0.4194.
Dev stsb: acc 0.1686 -> 0.2106, raw loss 1.7873, raw ECE 0.1519, Brier 0.4879 (tetap sangat lemah).
Transisi per baris test: arm1 benar 14.255 -> arm2 16.362; +3.409 benar, -1.302 salah, net +2.107.

Truncation MAX_LEN=512 / HEAD_MAX_LEN=256:
train 32.109/213.777 (15,02%; choice 11,25%, score 42,57%, noul 12,13%) vs arm1 9,90%
dev 3.013/15.621 (19,29%; score 30,98%)
test 7.107/21.399 (33,21%; choice 25,29%, score 51,96%, noul 27,38%); sama dengan arm1.
Test lebih terpotong daripada train/dev; semua angka test di bawah protokol terpotong ini.

File ringkas: metrik.csv, metrik-ringkas.csv, perbandingan-arm1-arm2.csv, kalibrasi.json,
manifest.json, train-result.json, training-history.json, eval-ranks_before.json,
eval-ranks_after.json, eval-before.log, eval-after.log, train-ddp.log, data-audit.json,
data-siap.csv, sampling-plan.csv, split-families.json, rl_agent_config-final.json, status-run.csv.
Artefak lengkap (termasuk test-per-baris.csv dan bobot model/) ada di zip lokal
results/arm2-decisionbank-nextera-hasil.zip (tidak di-commit) dan folder
results/arm2-decisionbank-nextera-full/.
Catatan (historis, saat README ditulis): baseline Laya donor pada split yang sama
BELUM dijalankan; jangan klaim "lebih akurat daripada Laya" sebelum itu selesai.

Catatan pasca-audit (2026-12-29): baseline Laya donor A1/A2 sudah dijalankan; setelah
koreksi label-order 2026-12-29 (docs/06 §14), test A2/Laya-FT 0.8026 > arm2-FT 0.7646
(arm2-FT − Laya-FT −3,79 pp, CI95 [−4,33, −3,27]); lihat docs/07 §3. Lisensi
DecisionBank campuran/unknown/non-komersial belum terselesaikan ("Do not use this data
commercially"); bobot arm 2 publik HF atas arahan pengguna, bukan clearance; lihat
NOTICE.md dan docs/06 §7. Metrik historis di atas tidak diubah.
