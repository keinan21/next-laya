# Next-Laya Typed Decisions specialist (Kaggle 2×T4)

Protokol: `docs/06-sota-hardening-protocol.md` §25–§27. Hasil final kernel privat `muhammadyusufsintara/next-laya-typed-decisions-specialist` versi 2 (`COMPLETE`). Versi 1 gagal sebelum update optimizer pertama (non-finite grad norm pada `GradScaler` default); kegagalan dan koreksi implementasi dicatat di §26 tanpa angka parsial.

## Bukti run

- Data train: `LocalLLaMA/typed-decisions` @ `a2d9c1e1871f380a52fa761f3eee0465ec208b33`, split `train`, sha256 `46a58d63edfd86e23229c78afe8b72307bb4ca9fb0e8df180cabb3c67ec9dcd5`. Split case-level deterministik: 1.080 case / 5.400 decision train (sha `332948e7d80303a449fd764192c02d671547a3c6bac8b9055683ab271f3ad3b5`) dan 120 case / 600 decision calibration holdout (sha `9402f37a8bb429ca6cba7e19065189b8fe42d127d2f906400045b647ec7b1739`). Test parquet tidak disentuh selama training (`test_parquet_touched=false`); test baru diunduh setelah training + save + kalibrasi selesai.
- Data test: `LocalLLaMA/typed-decisions` @ `1f659f4ed048febea6b5db8c6f34418d8e38e527`, split `test`, sha256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`.
- Model awal: `keinan21/next-laya` @ `f5dc892b079946056dc2778a4981df22a6878102`, `model.safetensors` sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`. Model hasil fine-tune (checkpoint final, disimpan dan di-reload): sha256 `676c66b13083b25ba91f6023ff310036a104f330c9336437762c95ba82389d24`, 287.471.824 byte.
- Proof 2×T4: kedua rank melaporkan `world_size=2`, `cuda_available=true`, `device_count=2`, `["Tesla T4", "Tesla T4"]` pada training dan evaluasi; `torchrun --standalone --nproc_per_node=2` rc 0; rank eval masing-masing 1.000 baris, merge rc 0. Environment: Python 3.13.16, `torch=2.11.0+cu130`, `transformers=5.20.2`, `tokenizers=0.23.3`, `safetensors=0.8.0`, `huggingface_hub=1.33.0`, `numpy=2.1.3`, `pandas=2.3.3`, `pyarrow=23.0.1`, `laya=0.7.0`.
- Training: 5.400 decision train (70 ter-truncate), 0 gagal/skip; 4 epoch × 338 micro-step/rank; 340 attempt update optimizer, **333 diterapkan, 7 dilewati**. Ketujuh skip terjadi berurutan pada epoch 1 attempt 1–7 (micro-step 4, 8, 12, 16, 20, 24, 28) saat skala `GradScaler` turun 65536 → 32768 → 16384 → 8192 → 4096 → 2048 → 1024 → 512 karena gradien setelah `unscale_` non-finite; sisanya 333 update diterapkan berturut-turut pada skala 512 tanpa skip. Keputusan skip identik di kedua rank. `scheduler.step()` dijalankan per attempt (340 langkah sesuai §26); update pertama yang benar-benar diterapkan (attempt 8) memakai LR cosine setelah 7 langkah scheduler ≈ `2,4975e-5` encoder / `9,9896e-5` head, update terakhir yang diterapkan (attempt 340) `1,000512e-6` / `1,002113e-6`, LR akhir `1e-6`. Mean loss per epoch: `1,0127` → `0,8508` → `0,8203` → `0,8012`. Waktu training + save + kalibrasi `676,8` detik; puncak memori rank 0/1 `3741,7` / `3741,0` MiB.
- Kalibrasi (sekunder, train-only): 600 decision holdout (6 ter-truncate), 0 gagal/skip, fp32 tanpa autocast, 300 baris/rank, 7,6 detik. `fit_temperature_map` dengan `MIN_BUCKET_N=2000` tidak memasang temperature per-bucket; temperature tipe (urutan `choice`, `score`, `noul`): `1,109435`, `1,075293`, `1,207311`; `temperature_by_options={}`, `temperature_clamped={}`.
- Coverage test: 2.000/2.000 decision diskor, 2.000 key unik, 0 failed; 34 ter-truncate (16 di rank 0, 18 di rank 1), semuanya `customer_service`, tetap diskor. Inferensi test ~10,0 detik per rank; bukan latensi terkontrol. Raw predictions: `results-summary/v7-typed-decisions-specialist/predictions.jsonl` (lokal/gitignored), sha256 `4a61bac7cbcd5c2b4704d6a08985b4a0b8351dec5686c192b6a11bf0f9d8ac69`.

## Overall (n=2.000)

| Regime | Accuracy | KL(gold\|\|pred) | Brier | ECE 10-bin | Mean confidence |
|---|---:|---:|---:|---:|---:|
| Zero-shot §24 | 47,25% | 0,898811 | 0,374629 | 0,279250 | 0,751750 |
| Specialist raw (primary) | 78,60% | 0,093650 | 0,050894 | 0,135462 | 0,650538 |
| Specialist calibrated (secondary) | 78,60% | 0,089659 | 0,048958 | 0,157871 | 0,628129 |

## Primary raw: per workflow (n=500 masing-masing)

| Workflow | Accuracy | Δacc vs §24 | KL | ΔKL | Brier | ΔBrier | ECE | ΔECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `agent_trace_observability` | 75,00% | +36,60% | 0,078932 | -0,957362 | 0,046704 | -0,331163 | 0,173676 | -0,154263 | 0,576324 |
| `customer_service` | 78,60% | +21,80% | 0,102101 | -0,570855 | 0,052410 | -0,223273 | 0,112433 | -0,073577 | 0,673567 |
| `invoice_processing` | 82,80% | +29,20% | 0,118952 | -0,713788 | 0,061867 | -0,341426 | 0,086921 | -0,133176 | 0,753966 |
| `security_incidents` | 78,00% | +37,80% | 0,074613 | -0,978639 | 0,042596 | -0,399077 | 0,181706 | -0,203298 | 0,598294 |

## Primary raw: per tipe pertanyaan

| Tipe | n | Accuracy | Δacc vs §24 | KL | ΔKL | Brier | ΔBrier | ECE | ΔECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `choice` | 600 | 75,17% | +36,67% | 0,126036 | -1,267372 | 0,065649 | -0,381469 | 0,126230 | -0,187375 | 0,625436 |
| `noul` | 600 | 85,33% | +24,17% | 0,053982 | -0,540360 | 0,038876 | -0,293370 | 0,088049 | -0,164559 | 0,765285 |
| `score` | 800 | 76,12% | +32,75% | 0,099111 | -0,657104 | 0,048842 | -0,303208 | 0,177947 | -0,095518 | 0,583303 |

## Sekunder terkalibrasi (deskriptif): per workflow

| Workflow | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|
| `agent_trace_observability` | 75,00% | 0,077716 | 0,046138 | 0,195886 | 0,556052 |
| `customer_service` | 78,60% | 0,098981 | 0,050949 | 0,140165 | 0,650033 |
| `invoice_processing` | 82,80% | 0,113269 | 0,059420 | 0,097562 | 0,730438 |
| `security_incidents` | 78,00% | 0,068669 | 0,039324 | 0,204006 | 0,575994 |

## Sekunder terkalibrasi (deskriptif): per tipe pertanyaan

| Tipe | n | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|
| `choice` | 600 | 75,17% | 0,120574 | 0,062638 | 0,152920 | 0,599465 |
| `noul` | 600 | 85,33% | 0,051459 | 0,037426 | 0,114997 | 0,738336 |
| `score` | 800 | 76,12% | 0,095122 | 0,047346 | 0,194278 | 0,566972 |

## Regresi dan catatan

- Terhadap zero-shot §24, primary raw membaik di semua sel workflow dan tipe pertanyaan pada accuracy, KL, Brier, dan ECE; mean confidence menurun di semua sel.
- Kalibrasi sekunder menurunkan KL dan Brier di semua sel (overall KL `0,093650` → `0,089659`; Brier `0,050894` → `0,048958`) tanpa mengubah accuracy, tetapi **memperburuk ECE di semua sel** (overall `0,135462` → `0,157871`; +0,010641 sampai +0,027732) dan menurunkan mean confidence menjadi `0,628129`. Karena itu kalibrasi tetap sekunder/deskriptif.
- Subset 34 baris ter-truncate (semua `customer_service`): accuracy `85,29%`, KL `0,065055`, mean conf `0,662850`; 1.966 baris non-truncate: accuracy `78,48%`, KL `0,094144`, mean conf `0,650325`. Ini deskriptif, bukan klaim kausal.
- 7 dari 340 attempt update dilewati standar `GradScaler` (lihat §26); update efektif 333. PyTorch mengeluarkan satu UserWarning `lr_scheduler.step()` sebelum `optimizer.step()` per rank pada attempt pertama yang di-skip; training tidak diabort.
- Gold adalah rata-rata tiga sampel guru, bukan kebenaran absolut. Single seed terkunci, tanpa klaim variance; bukan SOTA, bukan klaim universal-win, bukan leaderboard submission, dan tidak digabung pooled dengan benchmark lain. Eksternal `convaiinnovations/laya-typed-decisions` hanya konteks, bukan perbandingan setara.

File lengkap: `summary.json`, `train-result.json`, `train-config.json`, `calibration.json`, `preprocess-summary.json`, `save-probe.json`, `final-checkpoint-meta.json`, `final-rl_agent_config.json`, `train_rank0_meta.json`, `train_rank1_meta.json`, `eval_rank0_meta.json`, `eval_rank1_meta.json`, `train.log`, `run.log`, `merge.log`, `kernel.log`. Bobot final `results/typed-decisions-specialist/final/` (lokal/gitignored, sha256 `676c66b13083b25ba91f6023ff310036a104f330c9336437762c95ba82389d24`).
