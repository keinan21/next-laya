# Next-Laya zero-shot Typed Decisions (Kaggle 2×T4)

Protokol: `docs/06-sota-hardening-protocol.md` §22–§24. Hasil final dari kernel privat `muhammadyusufsintara/next-laya-typed-decisions` versi 2 (`COMPLETE`); versi 1 gagal sebelum inferensi karena path wheel Kaggle yang salah, tanpa prediksi.

## Bukti run

- Dataset: `LocalLLaMA/typed-decisions` @ `1f659f4ed048febea6b5db8c6f34418d8e38e527`, config `all`, split `test`, sha256 `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c`.
- Model: `keinan21/next-laya` @ `f5dc892b079946056dc2778a4981df22a6878102`, `model.safetensors` sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`.
- Mode: zero-shot pada test Typed Decisions; satu request per decision; `max_len=512`, `head_max_len=256`; tanpa training, kalibrasi, atau tuning pada Typed Decisions.
- Proof: kedua rank `world_size=2`, `cuda_available=true`, `device_count=2`, `["Tesla T4", "Tesla T4"]`; masing-masing 1.000 baris; `torchrun --standalone --nproc_per_node=2` rc 0 dan merge rc 0.
- Environment: Python 3.13.16, `torch=2.11.0+cu130`, `transformers=5.20.2`, `tokenizers=0.23.3`, `safetensors=0.8.0`, `huggingface_hub=1.33.0`, `numpy=2.1.3`, `pandas=2.3.3`, `pyarrow=23.0.1`, `laya=0.7.0`.
- Coverage: 2.000/2.000 decision, 0 failed, 34 truncated (tetap diskor). Inference ~12,5 detik per rank; bukan latensi terkontrol.
- Raw predictions: `results-summary/v6-typed-decisions/predictions.jsonl` (lokal/gitignored), sha256 `5aff103df705b445d0346f48f4c8fcd28baa2bbe359a5248db55fdee2e0bb57a`.

## Overall (n=2.000)

| Accuracy | KL(gold\|\|pred) | Brier | ECE 10-bin | Mean confidence |
|---:|---:|---:|---:|---:|
| 47,25% | 0,898811 | 0,374629 | 0,279250 | 0,751750 |

## Per workflow (n=500 masing-masing)

| Workflow | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|
| `agent_trace_observability` | 38,40% | 1,036294 | 0,377867 | 0,327939 | 0,711939 |
| `customer_service` | 56,80% | 0,672957 | 0,275683 | 0,186010 | 0,753093 |
| `invoice_processing` | 53,60% | 0,832741 | 0,403293 | 0,220098 | 0,754962 |
| `security_incidents` | 40,20% | 1,053252 | 0,441672 | 0,385004 | 0,787004 |

## Per tipe pertanyaan

| Tipe | n | Accuracy | KL | Brier | ECE | Mean conf |
|---|---:|---:|---:|---:|---:|---:|
| `choice` | 600 | 38,50% | 1,393408 | 0,447118 | 0,313605 | 0,698605 |
| `noul` | 600 | 61,17% | 0,594342 | 0,332246 | 0,252607 | 0,864274 |
| `score` | 800 | 43,38% | 0,756214 | 0,352050 | 0,273465 | 0,707215 |

## Batasan

Gold adalah rata-rata tiga sampel guru, bukan kebenaran absolut. Ini model specialist hasil fine-tune DecisionBank yang dievaluasi zero-shot di Typed Decisions; bukan hasil SOTA, bukan leaderboard submission, dan tidak digabung pooled dengan benchmark lain. Overconfidence terlihat dari mean confidence 75,17% vs akurasi 47,25% (ECE 0,279).

File lengkap: `summary.json`, `rank0_meta.json`, `rank1_meta.json`, `run.log`, `kernel.log`.
