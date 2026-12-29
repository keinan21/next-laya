# Tautan Kaggle, dataset, dan artefak Next-Laya

Status per 2026-12-29 13:48 UTC. Semua kernel privat kecuali disebut lain;
tidak ada token/rahasia di dokumen ini.

## Kernel eksperimen

| Tahap | Kernel | Status | Artefak lokal |
|---|---|---|---|
| Arm 1 DecisionBank (24.000 train) | https://www.kaggle.com/code/muhammadyusufsintara/saya-english-decisionbank-nextera | COMPLETE | `results-summary/v1-decisionbank-nextera/` |
| Arm 2 DecisionBank full (213.777 train, v2) | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-arm2-decisionbank-nextera-full | COMPLETE | `results-summary/v2-decisionbank-nextera-full/` |
| Fresh compare zero-shot v3 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-fresh-compare-zs | COMPLETE | `results-summary/v3-fresh-compare/` |
| Fresh FT 12-run — v2 (9/12 complete, 3 Laya `eval_failed`) | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-fresh-ft | COMPLETE (arsip v2) | `results-summary/v4-fresh-ft/v2/` |
| Fresh FT 12-run — v3 (12/12 complete) | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-fresh-ft | COMPLETE | `results-summary/v4-fresh-ft/v3/`, `results-summary/v4-fresh-ft/stats/`, `results-summary/v4-fresh-ft/runs/` |
| Laya donor A1 zero-shot DecisionBank | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-laya-donor-a1 | COMPLETE; metrik dikoreksi label-order 2026-12-29 | `results-summary/v4-laya-donor-decisionbank/a1-zs/`, `a1-zs-summary.*` |
| Laya donor A2 full FT DecisionBank — v1 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-laya-donor-a2 | ERROR pada `reload-gate` sebelum training (`act_costs` hilang) | didokumentasikan di `docs/07-phase2-results.md` |
| Laya donor A2 full FT DecisionBank — v2 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-laya-donor-a2 | ERROR pada instalasi (`laya==0.7.0` dihapus dari PyPI; sebelum data/training, bukan hasil) | log `/tmp/opencode/kernel-logs/a2v2/`; didokumentasikan di `docs/07-phase2-results.md` |
| Laya donor A2 full FT DecisionBank — v3 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-laya-donor-a2 | **COMPLETE** 11:06:37 UTC; 2×T4 proof OK; metrik terkoreksi label-order 2026-12-29 (`docs/06` §14): test acc **0.8026** vs arm2-FT 0.7646 (Δ arm2−Laya **−3,79 pp**, CI [−4,33, −3,27]; Laya-FT/A2 lebih akurat) | `results-summary/v4-laya-donor-decisionbank/a2-ft/`, `stats/` |
| JEV Decision Index public suite 0.3 — v1 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-jev-decision-index | ERROR 06:22:31 UTC pada `pip install laya==0.7.0` (pin PyPI lama; bukan hasil) | log `/tmp/opencode/kernel-logs/jev-v1/`; tidak ada output |
| JEV Decision Index public suite 0.3 — v2 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-jev-decision-index | ERROR ~30 dtk setelah mulai 08:13:11 UTC pada `import decision_index` (bug cache `sys.path_importer_cache`; sebelum data/model/HLE, bukan hasil) | snapshot log `/tmp/opencode/jev-v2-startup.log`; tidak ada output |
| JEV Decision Index public suite 0.3 — v3 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-jev-decision-index | **ERROR** pada sel rebuild `In [7]` (bukan hasil): rebuild release-v1 sha `7068220a…` ≠ manifest `288d3720…`; `release_v2`/GSM8K dilewati; added-rows cocok `7429f3c9…`; akar masalah commit SGD `2d7791c` pasca-freeze (upstream #274); tidak ada data/model/eval | log `/tmp/opencode/kernel-logs/jev-v3/next-laya-jev-decision-index.log`; tidak ada output |
| JEV Decision Index public suite 0.3 — v4 | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-jev-decision-index | **COMPLETE** 12:52:14 UTC; pin kit `9eb2dbe…` + §13; 2×T4 proof OK; 140.620 baris merged terverifikasi; scoring `complete=true` 140.178 (ok 87.640 / unsupported 52.538); public index **1.61**, raw 18.31, coverage 0.5078; 43 benchmark; **bukan Full score**; disclosure cacat SGD di `docs/07` §4 + `jev-summary.md` (`†` pada SGD/SGD-X) | `results-summary/v5-jev-decision-index/` (tarball, return dir, `kernel.log`, `jev-summary.*`) |
| Probe lingkungan Kaggle (CPU) | https://www.kaggle.com/code/muhammadyusufsintara/next-laya-env-probe | COMPLETE | `/tmp/opencode/probe-out/next-laya-env-probe.log` |

## Dataset input Kaggle

- `next-laya-fresh-compare` — https://www.kaggle.com/datasets/muhammadyusufsintara/next-laya-fresh-compare
- `next-laya-fresh-compare-v3` — https://www.kaggle.com/datasets/muhammadyusufsintara/next-laya-fresh-compare-v3
- `next-laya-fresh-ft-input` (v2) — https://www.kaggle.com/datasets/muhammadyusufsintara/next-laya-fresh-ft-input
- `next-laya-laya-donor-input` (v5, skrip donor `0aaff944…`) — https://www.kaggle.com/datasets/muhammadyusufsintara/next-laya-laya-donor-input
- `next-laya-laya-wheel` (privat; wheel resmi `laya-0.7.0-py3-none-any.whl` sha256 `628fd1ff…` + `checksums.sha256`, dipreservasi setelah 0.7.0 dihapus dari PyPI) — https://www.kaggle.com/datasets/muhammadyusufsintara/next-laya-laya-wheel
- `next-laya-hf-auth` (privat, fallback token; tidak dipublikasikan) — https://www.kaggle.com/datasets/muhammadyusufsintara/next-laya-hf-auth

## Model publik

- Hugging Face: https://huggingface.co/keinan21/next-laya (publik atas arahan pengguna; lisensi/caveat DecisionBank belum selesai)

## Kuota GPU Kaggle

- Sebelum push JEV v4 (10:15 UTC): 6,07 jam terpakai / 23,93 jam tersisa;
  sesaat setelah push (10:18:36 UTC): 6,12 jam terpakai / 23,88 jam tersisa;
  setelah A2 v3 COMPLETE (11:07 UTC): 6,89 jam terpakai / 23,11 jam tersisa;
  **setelah JEV v4 COMPLETE (13:48 UTC): 8,23 jam terpakai / 21,77 jam
  tersisa** (reset 2027-01-02). Tidak ada sesi GPU aktif (FT v3, A1, A2 v3,
  JEV v4 COMPLETE; v1–v3 ERROR tidak aktif).

## Sumber & protokol

- Protokol beku + amendemen append-only: `docs/06-sota-hardening-protocol.md`
  (amendemen JEV v4 §13 sha `7e82fd35…`; erratum koreksi label-order A1/A2 §14
  sha `4169fe58…`, prefix `7e82fd35…` utuh)
- Hasil Phase 2 (FT v3, A1/A2, JEV v4): `docs/07-phase2-results.md`
- Ringkasan statistik FT v3: `results-summary/v4-fresh-ft/stats/summary.md`
- Ringkasan A1: `results-summary/v4-laya-donor-decisionbank/a1-zs-summary.md`
- Statistik A1/A2: `results-summary/v4-laya-donor-decisionbank/stats/summary.md`
- Ringkasan JEV v4 (termasuk tabel 43 benchmark + disclosure SGD): `results-summary/v5-jev-decision-index/jev-summary.md`
