# A1 — Laya donor zero-shot pada DecisionBank (deskriptif)

- Run: `A1-laya-donor-zero-shot`; model `convaiinnovations/laya-multilingual` @ `d271d5625fc09acfb6e28398584275fdbec9134f`; laya `0.7.0`.
- Data: DecisionBank-260k (`jgeuter/DecisionBank` @ `fbeee67758966fe78bfb008b28fc771924c0bc71`), dev 15.621 / test 21.399; train tidak dipakai (zero-shot).
- 2-GPU T4×2 paralel: `device_count=2`, `world_size=2`; tiap rank punya GPU sendiri (rank 0/1 device 0/1, peak alloc 1786.6/1783.1 MB; counts dev 7811/7810, test 10700/10699); verify-eval PASS.

## Overall (raw, tanpa temperature scaling)

| split | n | A1 acc | A1 loss | A1 ECE | A1 brier | trunc | arm2-FT acc (published) | Δ deskriptif (arm2−A1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 15621 | 0.4103 | 1.2619 | 0.2777 | 0.5447 | 3061 (19.60%) | 0.6374 | +22.71 pp |
| test | 21399 | 0.4017 | 1.3223 | 0.2782 | 0.5770 | 7240 (33.83%) | 0.7646 | +36.29 pp |

**Pretest deskriptif pasangan test (bukan inferensial; beda rezim):** arm2-FT benar 16.362 vs A1 8.596; arm2-only benar 9.357, A1-only benar 1.591; Δ +36.29 pp. Tidak ada p-value; endpoint primer pra-registrasi adalah arm2-FT − Laya-FT (A2), sudah selesai dan dilaporkan di `stats/` (A1 hanya deskriptif).

## Per qtype

| split | qtype | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | choice | 4764 | 0.5506 | 0.1388 | 1.0109 | 17.5% | 0.7777 | +22.71 pp |
| dev | score | 4887 | 0.3053 | 0.2107 | 1.8996 | 31.2% | 0.4316 | +12.63 pp |
| dev | noul | 5970 | 0.3844 | 0.4437 | 0.9402 | 11.8% | 0.6940 | +30.96 pp |
| test | choice | 9198 | 0.5527 | 0.1265 | 1.1044 | 25.6% | 0.8503 | +29.76 pp |
| test | score | 5860 | 0.2206 | 0.2575 | 2.0112 | 53.1% | 0.6210 | +40.04 pp |
| test | noul | 6341 | 0.3499 | 0.5174 | 1.0016 | 27.9% | 0.7731 | +42.32 pp |

## Per family (test)

| family | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |
|---|---:|---:|---:|---:|---:|---:|---:|
| boolq | 2094 | 0.0702 | 0.8776 | 0.2579 | 0.1% | 0.5898 | +51.96 pp |
| helpsteer3_pref | 2094 | 0.4136 | 0.1647 | 2.2157 | 86.1% | 0.4145 | +0.09 pp |
| imdb | 2094 | 0.8395 | 0.0863 | 0.4943 | 15.0% | 0.9193 | +7.98 pp |
| j11_llm_router | 8835 | 0.3291 | 0.2328 | 1.5835 | 57.9% | 0.9162 | +58.71 pp |
| mnli | 2094 | 0.7063 | 0.0722 | 1.0014 | 0.0% | 0.6017 | -10.46 pp |
| prosocial_safety | 2094 | 0.1987 | 0.4256 | 1.6980 | 0.0% | 0.4293 | +23.06 pp |
| rules_boolean | 2094 | 0.4881 | 0.2529 | 1.1645 | 0.0% | 0.9933 | +50.52 pp |

## Per family (dev)

| family | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |
|---|---:|---:|---:|---:|---:|---:|---:|
| commands | 2094 | 0.4183 | 0.2462 | 0.9172 | 0.0% | 0.4575 | +3.92 pp |
| helpsteer2 | 2094 | 0.5883 | 0.1098 | 1.5937 | 46.8% | 0.4537 | -13.46 pp |
| j11_fairness | 3474 | 0.3086 | 0.2442 | 1.6519 | 59.9% | 0.8535 | +54.49 pp |
| qnli | 2094 | 0.2884 | 0.5532 | 0.6520 | 0.0% | 0.7736 | +48.52 pp |
| rte | 1677 | 0.3852 | 0.4921 | 0.9923 | 0.0% | 0.6768 | +29.16 pp |
| sst2 | 2094 | 0.7646 | 0.0818 | 0.4972 | 0.0% | 0.9016 | +13.70 pp |
| stsb | 2094 | 0.1810 | 0.3439 | 2.2186 | 0.0% | 0.2106 | +2.96 pp |

## Truncation

- dev: Laya trunc 3061 (19.59%), acc trunc 0.3571 vs non-trunc 0.4233 (n=12560); arm2 ref trunc 0 (0.00%).
- test: Laya trunc 7240 (33.83%), acc trunc 0.3385 vs non-trunc 0.4340 (n=14159); arm2 ref trunc 7107 (33.21%).

## Catatan

- A1 is zero-shot Laya donor; arm2-FT is DecisionBank-fine-tuned. Comparison descriptive only; primary pre-registered test (arm2-FT minus Laya-FT A2) completed separately and is reported in `stats/`.
- No temperature scaling applied; raw probabilities.
- Full arm2-FT per-row dev artifact absent; dev comparisons are against published scalar metrics only (not paired).
- A1 truncation differs from arm2 tokenizer; arm2_truncated stored as reference only.
- No claim of significance for any A1 vs arm2-FT slice.
- Artefak sumber lengkap di `a1-zs/` (manifest, alignment, pred rows, metrics, rank proofs). Analisis inferensial penuh (McNemar/BH/Holm/cluster) dijalankan `scripts/laya_decisionbank_donor.py analyze` setelah A2 tersedia.
