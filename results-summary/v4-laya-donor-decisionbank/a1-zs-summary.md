# A1 — Laya donor zero-shot pada DecisionBank (deskriptif)

- Run: `A1-laya-donor-zero-shot`; model `convaiinnovations/laya-multilingual` @ `d271d5625fc09acfb6e28398584275fdbec9134f`; laya `0.7.0`.
- Data: DecisionBank-260k (`jgeuter/DecisionBank` @ `fbeee67758966fe78bfb008b28fc771924c0bc71`), dev 15.621 / test 21.399; train tidak dipakai (zero-shot).
- 2-GPU T4×2 paralel: `device_count=2`, `world_size=2`; tiap rank punya GPU sendiri (rank 0/1 device 0/1, peak alloc 1786.6/1783.1 MB; counts dev 7811/7810, test 10700/10699); verify-eval PASS.

## Overall (raw, tanpa temperature scaling)

| split | n | A1 acc | A1 loss | A1 ECE | A1 brier | trunc | arm2-FT acc (published) | Δ deskriptif (arm2−A1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev | 15621 | 0.4987 | 1.2619 | 0.1893 | 0.5447 | 3061 (19.60%) | 0.6374 | +13.87 pp |
| test | 21399 | 0.4906 | 1.3223 | 0.1892 | 0.5770 | 7240 (33.83%) | 0.7646 | +27.40 pp |

**Pretest deskriptif pasangan test (bukan inferensial; beda rezim):** arm2-FT benar 16362 vs A1 10499; arm2-only benar 7995, A1-only benar 2132; Δ +27.40 pp. Tidak ada p-value; endpoint primer pra-registrasi adalah arm2-FT − Laya-FT (A2), sudah selesai dan dilaporkan di `stats/` (A1 hanya deskriptif).

## Per qtype

| split | qtype | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev | choice | 4764 | 0.5506 | 0.1388 | 1.0109 | 17.5% | 0.7777 | +22.71 pp |
| dev | score | 4887 | 0.3053 | 0.2107 | 1.8996 | 31.2% | 0.4316 | +12.63 pp |
| dev | noul | 5970 | 0.6156 | 0.2125 | 0.9402 | 11.8% | 0.6940 | +7.84 pp |
| test | choice | 9198 | 0.5527 | 0.1265 | 1.1044 | 25.6% | 0.8503 | +29.76 pp |
| test | score | 5860 | 0.2206 | 0.2575 | 2.0112 | 53.1% | 0.6210 | +40.04 pp |
| test | noul | 6341 | 0.6501 | 0.2173 | 1.0016 | 27.9% | 0.7731 | +12.30 pp |

## Per family (test)

| family | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |
|---|---:|---:|---:|---:|---:|---:|---:|
| boolq | 2094 | 0.9513 | 0.0102 | 0.2579 | 0.1% | 0.5898 | -36.15 pp |
| helpsteer3_pref | 2094 | 0.1977 | 0.3806 | 2.2157 | 86.1% | 0.4145 | +21.68 pp |
| imdb | 2094 | 0.8395 | 0.0863 | 0.4943 | 15.0% | 0.9193 | +7.98 pp |
| j11_llm_router | 8835 | 0.3510 | 0.2110 | 1.5835 | 57.9% | 0.9162 | +56.52 pp |
| mnli | 2094 | 0.7053 | 0.0731 | 1.0014 | 0.0% | 0.6017 | -10.36 pp |
| prosocial_safety | 2094 | 0.3372 | 0.2871 | 1.6980 | 0.0% | 0.4293 | +9.21 pp |
| rules_boolean | 2094 | 0.5019 | 0.2391 | 1.1645 | 0.0% | 0.9933 | +49.14 pp |

## Per family (dev)

| family | n | A1 acc | A1 ECE | A1 loss | trunc% | arm2-FT acc | Δ deskriptif |
|---|---:|---:|---:|---:|---:|---:|---:|
| commands | 2094 | 0.5344 | 0.1301 | 0.9172 | 0.0% | 0.4575 | -7.69 pp |
| helpsteer2 | 2094 | 0.4737 | 0.2251 | 1.5937 | 46.8% | 0.4537 | -2.00 pp |
| j11_fairness | 3474 | 0.3212 | 0.2316 | 1.6519 | 59.9% | 0.8535 | +53.23 pp |
| qnli | 2094 | 0.7135 | 0.1264 | 0.6520 | 0.0% | 0.7736 | +6.01 pp |
| rte | 1677 | 0.6494 | 0.2199 | 0.9923 | 0.0% | 0.6768 | +2.74 pp |
| sst2 | 2094 | 0.7646 | 0.0818 | 0.4972 | 0.0% | 0.9016 | +13.70 pp |
| stsb | 2094 | 0.1810 | 0.3439 | 2.2186 | 0.0% | 0.2106 | +2.96 pp |

## Truncation

- dev: Laya trunc 3061 (19.59%), acc trunc 0.3290 vs non-trunc 0.5400 (n=12560); arm2 ref trunc 3013 (19.29%).
- test: Laya trunc 7240 (33.83%), acc trunc 0.2837 vs non-trunc 0.5964 (n=14159); arm2 ref trunc 7107 (33.21%).

## Catatan

- A1 is zero-shot Laya donor; arm2-FT is DecisionBank-fine-tuned. Comparison descriptive only; primary pre-registered test (arm2-FT minus Laya-FT A2) completed separately and is reported in stats/.
- No temperature scaling applied; raw probabilities.
- Full arm2-FT per-row dev artifact absent; dev comparisons are against published scalar metrics only (not paired).
- A1 truncation differs from arm2 tokenizer; arm2_truncated stored as reference only.
- No claim of significance for any A1 vs arm2-FT slice.
- Koreksi label-order 2026-12-29: metrik A1/A2 dihitung ulang (CPU, probabilitas tersimpan tidak berubah) memakai semantik referensi `gold=argmax(target)`, `p_gold=sum(p*target)`, `correct=(pred==gold)`; artefak pra-koreksi diarsipkan di `_archive_pre_label_fix/`; `arm2_truncated_ref_n` dev dikoreksi 0 → 3013.
- Artefak sumber lengkap di `a1-zs/` (manifest, alignment, pred rows, metrics, rank proofs). Analisis inferensial penuh (McNemar/BH/Holm/cluster) dijalankan `scripts/laya_decisionbank_donor.py analyze` setelah A2 tersedia.
