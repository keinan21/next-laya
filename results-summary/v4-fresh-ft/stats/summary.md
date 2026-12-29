# Phase 2 RUN_FT statistical analysis

Generated deterministically by `scripts/stat_phase2_fresh_ft.py` from validated artifacts only. Non-complete, invalid, or missing runs/cells are reported as incomplete with no invented numbers. No cross-dataset or cross-baseline pooling.

## Run status (all 12 locked runs)

| run_id | model | dataset_key | dataset | label | manifest_status | analysis_status | valid_output | cells_complete | error |
|---|---|---|---|---|---|---|---|---|---|
| ft-arm2-decisiongator | arm2 | decisiongator | decisiongator | arm2-ft-decisiongator | complete | complete | True | 4 |  |
| ft-laya-decisiongator | laya | decisiongator | decisiongator | laya-ft-decisiongator | complete | complete | True | 4 |  |
| ft-julia-decisiongator | julia | decisiongator | decisiongator | julia-ft-decisiongator | complete | complete | True | 4 |  |
| ft-bekko-decisiongator | bekko | decisiongator | decisiongator | bekko-ft-decisiongator | complete | complete | True | 4 |  |
| ft-arm2-routing | arm2 | routing | tamarillo_routing | arm2-ft-routing | complete | complete | True | 2 |  |
| ft-laya-routing | laya | routing | tamarillo_routing | laya-ft-routing | complete | complete | True | 2 |  |
| ft-julia-routing | julia | routing | tamarillo_routing | julia-ft-routing | complete | complete | True | 2 |  |
| ft-bekko-routing | bekko | routing | tamarillo_routing | bekko-ft-routing | complete | complete | True | 2 |  |
| ft-arm2-refusal | arm2 | refusal | tamarillo_refusal | arm2-ft-refusal | complete | complete | True | 3 |  |
| ft-laya-refusal | laya | refusal | tamarillo_refusal | laya-ft-refusal | complete | complete | True | 3 |  |
| ft-julia-refusal | julia | refusal | tamarillo_refusal | julia-ft-refusal | complete | complete | True | 3 |  |
| ft-bekko-refusal | bekko | refusal | tamarillo_refusal | bekko-ft-refusal | complete | complete | True | 3 |  |

## Validation summary

- Locked expected runs: `12`; manifest entries observed: `12`; missing from manifest: `0`.
- Valid complete runs: `12`; invalid complete runs: `0`; non-complete/other runs: `0`.
- Locked `decisiongator`: expected rows per model `946`; expected cells `4`.
- Locked `routing`: expected rows per model `748`; expected cells `2`.
- Locked `refusal`: expected rows per model `959`; expected cells `3`.
- Locked totals: rows/model `2653`, all-model eval rows `10612`, metric cell rows at 4 models `36`, primary tests when all 12 complete `27` in `9` locked families (sizes 4/2/3 per baseline).
- Metric accuracy/calibration match tolerance: `2e-06`; max abs diff overall: `0.0`.

## Primary results (locked endpoint)

Exact two-sided paired McNemar per cell; 95% paired bootstrap CI (4000 reps, seed `20261228`); BH and Holm within each dataset x baseline locked family only (family sizes 4/2/3; no pooling).

### decisiongator (decisiongator) vs `laya` — family_size_locked=4, n_tests_available=4, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| test/yes_no | 480 | 0.743750 | 0.670833 | 7.292 | [2.083, 12.500] | 0.00755114 | 0.0302046 | 0.0302046 | True | True |
| test/choices | 80 | 0.725000 | 0.612500 | 11.250 | [1.250, 21.250] | 0.0635681 | 0.0847575 | 0.127136 | False | False |
| validation/yes_no | 352 | 0.772727 | 0.704545 | 6.818 | [1.136, 12.500] | 0.0236456 | 0.0472913 | 0.0709369 | True | False |
| validation/choices | 34 | 0.617647 | 0.617647 | 0.000 | [-20.588, 20.588] | 1 | 1 | 1 | False | False |

### decisiongator (decisiongator) vs `julia` — family_size_locked=4, n_tests_available=4, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| test/yes_no | 480 | 0.743750 | 0.564583 | 17.917 | [12.083, 23.542] | 4.61969e-09 | 9.23937e-09 | 1.38591e-08 | True | True |
| test/choices | 80 | 0.725000 | 0.475000 | 25.000 | [15.000, 36.250] | 1.09673e-05 | 1.4623e-05 | 2.19345e-05 | True | True |
| validation/yes_no | 352 | 0.772727 | 0.579545 | 19.318 | [13.352, 25.284] | 2.42847e-09 | 9.23937e-09 | 9.71388e-09 | True | True |
| validation/choices | 34 | 0.617647 | 0.382353 | 23.529 | [5.882, 41.176] | 0.0214844 | 0.0214844 | 0.0214844 | True | True |

### decisiongator (decisiongator) vs `bekko` — family_size_locked=4, n_tests_available=4, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| test/yes_no | 480 | 0.743750 | 0.708333 | 3.542 | [-1.047, 8.333] | 0.174532 | 0.349065 | 0.523597 | False | False |
| test/choices | 80 | 0.725000 | 0.662500 | 6.250 | [-5.000, 16.250] | 0.359283 | 0.479045 | 0.718567 | False | False |
| validation/yes_no | 352 | 0.772727 | 0.727273 | 4.545 | [-0.852, 9.943] | 0.121371 | 0.349065 | 0.485484 | False | False |
| validation/choices | 34 | 0.617647 | 0.647059 | -2.941 | [-23.529, 14.706] | 1 | 1 | 1 | False | False |

### routing (tamarillo_routing) vs `laya` — family_size_locked=2, n_tests_available=2, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| phi4_ood_test/routing | 334 | 0.982036 | 0.949102 | 3.293 | [1.198, 5.389] | 0.00738525 | 0.0147705 | 0.0147705 | True | True |
| val/routing | 414 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

### routing (tamarillo_routing) vs `julia` — family_size_locked=2, n_tests_available=2, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| phi4_ood_test/routing | 334 | 0.982036 | 0.967066 | 1.497 | [-0.599, 3.593] | 0.266846 | 0.533691 | 0.533691 | False | False |
| val/routing | 414 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

### routing (tamarillo_routing) vs `bekko` — family_size_locked=2, n_tests_available=2, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| phi4_ood_test/routing | 334 | 0.982036 | 0.958084 | 2.395 | [0.299, 4.790] | 0.057373 | 0.114746 | 0.114746 | False | False |
| val/routing | 414 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

### refusal (tamarillo_refusal) vs `laya` — family_size_locked=3, n_tests_available=3, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| synth_stress_test/refusal | 534 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.988095 | -24.603 | [-30.159, -19.048] | 5.99564e-17 | 1.79869e-16 | 1.79869e-16 | True | True |
| synth_val/refusal | 173 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

### refusal (tamarillo_refusal) vs `julia` — family_size_locked=3, n_tests_available=3, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| synth_stress_test/refusal | 534 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.654762 | 8.730 | [3.571, 13.889] | 0.00260217 | 0.00780651 | 0.00780651 | True | True |
| synth_val/refusal | 173 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

### refusal (tamarillo_refusal) vs `bekko` — family_size_locked=3, n_tests_available=3, family_complete=True

| split/task | n | acc_arm2_ft | acc_base_ft | delta_pp | CI95_pp | McNemar_p | q_BH | p_Holm | sig_BH | sig_Holm |
|---|---|---|---|---|---|---|---|---|---|---|
| synth_stress_test/refusal | 534 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |
| phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.785714 | -4.365 | [-10.317, 1.587] | 0.192526 | 0.577579 | 0.577579 | False | False |
| synth_val/refusal | 173 | 1.000000 | 1.000000 | 0.000 | [0.000, 0.000] | 1 | 1 | 1 | False | False |

## Adaptation descriptive (`arm2-ft-<ds>` vs `arm2-transfer`)

- Status: `available`.
- Descriptive only: arm2-ft-<ds> minus arm2-transfer per FT cell; no p-values, no significance, no inferential claim. arm2-transfer accuracy deduplicated across v3 baseline rows per cell.

| dataset | split/task | n | acc_arm2_ft | acc_arm2_transfer | delta_pp | note |
|---|---|---|---|---|---|---|
| decisiongator | test/yes_no | 480 | 0.743750 | 0.679167 | 6.458 | descriptive_only |
| decisiongator | test/choices | 80 | 0.725000 | 0.637500 | 8.750 | descriptive_only |
| decisiongator | validation/yes_no | 352 | 0.772727 | 0.701705 | 7.102 | descriptive_only |
| decisiongator | validation/choices | 34 | 0.617647 | 0.558824 | 5.882 | descriptive_only |
| tamarillo_routing | phi4_ood_test/routing | 334 | 0.982036 | 0.494012 | 48.802 | descriptive_only |
| tamarillo_routing | val/routing | 414 | 1.000000 | 0.512077 | 48.792 | descriptive_only |
| tamarillo_refusal | synth_stress_test/refusal | 534 | 1.000000 | 0.668539 | 33.146 | descriptive_only |
| tamarillo_refusal | phi4_disclaimer_stress/refusal | 252 | 0.742063 | 0.845238 | -10.317 | descriptive_only |
| tamarillo_refusal | synth_val/refusal | 173 | 1.000000 | 0.572254 | 42.775 | descriptive_only |

## Descriptive truncation and calibration

- Status: `available_raw`; source: validated per-run metrics.json rows recomputed from preds (raw probabilities; no test temperature fitting).
- Per-cell table: `model_summary.csv`; columns: `model`, `label`, `run_id`, `dataset_key`, `dataset`, `split`, `task`, `n_rows`, `n_labeled`, `n_unlabeled_excluded`, `n_scored`, `n_skipped`, `n_errors`, `n_truncated`, `truncated_pct`, `accuracy`, `loss`, `ece`, `brier`, `brier_top1`, `mean_confidence`, `descriptive_only`.
- Raw-only calibration fields; no temperature fitting on target test. Missing fields are reported unavailable, never invented.

| run_id | cells | n_rows | n_scored | n_truncated | n_skipped | n_errors |
|---|---|---|---|---|---|---|
| ft-arm2-decisiongator | 4 | 946 | 946 | 0 | 0 | 0 |
| ft-laya-decisiongator | 4 | 946 | 946 | 0 | 0 | 0 |
| ft-julia-decisiongator | 4 | 946 | 946 | 0 | 0 | 0 |
| ft-bekko-decisiongator | 4 | 946 | 946 | 0 | 0 | 0 |
| ft-arm2-routing | 2 | 748 | 748 | 37 | 0 | 0 |
| ft-laya-routing | 2 | 748 | 748 | 33 | 0 | 0 |
| ft-julia-routing | 2 | 748 | 748 | 29 | 0 | 0 |
| ft-bekko-routing | 2 | 748 | 748 | 4 | 0 | 0 |
| ft-arm2-refusal | 3 | 959 | 959 | 0 | 0 | 0 |
| ft-laya-refusal | 3 | 959 | 959 | 0 | 0 | 0 |
| ft-julia-refusal | 3 | 959 | 959 | 0 | 0 | 0 |
| ft-bekko-refusal | 3 | 959 | 959 | 0 | 0 | 0 |

## Optional robustness / sensitivity

- Status: `not_run`. Optional sensitivity analyses (cluster sign-flip/bootstrap, truncation complete-case/crosstab, selective-risk sweep) were not requested/computed; primary exact McNemar and locked family adjustments are the locked endpoint.

## Caveats

- No numbers are reported for non-complete, missing, or invalid runs/cells; such cells are marked incomplete and excluded from families.
- No pooling across datasets or baselines; each dataset x baseline family is adjusted separately with locked family sizes 4/2/3.
- Families with missing cells have family_complete=false; adjusted values are computed over available tests within the locked family and should be interpreted with that caveat, not as complete pre-registered families.
- Primary endpoint uses raw probabilities (argmax vs label_index) and all labeled rows with valid predictions; no temperature fitting or test selection. Truncation is reported descriptively, not hidden.
- Row-level exact McNemar treats rows as independent; shared question/state variants may cluster, so p-values may be anti-conservative (optional cluster sensitivity not run here).
- Adaptation vs arm2-transfer is descriptive only (no p-values, no claims).
- Optional robustness/sensitivity analyses were not requested or computed.

## Reproduction

```
python3 scripts/stat_phase2_fresh_ft.py \
  --pred-dir \
  /tmp/opencode/ft-results-v3/results \
  --zip \
  /home/yusuf/dev/2026/next-laya/results-summary/v4-fresh-ft/v3/next-laya-fresh-ft-results.zip \
  --out-dir \
  <OUT_DIR> \
  --metrics-dir \
  /home/yusuf/dev/2026/next-laya/results-summary/v4-fresh-ft \
  --manifests-dir \
  /home/yusuf/dev/2026/next-laya/data/manifests \
  --transfer-cell-tests \
  /home/yusuf/dev/2026/next-laya/results-summary/v3-fresh-compare/stats/cell_tests.csv \
  --bootstrap \
  4000 \
  --seed \
  20261228
```

Input SHA-256 hashes, package versions, seed, and validation details are recorded in `summary.json` (and `validation.json`).
