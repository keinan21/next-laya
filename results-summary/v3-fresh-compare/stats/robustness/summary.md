# Fresh v3 statistical hardening — robustness summary

Scope: sensitivity analyses per docs/06 §2.1–2.3 on the existing fresh v3 predictions/manifests. Non-confirmatory; per-cell unit; no pooled cross-dataset claims. Deterministic seed `20261228`, `20000` permutation resamples, `4000` bootstrap resamples.

## Validation
- Rows `29284` (expected `29284`), labeled `29194` (expected `29194`), cells `66` (expected `66`).
- 66 cells × 3 baselines = `198` rows for cluster and complete-case tables; calibration rows `264` (66 × 4).
- Max |recomputed accuracy − existing stats| = `4.983e-07` (tolerance `1.0e-06`); joint counts match existing stats.
- BH implementation vs `scipy.stats.false_discovery_control`: max diff `1.110e-16`.
- Calibration semantics vs committed metrics (max abs diff): arm2-transfer=4.97e-07, laya-zs=4.98e-07, julia-zs=4.99e-07, bekko-zs=4.98e-07

## 2.1 Cluster-robust sensitivity
Cluster sign-flip permutation: `k = n` (all clusters singleton) uses exact two-sided paired McNemar `binomtest(b, b+c, 0.5).pvalue`, equal to exact enumeration over all 2^k singleton sign flips; `k < n` uses exact all 2^k if k ≤ 16, else 20,000 Monte Carlo with +1 correction. 95% cluster bootstrap CI (4,000), BH/Holm within each 66-cell baseline family.

| baseline | row-level BH sig (+/−) | cluster BH sig (+/−) | cluster Holm (+/−) | cells k<n |
|---|---|---|---|---|
| laya-zs | 35 (30+/5−) | 37 (32+/5−) | 28 (24+/4−) | 17 |
| julia-zs | 41 (31+/10−) | 40 (30+/10−) | 28 (23+/5−) | 17 |
| bekko-zs | 23 (17+/6−) | 23 (17+/6−) | 15 (11+/4−) | 17 |

### Cluster-key discrepancy vs docs/06
- `tamarillo_refusal / phi4_disclaimer_stress / refusal`: documented `meta.pair_id` is null on `252/252` rows (`252` labeled). Used fallback `meta.topic` → `30` clusters (18 clusters × 6 rows, 12 clusters × 12 rows).

## 2.2 Truncation sensitivity
Complete-case excludes labeled rows truncated on either model; exact two-sided McNemar; BH within 66-cell family per baseline. Strata deltas reported only when n ≥ 20.

| baseline | original BH sig | still BH sig among original | lost sig | new sig | sign changes (all / orig sig) | orig sig negative still sig |
|---|---|---|---|---|---|---|
| laya-zs | 35 | 34 (29+/5−) | 1 | 1 | 0 / 0 | 5 / 5 |
| julia-zs | 41 | 38 (29+/9−) | 3 | 1 | 0 / 0 | 9 / 10 |
| bekko-zs | 23 | 22 (16+/6−) | 1 | 4 | 3 / 0 | 6 / 6 |

Spearman across 66 cells (x = trunc_rate_arm2 − trunc_rate_baseline; y = row-level delta_pp; labeled rows):
- laya-zs: rho=-0.1325, p=0.289, n=66 (ok)
- julia-zs: rho=-0.2642, p=0.03209, n=66 (ok)
- bekko-zs: rho=0.0673, p=0.5913, n=66 (ok)

Crosstab strata totals (labeled rows, all 66 cells):
- laya-zs: neither=24884, arm2_only=669, base_only=155, both=3486 (total 29194)
- julia-zs: neither=24916, arm2_only=1537, base_only=123, both=2618 (total 29194)
- bekko-zs: neither=25039, arm2_only=4111, base_only=0, both=44 (total 29194)

Delvix `recommended_action` vs laya (known regression check):
- track1: orig n=1683 delta=-26.26pp (q=5.24e-59, sig=True); complete-case n=497 delta=-27.97pp (q=1.37e-19, sig=True), sign_changed=False
- track2: orig n=300 delta=-25.33pp (q=4.81e-10, sig=True); complete-case n=90 delta=-21.11pp (q=0.00839, sig=True), sign_changed=False
- track4: orig n=240 delta=-2.92pp (q=0.629, sig=False); complete-case n=0 delta=NA (q=1, sig=False), sign_changed=False
- complete-case n=0 cells vs laya-zs: delvix_cyber/track4/primary_category (orig n=240), delvix_cyber/track4/recommended_action (orig n=240)
- complete-case n=0 cells vs julia-zs: delvix_cyber/track4/primary_category (orig n=240), delvix_cyber/track4/recommended_action (orig n=240)
- complete-case n=0 cells vs bekko-zs: delvix_cyber/track4/primary_category (orig n=240), delvix_cyber/track4/recommended_action (orig n=240)
Complete-case BH-sig losses and sign changes (detail):
- laya-zs lost sig: delvix_cyber/track4/primary_category orig 19.58pp -> cc NA (cc n=0). Sign changed: none.
- julia-zs lost sig: delvix_cyber/track2/recommended_action orig -5.67pp -> cc -6.67pp (cc n=90); delvix_cyber/track4/primary_category orig 38.33pp -> cc NA (cc n=0); delvix_cyber/track4/recommended_action orig 10.83pp -> cc NA (cc n=0). Sign changed: none.
- bekko-zs lost sig: delvix_cyber/track4/primary_category orig 13.33pp -> cc NA (cc n=0). Sign changed: delvix_cyber/track3/soar_playbook orig 0.00pp -> cc -0.69pp (cc n=290); delvix_cyber/track4/severity orig 1.67pp -> cc -1.29pp (cc n=233); delvix_cyber/track4/verdict orig -3.33pp -> cc 100.00pp (cc n=80).

All-row truncation inventory (all 29,284 rows):
- arm2-transfer: truncated rows=4155 (14.19% all; 4155 labeled, 14.23%)
- laya-zs: truncated rows=3641 (12.43% all; 3641 labeled, 12.47%)
- julia-zs: truncated rows=2741 (9.36% all; 2741 labeled, 9.39%)
- bekko-zs: truncated rows=44 (0.15% all; 44 labeled, 0.15%)

## 2.3 Calibration & selective risk (per-cell descriptive)
ECE 15-bin, Brier (target distribution), mean confidence, risk at coverage {0.5,0.7,0.8,0.9,1.0}, trapezoidal AURC; labeled rows only, deterministic confidence sort ties by uid.

| model | median ECE | median Brier | median AURC | median mean conf |
|---|---|---|---|---|
| arm2-transfer | 0.2257 | 0.5555 | 0.2651 | 0.7515 |
| laya-zs | 0.3174 | 0.7323 | 0.4760 | 0.8003 |
| julia-zs | 0.4558 | 0.9309 | 0.5119 | 0.8855 |
| bekko-zs | 0.1705 | 0.6191 | 0.3481 | 0.6623 |

Per-cell arm2 vs baseline W/T/L (lower is better; 66 cells each):
- vs laya-zs: ece_15bin=48/0/18, brier=53/0/13, aurc=51/2/13, risk_at_0.5=47/5/14, risk_at_0.7=45/3/18, risk_at_0.8=46/4/16, risk_at_0.9=47/3/16, risk_at_1.0=47/3/16
- vs julia-zs: ece_15bin=58/0/8, brier=58/0/8, aurc=54/0/12, risk_at_0.5=50/2/14, risk_at_0.7=47/3/16, risk_at_0.8=49/0/17, risk_at_0.9=46/0/20, risk_at_1.0=47/0/19
- vs bekko-zs: ece_15bin=28/0/38, brier=34/0/32, aurc=40/2/24, risk_at_0.5=37/7/22, risk_at_0.7=38/6/22, risk_at_0.8=39/6/21, risk_at_0.9=39/7/20, risk_at_1.0=37/7/22

Cross-cell Spearman (66 cells per baseline): x = `cell_tests.csv` `delta_pp` (arm2 − baseline, all labeled rows per cell); y = `calibration_cells.csv` `mean_confidence`(arm2-transfer) − `mean_confidence`(baseline):
- vs laya-zs: rho=-0.025282, p=0.840310, n=66 (ok)
- vs julia-zs: rho=0.313920, p=0.010264, n=66 (ok)
- vs bekko-zs: rho=0.093953, p=0.453040, n=66 (ok)

## Determinism
- Two in-process analysis runs: identical CSV bytes=`True`, identical canonical core summary=`True`, runs=`2`.
- core summary sha256: `18715024a45f059505c8a8d169b4f9383010a0fecbb41292b0f4acd7a537976b`
- calibration_cells.csv sha256: `1ee709c4be5a526fd28b04de4dc640de85a191380f5375b7630e9bf8981ffe45`
- cluster_tests.csv sha256: `f9ca16f74580a344d3558d4bdb08049a31536db88b12e79e7cf568c9efb88938`
- truncation_complete_case.csv sha256: `4d672a75340e3e1b9313de639bbce1fde1b7bbabe657a852c71a225f410b2043`
- truncation_crosstab.csv sha256: `565e07bc368dab70ef6f1ff5596c67b8e84fbeaf0f118d3168b9e44b9aec330b`
- robustness_summary.json records the summary.md sha256; summary.md cannot include its own hash.

## Caveats
- Sensitivity analyses, not new confirmatory tests; row-level McNemar remains the primary reported test.
- Cluster bootstrap/permutation results are conditional on the chosen cluster keys; note the `phi4_disclaimer_stress` fallback discrepancy above.
- arm2-transfer is DecisionBank-FT (transfer); baselines are zero-shot; the contrast is transfer vs zero-shot.
- 66 cells are not a random sample; BH/Holm are within-baseline cell families, not across datasets.
- Complete-case subsets can be empty or very small (n=0 cells listed above; e.g. Delvix track4); interpret complete-case deltas only with their reported n.
- Calibration comparisons are descriptive per-cell counts; no pooled claims and no temperature fitting.
