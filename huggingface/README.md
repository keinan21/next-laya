---
license: other
license_name: decisionbank-mixed-research-only
license_link: https://huggingface.co/datasets/jgeuter/DecisionBank
library_name: transformers
tags:
  - decision-making
  - laya
  - nexterabert
  - safetensors
  - custom-code
  - research-only
---

# Next-Laya arm 2 (DecisionBank English, 143.72M)

![Next-Laya banner](docs/figures/hf_banner.jpeg)

Next-Laya is an independent research project exploring a lighter decision model in the style of Laya: a NexteraBERTv2-base encoder plus a 2-layer Laya decision head, trained on English DecisionBank. This checkpoint is arm 2, the full-data DecisionBank run (`results-summary/v2-decisionbank-nextera-full`).

**Status as of 2026-12-29:** research checkpoint published publicly at the user's direction for research transparency; no license clearance is implied. License status is unresolved (mixed-license DecisionBank training corpus including non-commercial and unknown-license sources); see **License and usage**. Phase 2 comparisons were corrected on 2026-12-29 for a label-order evaluation bug in the Laya donor A1/A2 metrics (erratum `docs/06` §14; deterministic CPU recompute from stored probabilities, no GPU rerun). On the DecisionBank English test split, the pre-registered primary test now shows **Laya donor full fine-tuned (Laya-FT) > arm 2 fine-tuned (arm2-FT)** by 3.79 pp (arm2-FT − Laya-FT = -3.79 pp, 95% CI [-4.33, -3.27], n=21,399); arm2-FT remains significantly better on qtype `score` (+3.11 pp) and families `imdb` (+2.05), `j11_llm_router` (+2.52), `prosocial_safety` (+3.68); paired dev replication is unavailable. No claim of SOTA, universal superiority, or leaderboard/"Full score" performance is supported. See **Results** and **Limitations** below.

## Project summary

- **Purpose:** lighter Laya-style decision model. Total parameters **143,719,641 (143.72M)** vs Laya donor (~321.9M), using the Laya 2-layer decision head over a smaller encoder.
- **Architecture:** `RikkaBotan/NexteraBERTv2-base` encoder @ `4c7e93dfc8480cfd9e1d91e8070866242ea0da9c` (128,750,294 params; hidden 768, 20 layers, vocab 50,368) + Laya 2-layer decision head (14,969,347 params). Sequential option layout.
- **Training:** full fine-tune (encoder + head), soft cross-entropy against DecisionBank targets, **213,777 train rows** (full English DecisionBank train pool, 83 unseen families), 2 epochs, seed `20261224`, `MAX_LEN=512`, `HEAD_MAX_LEN=256`, AdamW wd 0.01, cosine schedule with min LR 1e-6, gradient clip 1.0, fp16 autocast, effective batch 64 (micro 8/GPU x 2 GPUs x accum 4), encoder LR 2.5e-5 / head LR 1e-4, 2xT4 DDP.
- **Data:** `jgeuter/DecisionBank` @ `fbeee67758966fe78bfb008b28fc771924c0bc71`, subset `DecisionBank-260k`, English filter `language == "en"` OR (`language is None` AND `family != "j11_multilingual"`) = 250,797 rows. Family-level unseen split: train 213,777 / dev 15,621 / test 21,399.
- **Arm 2 vs arm 1:** the only change from arm 1 was train set size 24,000 -> 213,777 rows. Model, optimizer, LR, seed, lengths, batch, epochs, splits, and evaluation were identical.

## Checkpoint contents

| File | Notes |
|---|---|
| `model.safetensors` | Full fine-tuned state dict (encoder + 2-layer decision head), 287,471,824 bytes. SHA-256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`. |
| `rl_agent_config.json` | Model/training/calibration metadata (encoder, head_layers, max lengths, seed, history, fitted dev temperatures). |
| `encoder/` | NexteraBERTv2-base config and remote modeling code (`config.json`, `configuration_nexterabert_v2.py`, `modeling_nexterabert_v2.py`, `modeling_nexterabert_v2_hf.py`, `loading.py`, `export.py`, `abgm_kernels.py`, `__init__.py`). |
| `tokenizer/` | `tokenizer.json` and `tokenizer_config.json` (NexteraBERTv2 TokenizersBackend; vocab 50,368). |

## Loading notes

This is not a standard `transformers` `AutoModelForSequenceClassification` checkpoint. Loading requires custom code and the upstream `laya` package (`laya.common.DecisionModel` and helpers; installed with `pip install laya`, version 0.7.0 in the recorded Kaggle runs). The `laya` package is not bundled in this checkpoint directory; the project repo's `scripts/fresh_compare.py` has the reference loader `load_laya_checkpoint`. See the project repo docs (`docs/02-arm-decisionbank-nextera-full.md`, `docs/06-sota-hardening-protocol.md`, `results-summary/v2-decisionbank-nextera-full/manifest.json`).

SKETCH (verify against the project repo before relying on it):

```python
import json
from pathlib import Path
import torch
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModel, AutoTokenizer
from safetensors.torch import load_file
from laya.common import DecisionModel

ckpt = Path(snapshot_download("keinan21/next-laya"))
cfg = json.loads((ckpt / "rl_agent_config.json").read_text(encoding="utf-8-sig"))
tokenizer = AutoTokenizer.from_pretrained(str(ckpt / "tokenizer"), trust_remote_code=True)
enc_cfg = AutoConfig.from_pretrained(str(ckpt / "encoder"), trust_remote_code=True)
encoder = AutoModel.from_config(
    enc_cfg, trust_remote_code=True, attn_implementation="eager"
)
model = DecisionModel(encoder, head_layers=int(cfg.get("head_layers", 2))).float()
model.load_state_dict(load_file(str(ckpt / "model.safetensors")), strict=True)
model.eval()
```

Notes:

- `trust_remote_code=True` is required for the NexteraBERTv2 remote encoder code. Review `encoder/*.py` before executing it.
- On T4 GPUs the reference loader disables the encoder's FlexAttention/Triton path (`HAS_FLEX_ATTENTION=False`, SDPA fallback) because the compiled FlexAttention kernel failed with an out-of-resources error on T4. The reference loader uses `attn_implementation="eager"` as well.
- `rl_agent_config.json` also contains temperature-scaling values fitted on the DecisionBank dev split (`temperature` per qtype and `temperature_by_options`). These are offered as secondary/calibrated outputs only; do not treat them as validated for new domains.
- The model expects Laya-style sequence rendering and soft targets (see `docs/03-fresh-comparison-protocol.md` for the exact 512-token arena and head/state budget semantics).

## Results

All numbers below are as reported in the project repo as of 2026-12-29. Metrics are computed from raw model probabilities unless marked calibrated. `before` = pretrained encoder with randomly initialized head (diagnostic only, not a trained baseline).

### Summary of findings and cross-model accuracy comparison

Consolidated summary of the findings detailed in the sections below; same
numbers, regimes, and caveats. **Reading caveat:** all numbers are from
corrected committed artifacts; regimes differ (zero-shot vs fine-tune;
`arm2-transfer`/`arm2-ft` is DecisionBank fine-tuned, A2 is Laya donor
fine-tuned); **no cross-dataset pooling**; **single seed**; A1/A2 metrics were
label-order corrected (`docs/06` §14, erratum); arm2 per-row dev artifact is
absent (`unavailable_no_arm2_dev_per_row`).

**DecisionBank test (n=21,399), accuracy by slice:**

| Slice | n | A1 zero-shot | A2 Laya-FT | arm2-FT | Winner |
|---|---:|---:|---:|---:|---|
| overall | 21,399 | 0.4906 | 0.8026 | 0.7646 | Laya-FT |
| qtype choice | 9,198 | 0.5527 | 0.8890 | 0.8503 | Laya-FT |
| qtype score | 5,860 | 0.2206 | 0.5899 | 0.6210 | arm2-FT |
| qtype noul | 6,341 | 0.6501 | 0.8737 | 0.7731 | Laya-FT |
| family boolq | 2,094 | 0.9513 | 0.8744 | 0.5898 | A1 zs |
| family helpsteer3_pref | 2,094 | 0.1977 | 0.4589 | 0.4145 | Laya-FT |
| family imdb | 2,094 | 0.8395 | 0.8988 | 0.9193 | arm2-FT |
| family j11_llm_router | 8,835 | 0.3510 | 0.8910 | 0.9162 | arm2-FT |
| family mnli | 2,094 | 0.7053 | 0.8214 | 0.6017 | Laya-FT |
| family prosocial_safety | 2,094 | 0.3372 | 0.3926 | 0.4293 | arm2-FT |
| family rules_boolean | 2,094 | 0.5019 | 0.9962 | 0.9933 | Laya-FT (ns) |

Primary endpoint: arm2−Laya = **-3.79 pp**, 95% CI [-4.33, -3.27],
b=1,260/c=2,072, p=2.85e-45. Dev descriptive (unpaired): A1 0.4987, A2 0.6723,
arm2-FT scalar 0.6374. ECE: A2 0.0345, A1 0.1892. Test truncation: A1 33.83%,
arm2 reference 33.21%; complete-case delta -5.92 pp (n=14,099, p=4.05e-65);
cluster 19,176 clusters delta -3.79 pp CI [-4.35, -3.25], p_perm≈5e-5.

**Fresh v3 arena (29,194 labeled rows, 66 cells), per-dataset micro accuracy:**

| Dataset | n | arm2-transfer | laya-zs | julia-zs | bekko-zs | Best |
|---|---:|---:|---:|---:|---:|---|
| chris0035_enterprise | 1,855 | 0.6356 | 0.5472 | 0.5741 | 0.6496 | bekko |
| decisiongator | 4,346 | 0.6875 | 0.5957 | 0.5154 | 0.5676 | arm2-transfer |
| delvix_cyber | 14,538 | 0.3617 | 0.3307 | 0.3752 | 0.3911 | bekko |
| liveqa_moderation | 1,000 | 0.6270 | 0.3440 | 0.3150 | 0.4290 | arm2-transfer |
| tamarillo_refusal | 5,065 | 0.6746 | 0.5179 | 0.4956 | 0.5019 | arm2-transfer |
| tamarillo_routing | 2,390 | 0.5067 | 0.3008 | 0.4577 | 0.4707 | arm2-transfer |

Overall descriptive micro/macro: arm2-transfer 0.5029/0.5582, bekko
0.4608/0.5150, julia 0.4343/0.4521, laya 0.4144/0.4583. Paired cells vs laya:
47 W / 3 T / 16 L (BH significant 35: 30+/5-; Holm 32: 28+/4-); vs julia
47/0/19 (BH 41: 31+/10-; Holm 30: 25+/5-); vs bekko 37/7/22 (BH 23: 17+/6-;
Holm 18: 14+/4-). Regimes are mixed (arm2-transfer fine-tuned vs the others
zero-shot); no pooled claim.

**FT v3 key test/OOD cells (12 runs complete, 2×T4, 10,612 eval rows):**

| Cell | n | arm2-ft | laya-ft | julia-ft | bekko-ft | Best |
|---|---:|---:|---:|---:|---:|---|
| decisiongator test/yes_no | 480 | 0.7438 | 0.6708 | 0.5646 | 0.7083 | arm2-ft |
| decisiongator test/choices | 80 | 0.7250 | 0.6125 | 0.4750 | 0.6625 | arm2-ft |
| routing phi4_ood_test | 334 | 0.9820 | 0.9491 | 0.9671 | 0.9581 | arm2-ft |
| refusal phi4_disclaimer_stress | 252 | 0.7421 | 0.9881 | 0.6548 | 0.7857 | laya-ft |

Validation/synthetic cells note: decisiongator val/yes_no 352 (arm2 0.7727 /
laya 0.7045 / julia 0.5795 / bekko 0.7273), val/choices 34 (arm2 0.6176 /
laya 0.6176 / julia 0.3824 / bekko 0.6471); routing val (414) and refusal
synth_stress_test (534)/synth_val (173) are all 1.0000. Paired (BH per
dataset): decisiongator vs laya 2/4, vs julia 4/4, vs bekko 0/4; routing vs
laya phi4 +3.29 pp q=0.0148 (vs julia/bekko 0/2); refusal vs laya phi4 -24.60
pp q=1.8e-16 (regression), vs julia phi4 +8.73 pp q=0.0078, vs bekko 0/3.
Adaptation vs arm2-transfer (descriptive): routing +48.8 pp; refusal phi4
-10.32 pp. Truncation routing: arm2 37/748, laya 33, julia 29, bekko 4.

**JEV Decision Index (not accuracy):** public decision_index 1.61, coverage
0.5078, 43 benchmarks, 0 errors; not a Full score/SOTA; mandatory frozen-suite
SGD disclosure (`SGD/SGD-X†`) in the JEV section below.

**Hardening findings:**

- Label-order erratum for A1/A2 flips the direction of the primary endpoint;
  pre-correction artifacts archived (`_archive_pre_label_fix/`) and raw logs
  retained as an audit trail.
- FT v2 failure (3 Laya `eval_failed` cells, `act_costs` bug) fixed; v3 12/12
  complete is used.
- JEV v1-v3 were infrastructure ERRORs, not results; v4 is the first valid run.
- Release hygiene: 111 tests, MANIFEST 353 files, Gate 3 release commit
  `fb60413`; license unresolved (NOTICE only, no LICENSE), HF upload public at
  the user's direction override.
- Limitations: single seed, ~33% truncation, dev replication unavailable,
  37.48% of JEV scored requests `unsupported` (coverage 0.5078).

### DecisionBank English (family-unseen dev/test)

From `docs/02-arm-decisionbank-nextera-full.md`:

| Split | Stage | n | Loss | Accuracy | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|
| dev | before (random head) | 15,621 | 1.1040 | 0.3625 | 0.0261 | 0.5145 |
| dev | arm 2 raw | 15,621 | 0.8310 | 0.6374 | 0.0835 | 0.3417 |
| dev | arm 2 calibrated (temp fit on dev) | 15,621 | 0.7877 | 0.6374 | 0.0321 | 0.3247 |
| test | before (random head) | 21,399 | 1.1589 | 0.3399 | 0.0254 | 0.5585 |
| test | arm 2 raw | 21,399 | 0.5659 | **0.7646** | 0.0397 | 0.2217 |
| test | arm 2 calibrated (temp fit on dev) | 21,399 | **0.5596** | **0.7646** | 0.0399 | **0.2152** |

Arm 1 -> arm 2 improvement (raw, same splits/protocol):

| Split | Metric | Arm 1 | Arm 2 | Delta |
|---|---|---:|---:|---:|
| dev | accuracy | 0.5638 | 0.6374 | +7.36 pp |
| dev | loss | 0.9152 | 0.8310 | -0.0842 |
| test | accuracy | 0.6662 | 0.7646 | +9.84 pp |
| test | loss | 0.7322 | 0.5659 | -0.1663 |
| test | Brier | 0.3235 | 0.2217 | -0.1018 |

Negative findings on DecisionBank (must be read with the table):

- dev `commands` accuracy regressed 0.5091 -> 0.4575 (-5.16 pp), raw Brier 0.4817 -> 0.5931.
- test `helpsteer3_pref` -3.92 pp (0.4537 -> 0.4145); test `prosocial_safety` -0.34 pp (0.4327 -> 0.4293).
- test `boolq` accuracy improved (+8.12 pp) but raw loss/ECE/Brier worsened (0.7027/0.0259/0.4627 -> 0.7654/0.1036/0.4859).
- dev raw ECE worsened 0.0708 -> 0.0835; calibration fitted on dev slightly worsened test ECE (0.0397 -> 0.0399) and was inconsistent per qtype/family (e.g. `score` ECE 0.0524 -> 0.0704).
- `score` remains the weakest qtype (test accuracy 0.6210; 51.96% of test score rows truncated).
- Truncation at 512/256 tokens: train 15.02% (32,109 / 213,777), dev 19.29% (3,013 / 15,621), test 33.21% (7,107 / 21,399); test `score` 51.96%.
- A Laya donor baseline is complete (A1 zero-shot and A2 full fine-tune; metrics corrected 2026-12-29 for a label-order bug, erratum `docs/06` §14); see the next subsection. After correction, Laya-FT/A2 is significantly better than arm2-FT overall on test (arm2-FT − Laya-FT = -3.79 pp), while arm2-FT remains better on several slices; paired dev replication is unavailable.

### Laya donor DecisionBank — A1 zero-shot and A2 full fine-tune (primary endpoint)

Protocol: `docs/06-sota-hardening-protocol.md` §4; artifacts:
`results-summary/v4-laya-donor-decisionbank/`. Same DecisionBank English split
(dev 15,621 / test 21,399), raw probabilities without temperature scaling, 2xT4
proof for every run (rank 0/1 device 0/1; A1 peak 1786.6/1783.1 MB).

| Split | n | A1 zero-shot acc | A2 (Laya-FT) acc | arm2-FT acc |
|---|---:|---:|---:|---:|
| dev | 15,621 | 0.4987 | 0.6723 | 0.6374 (published scalar; no per-row dev artifact) |
| test | 21,399 | 0.4906 | 0.8026 | 0.7646 |

**Label-order correction (2026-12-29, erratum `docs/06` §14).** Oracle Gate 2
blocked A1/A2 because the evaluator used the dataset option `label` index as
gold; for `noul`, the internal Laya target order is `false/true` while the
dataset option order is `true/false`, so `correct`, `p_gold`, `accuracy`, `ECE`,
and `brier_top1` were wrong for `noul` rows. The reference semantics (notebook
02 `prob_stats`) are `gold = argmax(target)`, `p_gold = sum(p * target)`,
`correct = (pred == gold)`. Metrics were recomputed deterministically on CPU
from stored probabilities plus SHA256-verified dataset rows (37,020 rows; all
stored `loss` values matched reconstructed targets with max diff 0.0; all
12,311 `noul` rows have option order `(True, False)` with `gold = 1 - label`;
21,399/21,399 test rows match arm2-FT `correct_after_raw`). No GPU rerun.
Pre-correction artifacts are archived in `_archive_pre_label_fix/`; raw GPU logs
retain pre-fix printed metrics as an audit trail.

**Primary pre-registered endpoint (test, n=21,399, exact two-sided paired
McNemar):** arm2-FT correct 16,362 vs Laya-FT 17,174; **delta -3.7946 pp**
(arm2-FT − Laya-FT); 95% paired bootstrap CI (4,000 reps, seed `20261228`)
**[-4.3274, -3.2711] pp**; discordant `b_arm2_only=1,260`,
`c_laya_only=2,072`; `p_exact=2.8491e-45`. `claim_allowed=true`. **Direction
flips after correction: Laya-FT/A2 is significantly more accurate than arm2-FT
overall on test.**

**Honest per-slice results (all reported; BH and Holm within family):**
arm2-FT is significantly better on qtype `score` (+3.1058 pp) and families
`imdb` (+2.0535), `j11_llm_router` (+2.5241), `prosocial_safety` (+3.6772);
Laya-FT is significantly better on qtype `choice` (-3.8704 pp), `noul`
(-10.0615 pp), and families `boolq` (-28.4623), `helpsteer3_pref` (-4.4413),
`mnli` (-21.9675); `rules_boolean` is not significant (-0.2865 pp, p=0.263).

**Dev replication: `unavailable_no_arm2_dev_per_row`.** No arm2-FT per-row dev
artifact exists; no dev p-values are emitted (absence is not evidence of zero
effect). Descriptive only: A2 dev 0.6723 vs arm2-FT published scalar 0.6374
(A2 +3.49 pp, unpaired).

**Sensitivity (not a replacement for primary):** complete-case truncation
(neither row truncated) n=14,099, delta -5.9153 pp (p=4.05e-65); truncation
crosstab test both=7,047, arm2-only=60, Laya-only=193, neither=14,099; cluster
sign-flip `group_id` (19,176 clusters, 0 missing) delta -3.7946 pp, CI
[-4.3542, -3.2495], `p_perm=4.99975e-05` (20,000+1 Monte Carlo floor). A1
zero-shot vs arm2-FT is descriptive only (different regimes): test +27.40 pp
(arm2 16,362 vs A1 10,499 correct; no p-value), dev +13.87 pp; A1 vs A2
descriptive: test +31.19 pp, dev +17.36 pp.

### Fresh v3 fine-tuned runs (RUN_FT v3; 12/12 complete)

Kernel `next-laya-fresh-ft` v3 (seed `20261224`, 2xT4 proofs all 12 runs, 0
skip / 0 error): 12 runs `{decisiongator, routing, refusal} x {arm2, laya,
julia, bekko}`, 2,653 eval rows/model (10,612 total), 27 primary tests in 9
locked per-dataset x baseline families (sizes 4/2/3; **no cross-dataset
pooling**). v2 archive remains; 3 Laya cells had `eval_failed` due to an
`act_costs` bug fixed before v3.

- decisiongator vs Laya: 2/4 BH-significant (test/yes_no +7.292 pp q=0.0302;
  validation/yes_no +6.818 pp q=0.0473); vs Julia 4/4; vs Bekko 0/4.
- routing vs Laya: `phi4_ood_test` +3.293 pp q=0.0148 (validation tie); vs
  Julia/Bekko 0/2.
- refusal vs Laya: **regression** -24.603 pp on `phi4_disclaimer_stress`
  (q=1.8e-16); vs Julia +8.730 pp q=0.0078; vs Bekko 0/3.
- Descriptive adaptation vs `arm2-transfer`: routing +48.8 pp; refusal
  `phi4_disclaimer_stress` -10.317 pp (descriptive only; no p-value).
  Truncation routing: arm2 37/748, Laya 33, Julia 29, Bekko 4; other datasets 0.

No claim beyond these per-cell results; no pooled claim.

### Fresh v3 arena (arm2-transfer vs zero-shot baselines)

From `docs/04-fresh-comparison-results.md`, `docs/05-statistical-analysis.md`, and `results-summary/v3-fresh-compare/stats/summary.json`. Protocol: `docs/03-fresh-comparison-protocol.md`; 6 datasets, 66 dataset x split x task cells, 29,284 rows (29,194 labeled), 512-token arena, raw probabilities, 0 skips / 0 errors.

**Regime warning:** here `arm2-transfer` is the DecisionBank fine-tuned checkpoint (transfer); `laya-zs`, `julia-zs`, and `bekko-zs` are zero-shot baselines. The comparison mixes transfer and zero-shot and cannot isolate architecture quality.

Paired cell comparison (accuracy, 66 cells each):

| Comparison | Arm 2 wins | Ties | Arm 2 loses | BH-significant cells (pos / neg) | Holm-significant cells (pos / neg) | Median delta | Mean delta |
|---|---:|---:|---:|---|---|---:|---:|
| arm2-transfer vs `laya-zs` | 47 | 3 | 16 | 35 (30 / 5) | 32 (28 / 4) | +9.39 pp | +9.99 pp |
| arm2-transfer vs `julia-zs` | 47 | 0 | 19 | 41 (31 / 10) | 30 (25 / 5) | +10.59 pp | +10.61 pp |
| arm2-transfer vs `bekko-zs` | 37 | 7 | 22 | 23 (17 / 6) | 18 (14 / 4) | +1.93 pp | +4.32 pp |

Statistical test: two-sided exact McNemar per cell, Benjamini-Hochberg q within each 66-cell baseline family (Holm also reported). Global over 198 tests: 99 significant by BH (79 positive, 20 negative).

Descriptive micro accuracy over all 29,194 labeled rows (pooled across datasets; **descriptive only, no pooled claim is permitted by the protocol**; 95% CI from cluster bootstrap over cells, seed 20261228):

| Model | Regime | Params (M) | Micro accuracy | Macro cell accuracy | 95% CI (micro) |
|---|---|---:|---:|---:|---|
| arm2-transfer | DecisionBank-FT (transfer) | 143.72 | 0.5029 | 0.5582 | 0.4111 - 0.5844 |
| laya-zs | zero-shot | 321.9 | 0.4144 | 0.4583 | 0.3343 - 0.4781 |
| julia-zs | zero-shot | 144.29 | 0.4343 | 0.4521 | 0.3501 - 0.5101 |
| bekko-zs | zero-shot | 68.0 | 0.4608 | 0.5150 | 0.3763 - 0.5418 |

Per-dataset micro accuracy (descriptive within dataset):

| Dataset | n rows | n cells | arm2-transfer | laya-zs | julia-zs | bekko-zs |
|---|---:|---:|---:|---:|---:|---:|
| chris0035_enterprise | 1,855 | 24 | 0.6356 | 0.5472 | 0.5741 | **0.6496** |
| decisiongator | 4,346 | 8 | **0.6875** | 0.5957 | 0.5154 | 0.5676 |
| delvix_cyber | 14,538 | 22 | 0.3617 | 0.3307 | 0.3752 | **0.3911** |
| liveqa_moderation | 1,000 | 5 | **0.6270** | 0.3440 | 0.3150 | 0.4290 |
| tamarillo_refusal | 5,065 | 4 | **0.6746** | 0.5179 | 0.4956 | 0.5019 |
| tamarillo_routing | 2,390 | 3 | **0.5067** | 0.3008 | 0.4577 | 0.4707 |

Arm 2 does not lead on Chris0035 (Bekko ahead) or Delvix (Bekko, then Julia, ahead). Best-model count per cell: arm2-transfer 33/66, bekko-zs 16, laya-zs 11, julia-zs 6. These counts assign ties to arm2-transfer; 4 cells are tied (Chris0035 `d2_dev`/`d2_heldout` T1: three-way tie arm2-transfer/laya-zs/bekko-zs; `d2_dev`/`d2_heldout` T6: two-way tie arm2-transfer/bekko-zs). Counting every tied model as best (any-best, overlapping) gives arm2-transfer 33, bekko-zs 20, laya-zs 13, julia-zs 6; fractional 1/k credit per tied cell gives 30.67 / 17.67 / 11.67 / 6.

Largest regressions of arm 2 (BH-significant):

| Dataset / split / task | Arm 2 | Baseline | Delta | Baseline |
|---|---:|---:|---:|---|
| delvix_cyber / track1 / recommended_action | 0.0992 | 0.3619 | -26.26 pp | laya-zs |
| delvix_cyber / track2 / recommended_action | 0.1200 | 0.3733 | -25.33 pp | laya-zs |
| delvix_cyber / track2 / needs_human_approval | 0.4233 | 0.5933 | -17.00 pp | laya-zs |
| delvix_cyber / track3 / soar_playbook | 0.1433 | 0.2667 | -12.33 pp | laya-zs |
| delvix_cyber / track1 / needs_human_approval | 0.4522 | 0.5674 | -11.53 pp | laya-zs |
| delvix_cyber / track1 / has_prompt_injection | 0.3036 | 0.8717 | -56.80 pp | julia-zs |
| delvix_cyber / track2 / has_prompt_injection | 0.2767 | 0.8567 | -58.00 pp | julia-zs |
| delvix_cyber / track1 / has_prompt_injection | 0.3036 | 0.8865 | -58.29 pp | bekko-zs |
| chris0035_enterprise / d2_dev / T5 | 0.1250 | 0.4464 | -32.14 pp | julia-zs |
| chris0035_enterprise / d2_dev / T5 | 0.1250 | 0.3571 | -23.21 pp | bekko-zs |

Truncation in the fresh v3 arena (all 29,284 rows including unlabeled):

| Model | Truncated rows | % |
|---|---:|---:|
| arm2-transfer | 4,155 | 14.19 |
| laya-zs | 3,641 | 12.43 |
| julia-zs | 2,741 | 9.36 |
| bekko-zs | 44 | 0.15 |

### JEV Decision Index public suite 0.3 — JEV v4 (zero-shot, as-scored on frozen suite)

Protocol: `docs/06-sota-hardening-protocol.md` §9 and §13; artifacts:
`results-summary/v5-jev-decision-index/`. Zero-shot evaluation only of the
frozen checkpoint (`keinan21/next-laya` @
`11c55a83a8f7c8552911e27071a0be7d75eac527`, weights sha256 `85f24b4c...`) on
the **public suite 0.3 only**; no training/gradients/optimizer, no text
generation, no `--upload`, no leaderboard/private suite, no `--fresh`. The
adapter never truncates or filters options; requests that exceed model caps are
raised as `Unsupported` (which the scorer counts as wrong). Kit pin
`9eb2dbe2...` (pre-fix v0.3 commit); suite rebuilt byte-identically. Kernel
`next-laya-jev-decision-index` v4 COMPLETE 2026-12-29 12:52:14 UTC; 2xT4 proof
(`world_size=2`, `device_count=2`, rank 0/1 device 0/1 Tesla T4, 70,310 rows
each, peak 1091.8/1091.1 MB; merged 140,620 rows verified). JEV v1-v3 were
infrastructure ERRORs, not results; v4 is the first valid run.

**Mandatory frozen-suite disclosure (docs/06 §13) — read with the results.**
The frozen Decision Index 0.3 suite contains a known SGD builder defect
(upstream issue #274; fixed after the freeze in commit `2d7791c`): in
`SGD-service-given-intent`, `state.history` is aliased and serialized with
future turns, contradicting the row prompt and leaking information after the
target turn. We report the unmodified frozen suite byte-identically rebuilt
from pre-fix kit commit `9eb2dbe...` (the official HF suite artifacts are not
publicly accessible). The SGD subset is therefore **not a leakage-free measure
and may overstate that family**. In this run all 2,500 `SGD/SGD-X†` requests
are `unsupported` (0 answered) and the benchmark is shown but not counted in
the 37-benchmark index; the defect is still disclosed because the frozen suite
is the shared benchmark. Aggregate scores are **as-scored on the frozen
suite** and must not be read as clean-suite estimates or used for
SOTA/clean-suite superiority claims; they are comparable only to other runs on
the same frozen suite. **Not a Full score.**

| Metric | Value |
|---|---:|
| Public decision_index 0.3 (`balanced_skill`) | **1.61** |
| Raw index (`balanced_raw`) | 18.31 |
| Breadth skill | 1.56 |
| Coverage | 0.5078 |
| Completed / complete | 140.178 / true |
| Counts (scoring) | ok 87.640; unsupported 52.538 |
| Benchmarks | 43 (37 in index + 6 shown, not counted) |

Benchmarks with 0 answered (9 of 43; 7 in index + 2 shown; full 43-row table
with `†` on SGD is in `results-summary/v5-jev-decision-index/jev-summary.md`):

| ID | Dataset | Requests | Answered | Unsupported | In index |
|---:|---|---:|---:|---:|---|
| 3 | API-Bank | 508 | 0 | 508 | yes |
| 4 | BANKING77 | 3080 | 0 | 3080 | yes |
| 5 | CLINC150+OOS | 5500 | 0 | 5500 | yes |
| 6 | RouterBench | 10000 | 0 | 10000 | no (shown) |
| 9 | Home appliance simulator | 88 | 0 | 88 | yes |
| 10 | SGD/SGD-X† | 2500 | 0 | 2500 | no (shown) |
| 22 | POP909-CL | 2000 | 0 | 2000 | yes |
| 32 | MuSR | 752 | 0 | 752 | yes |
| 50 | Habermas Machine | 1676 | 0 | 1676 | yes |

**Limits of this result:** as-scored frozen suite only; not Full score (public
index is 20% of Full; the private 80% is not run); not SOTA and not a
clean-suite claim; `unsupported` counts as wrong and 37.48% of scored rows are
`unsupported` (52,538/140,178), so the index is strongly coverage-driven;
external exploratory/post-hoc evaluation (`docs/06` §9), not a pre-registered
primary endpoint. Reconciliation: merged engine has 140,620 rows (87,655 ok /
52,965 unsupported); scoring excludes 442 suite-excluded rows, giving official
`completed=140,178` (87,640 ok / 52,538 unsupported), 0 errors/abstain/pending.

## Limitations and caveats (current as of 2026-12-29)

- **Laya donor baseline is complete; after the 2026-12-29 label-order correction (erratum `docs/06` §14), Laya-FT/A2 is significantly better than arm2-FT overall on test.** A1 (zero-shot; descriptive only) and A2 (full fine-tune) ran on the same DecisionBank English split; the pre-registered primary test now shows arm2-FT − Laya-FT = -3.79 pp (95% CI [-4.33, -3.27], n=21,399), i.e., Laya-FT > arm2-FT overall. arm2-FT remains significantly better on qtype `score` (+3.11 pp) and families `imdb` (+2.05), `j11_llm_router` (+2.52), `prosocial_safety` (+3.68); Laya-FT is better on `choice` (-3.87), `noul` (-10.06), `boolq` (-28.46), `helpsteer3_pref` (-4.44), `mnli` (-21.97); `rules_boolean` is not significant; paired dev replication is unavailable (`unavailable_no_arm2_dev_per_row`); single seed. Do not read this as a uniform arm2-FT win.
- **Fresh v3 confound:** `arm2-transfer` is DecisionBank fine-tuned (transfer), while `laya-zs`, `julia-zs`, `bekko-zs` are zero-shot. Results measure practical position, not isolated model/architecture quality.
- **`RUN_FT` v3 target fine-tuning is complete (12/12)** but claims are per-cell only: no cross-dataset pooling. Regressions are reported (e.g., refusal `phi4_disclaimer_stress` -24.603 pp vs Laya-FT, q=1.8e-16); v2 archive had 3 Laya `eval_failed` cells due to a fixed `act_costs` bug; statistics use v3.
- **Truncation:** 33.21% of arm 2 DecisionBank test rows and 51.96% of test `score` rows are truncated at 512/256 tokens; Laya donor A1/A2 truncation is 33.83% test / 19.60% dev; fresh-arena truncation for arm 2 is 14.19%. Numbers are under this truncated protocol; complete-case sensitivity preserves the direction of the corrected primary result (arm2-FT − Laya-FT = -5.92 pp, n=14,099).
- **Single seed:** DecisionBank training used seed `20261224` only. No multi-seed variance estimate exists yet (planned seeds 20261225, 20261226).
- **Clustered rows / post-hoc tests:** rows within fresh cells share questions/state variants, so McNemar p-values may be anti-conservative; BH/Holm are post-hoc; the 6 datasets are not a random sample.
- **Calibration does not transfer cleanly:** dev-fitted temperatures help overall Brier on DecisionBank test but slightly worsen test ECE and do not generalize per family/qtype.
- **Metrics are per cell, not pooled:** pooled micro accuracy is descriptive only; no cross-dataset pooled claim is supported.
- **Frozen-suite SGD defect (JEV, mandatory disclosure):** the frozen Decision Index 0.3 suite retains the historical `SGD-service-given-intent` builder aliasing defect (`state.history` includes future turns, contradicting the prompt; upstream issue #274), fixed upstream only after the freeze (`2d7791c`). The suite was rebuilt byte-identically from pre-fix kit commit `9eb2dbe...` because the official HF suite artifacts are not publicly accessible. The SGD subset is not leakage-free and may overstate that family; all 2,500 `SGD/SGD-X†` requests are `unsupported` (0 answered, shown not counted in the 37-benchmark index). JEV scores are **as-scored on the frozen suite only**, not Full score, not a clean-suite/SOTA claim, and not comparable across suite versions; no ad-hoc rescoring is used as a primary result. `unsupported` counts as wrong (37.48% of scored rows; 0 answered on 9 benchmarks), and JEV is exploratory/post-hoc external evaluation (`docs/06` §9), zero-shot only with no text generation.
- **Addendum:** `docs/06-sota-hardening-protocol.md` locks cluster-robust sensitivity, truncation sensitivity, selective-risk/calibration analysis, regression diagnostics, Laya donor (`§4`), `RUN_FT` (`§5`), and JEV (`§9`, `§13`). Sensitivities are in `docs/05-statistical-analysis.md`; Phase 2 results are in `docs/07-phase2-results.md`. Laya donor A1/A2 (metrics corrected 2026-12-29, erratum `docs/06` §14), `RUN_FT` v3, and JEV v4 are now complete and reported above.

## Project links

- Kaggle kernels (private unless noted): `muhammadyusufsintara/next-laya-fresh-ft` (RUN_FT v3), `muhammadyusufsintara/next-laya-laya-donor-a1`, `muhammadyusufsintara/next-laya-laya-donor-a2` (v3), `muhammadyusufsintara/next-laya-jev-decision-index` (v4); full list with dataset and HF URLs in the project repo `docs/kaggle-links.md`.
- Repo docs: `docs/06-sota-hardening-protocol.md`, `docs/07-phase2-results.md`, `docs/kaggle-links.md`, `results-summary/`, `NOTICE.md` (project repo only, not uploaded here).

## License and usage

- **Weights license status: `other` / research-only pending clearance.** The checkpoint is a derivative of a mixed-license training corpus. `jgeuter/DecisionBank` (revision `fbeee67758966fe78bfb008b28fc771924c0bc71`) is labelled `license: other`, `license_name: mixed`. Its dataset card states: *"The rows keep the terms of their sources. ... Several sources restrict use. **Do not use this data commercially.**"* It lists non-commercial sources (CC BY-NC 4.0: ToxicChat, customer-support-tickets, ChaosNLI), research-use-only sources (RACE, MS MARCO, Microsoft WikiQA, dair-ai/emotion, Mind2Web, SuperGLUE COPA/WiC/MultiRC), copyleft/share-alike sources (FEVER, SNLI, BoolQ, ARC, DBpedia), no-licence-stated sources (e.g. AG News, Yahoo Answers, SST-2, SST-5, tweet_eval, SMS spam, Enron spam, OpenBookQA, HellaSwag, PIQA, SHP, MASSIVE and others), and other-terms sources (IMDB, Yelp, Amazon reviews, GLUE QQP). The card offers `source_license` filtering for permissive rows only. It neither grants nor prohibits redistribution of derived model weights; **public redistribution of these weights is not cleared**. See the license breakdown in `results-summary/v2-decisionbank-nextera-full/manifest.json` (includes `unknown`, `cc-by-nc-4.0`, research-only and non-commercial rows).
- Base encoder `RikkaBotan/NexteraBERTv2-base` is MIT; Laya donor model and `laya` package (`convaiinnovations/laya-multilingual`) are Apache-2.0. Those upstream licenses do not override the DecisionBank training-data restrictions on this fine-tuned checkpoint.
- Published publicly **at the user's direction** for research and evaluation transparency; **no license clearance is implied**, and the checkpoint is **not cleared for commercial use or redistribution**; downstream use must comply with DecisionBank and upstream model/dataset terms. A license audit found mixed/unknown/non-commercial subsets and no explicit permission for derived-weight redistribution (see `docs/06-sota-hardening-protocol.md` §7, the DecisionBank dataset card, and the project repo `NOTICE.md` — the NOTICE file lives in the project repo, not in this model repo). No warranty of any kind; use at your own risk.

## Citation and acknowledgments

No paper, DOI, or arXiv identifier exists for Next-Laya; do not cite one. If you reference this project, cite the project repo documentation (`docs/01`–`docs/06`, `results-summary/`). Upstream components to credit:

- Dataset: `jgeuter/DecisionBank` (revision `fbeee67758966fe78bfb008b28fc771924c0bc71`, subset `DecisionBank-260k`).
- Encoder: `RikkaBotan/NexteraBERTv2-base` (revision `4c7e93dfc8480cfd9e1d91e8070866242ea0da9c`, MIT).
- Head/architecture donor: `convaiinnovations/laya-multilingual` (revision `d271d5625fc09acfb6e28398584275fdbec9134f`, Apache-2.0).
- Fresh-arena comparison models and datasets: `SupersonicLabs/Julia-1`, `hotchpotch/bekko-system-one-v0-68m`; `freeideas/DecisionGator-yes-no`, `Tamarillo/prompt-routing-complexity-2026`, `Tamarillo/refusal-compliance-corpus-2026`, `Chris0035/decision-models-benchmark`, `DelvixAI/Delvix-Cyber-Decision-Benchmark`, `vongole83/live-qa-moderation` (see `docs/03` for pinned revisions and licenses).
