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

# Next-Laya (DecisionBank English, 143.72M)

![Next-Laya banner](docs/figures/hf_banner.jpeg)

Next-Laya is an experimental decision model that asks a simple question: **how well can a smaller model compete with Laya on English decision tasks?** It combines a `RikkaBotan/NexteraBERTv2-base` encoder (128.75M parameters) with Laya's 2-layer decision head, for **143,719,641 parameters (143.72M)** — about 45% of Laya's size (321.9M) — and is fully fine-tuned on English DecisionBank (213,777 training rows).

**Status: Phase 2 complete.** This checkpoint is published **publicly at the user's direction** for research transparency; **no license clearance is implied**. License status is unresolved (mixed-license DecisionBank corpus including non-commercial and unknown-license sources), so the weights are **research-only pending clearance**. See **License and usage** below.

## Results

All numbers below come from completed, validated runs and use the corrected label-order metrics. Full tables and statistics, including the exact significance test and its caveats, are in the collapsible appendix at the end.

### 1. DecisionBank overall accuracy

![DecisionBank test accuracy: Laya zero-shot 49.1%, Next-Laya 24,000 training rows 66.6%, Next-Laya 213,777 training rows 76.5%, Laya full fine-tune 80.3%](docs/figures/plain_decisionbank_overall.png)

*Figure 1. Accuracy on 21,399 English DecisionBank test questions. Longer bars mean more correct answers.*

Training on 24,000 rows gave 66.62%; using the full 213,777-row training set raised accuracy to **76.46%** (+9.84 percentage points). The model remains **3.79 percentage points behind** fully fine-tuned Laya (80.26%), which is about 2.24× larger. Laya is clearly ahead overall, while Next-Laya remains ahead on several slices shown below.

### 2. Where Next-Laya does better and where Laya does

![DecisionBank accuracy by question type and source dataset: Next-Laya 213,777 training rows vs full fine-tune Laya](docs/figures/plain_decisionbank_slices.png)

*Figure 2. Test accuracy by slice. Every difference shown is statistically significant except Rules boolean, where the gap is very small.*

Next-Laya is better on `score` questions (62.1% vs 59.0%) and on the IMDb, J11 LLM router, and Prosocial safety source datasets. Fine-tuned Laya is better on choice questions, yes/no (`noul`) questions, and on BoolQ, HelpSteer3 preference, and MNLI. Rules boolean is essentially tied (99.3% vs 99.6%) and the difference is not significant.

### 3. Moving to new datasets without extra training

![Fresh arena accuracy by dataset: Next-Laya fine-tuned on DecisionBank vs zero-shot Laya, Julia 1, and Bekko](docs/figures/plain_fresh_arena.png)

*Figure 3. Accuracy on six new decision datasets (29,194 labeled rows). Next-Laya was already fine-tuned on DecisionBank while the other three models were zero-shot; this is a practical comparison, not an equal-training architecture comparison.*

Next-Laya has the highest accuracy on four of six datasets: DecisionGator (68.8%), LiveQA moderation (62.7%), Tamarillo refusal (67.5%), and Tamarillo routing (50.7%). Bekko is highest on Chris0035 Enterprise (65.0%) and Delvix Cyber (39.1%). Delvix Cyber is the hardest dataset for every model (33–39%). Per-dataset numbers are descriptive; no pooled cross-dataset claim is made.

### 4. Fine-tuned on three new arenas

![Key test results after fine-tuning on DecisionGator, routing, and refusal for Next-Laya, Laya, Julia 1, and Bekko](docs/figures/plain_finetuned_cells.png)

*Figure 4. Key test cells after all four models were fine-tuned on the same three arenas (12 complete runs, 10,612 evaluation rows). Other routing and refusal cells (validation and synthetic) reached 100% for all four models.*

With equal fine-tuning, Next-Laya has the highest score on DecisionGator test/yes-no (74.4%), DecisionGator test/choices (72.5%), and routing phi4 OOD (98.2%). However, on the refusal phi4 disclaimer stress test, Laya reaches **98.8%** while Next-Laya drops to **74.2%** — a 24.6 percentage-point regression. This is a real weakness and must be read together with the wins. Claims are per cell only; there is no cross-dataset pooling.

### 5. External JEV Decision Index

![Breakdown of 140,178 JEV requests: 87,640 answered, 52,538 unsupported](docs/figures/plain_jev_coverage.png)

*Figure 5. What happened to the 140,178 scored requests on the public JEV Decision Index 0.3 suite.*

This is **zero-shot evaluation only** of the frozen checkpoint on the public suite 0.3. Of 140,178 scored requests, 87,640 were answered and **52,538 were unsupported** and counted wrong. Results: public index **1.61**, raw index 18.31, coverage 0.5078, 43 benchmarks (37 counted, 6 shown), 0 errors, and 9 benchmarks with zero answered requests. This is **not a Full score** (the public index is 20% of Full) and not a SOTA claim.

**Mandatory frozen-suite disclosure (`docs/06-sota-hardening-protocol.md` §13).** The frozen Decision Index 0.3 suite contains a known SGD builder defect (upstream issue #274; fixed after the freeze in commit `2d7791c`): in `SGD-service-given-intent`, `state.history` is aliased and contains future turns, contradicting the row prompt and leaking information after the target turn. We report the unmodified frozen suite rebuilt byte-identically from pre-fix kit commit `9eb2dbe…`. All 2,500 `SGD/SGD-X†` requests were unsupported (0 answered); the benchmark is shown but not counted in the 37-benchmark index. Scores are **as-scored on the frozen suite**, not a clean-suite estimate, and comparable only to other runs on the same frozen suite.

### 6. Inference speed and the Pareto frontier

This section compares **one full evaluation pass** on the fresh arena: 29,284 rows (29,194 labeled), run once per model on 2×T4 at batch 16 per GPU. The timing includes tokenization and data preprocessing, so it measures practical evaluation speed rather than pure forward-pass latency, and it is not a controlled latency benchmark. The regimes are mixed: Next-Laya was fine-tuned on DecisionBank while Laya, Julia 1, and Bekko were zero-shot.

![Fresh-arena evaluation time per model: Next-Laya 196.7 s, Laya 203.8 s, Julia 1 338.7 s, Bekko 418.4 s](docs/figures/plain_inference_time.png)

*Figure 6. One full evaluation pass over 29,284 fresh-arena rows (2×T4, batch 16). Time includes tokenization/preprocessing; one run per model, not a controlled latency benchmark.*

![Fresh-arena Pareto views: time vs overall accuracy puts only Next-Laya on the frontier; parameters vs overall accuracy puts Next-Laya and Bekko on the frontier](docs/figures/plain_pareto_time_accuracy.png)

*Figure 7. Two descriptive Pareto views: evaluation time vs overall accuracy (left) and parameter count vs overall accuracy (right). The Pareto frontier uses point estimates only; 95% confidence intervals overlap widely.*

Next-Laya is fastest at **196.7 s**, followed by Laya (203.8 s), Julia 1 (338.7 s), and Bekko (418.4 s). On the time–accuracy Pareto view, Next-Laya is the **only frontier point**: no other model is both faster and more accurate. On the size–accuracy Pareto view, Next-Laya (143.72M parameters) and Bekko (68M parameters) are on the frontier. Overall accuracy here is a descriptive pooled summary; per-dataset and per-cell results are primary, and the protocol forbids pooled cross-dataset claims.

**Compare with DecisionBank.** On DecisionBank, fully fine-tuned Laya is more accurate (80.26% vs 76.46%) and its test loop was slightly faster: 116.9 s vs 122.0 s in separate run logs (2×T4, batch 16). Next-Laya is therefore **not** on the DecisionBank speed–accuracy frontier. For JEV, the same frozen checkpoint recorded a median of 36.2 ms per request (p95 62.8 ms, mean 43.3 ms); that measurement excludes model loading and has no baseline timing in that suite. None of this is a universal-superiority claim.

## Where it is accurate — and where it can miss

Next-Laya is most useful when the answer is a clear choice grounded in the supplied context. At 143.72M parameters it comes close to Laya (321.9M) on DecisionBank (76.5% vs 80.3%) and beats it on `score` questions, IMDb, J11 LLM router, and Prosocial safety. After fine-tuning on three new arenas, it also leads on DecisionGator and routing.

It is **not** a uniform improvement over Laya:

- It is still behind Laya overall on DecisionBank, and clearly behind on BoolQ (59.0% vs 87.4%), MNLI (60.2% vs 82.1%), and HelpSteer3 preference (41.5% vs 45.9%).
- `score` questions remain its weakest type (62.1%), even though it is slightly ahead of Laya there.
- On fine-tuned refusal, Next-Laya falls to 74.2% on phi4 disclaimer stress vs Laya's 98.8%.
- On new datasets, Delvix Cyber is hard for every model (33–39%), and Next-Laya is below Bekko and Julia 1 there.
- The JEV score is strongly coverage-driven: 37.5% of scored requests are unsupported and counted wrong. The index of 1.61 is not a general ability estimate.
- About one third of DecisionBank test rows are truncated at the 512/256-token limit (33.21% for Next-Laya, 33.83% for Laya). A complete-case analysis still shows Laya ahead.
- Results use a **single seed** (`20261224`); no multi-seed variance exists yet.

This is a research checkpoint, not a chat or text-generation model, and it is not SOTA. Evaluate it on your own task before relying on it.

## Checkpoint contents

| File | Notes |
|---|---|
| `model.safetensors` | Full fine-tuned state dict (encoder + 2-layer decision head), 287,471,824 bytes. SHA-256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`. |
| `rl_agent_config.json` | Model/training/calibration metadata (encoder, head_layers, max lengths, seed, history, fitted dev temperatures). |
| `encoder/` | NexteraBERTv2-base config and remote modeling code (`config.json`, `configuration_nexterabert_v2.py`, `modeling_nexterabert_v2.py`, `modeling_nexterabert_v2_hf.py`, `loading.py`, `export.py`, `abgm_kernels.py`, `__init__.py`). |
| `tokenizer/` | `tokenizer.json` and `tokenizer_config.json` (NexteraBERTv2 TokenizersBackend; vocab 50,368). |

Total parameters: **143,719,641** (encoder 128,750,294 + 2-layer Laya decision head 14,969,347).

## Loading

This is not a standard `transformers` `AutoModelForSequenceClassification` checkpoint. Loading requires custom code and the upstream `laya` package (`laya.common.DecisionModel` and helpers; `pip install laya`, version 0.7.0 in the recorded Kaggle runs). The `laya` package is not bundled in this checkpoint directory; the project repo's `scripts/fresh_compare.py` has the reference loader `load_laya_checkpoint`. See the project repo docs (`docs/02-arm-decisionbank-nextera-full.md`, `docs/06-sota-hardening-protocol.md`, `results-summary/v2-decisionbank-nextera-full/manifest.json`).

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
- `rl_agent_config.json` also contains temperature-scaling values fitted on the DecisionBank dev split (`temperature` per qtype and `temperature_by_options`). These are secondary/calibrated outputs only; do not treat them as validated for new domains.
- The model expects Laya-style sequence rendering and soft targets (see `docs/03-fresh-comparison-protocol.md` for the 512-token arena and head/state budget semantics).

## Limits and caveats

- **Single seed:** training used seed `20261224` only; no multi-seed variance estimate exists yet (planned seeds `20261225`, `20261226`). Variance is reported only after at least three completed seeds.
- **Label-order correction (erratum `docs/06` §14):** the first A1/A2 metrics read the dataset option `label` index as gold; for `noul`, the internal Laya order is `false/true` while the dataset order is `true/false`. Metrics were recomputed deterministically on CPU from stored probabilities and SHA-256-verified rows (37,020 rows; all stored losses matched with diff 0.0; 21,399/21,399 test rows matched Next-Laya `correct_after_raw`). No GPU rerun. Pre-correction artifacts are archived in `_archive_pre_label_fix/`; raw logs retain the old printed metrics as an audit trail.
- **Dev replication:** `unavailable_no_arm2_dev_per_row`. No per-row Next-Laya dev artifact exists, so no dev p-values are emitted; descriptive only: Laya-FT/A2 dev 0.6723 vs Next-Laya 0.6374.
- **Truncation:** 33.21% of DecisionBank test rows for Next-Laya (51.96% of `score` rows) and 33.83% for Laya are truncated at 512/256 tokens. Complete-case sensitivity (n=14,099) gives Next-Laya − Laya-FT = -5.92 pp (p=4.05e-65), preserving the direction. Fresh-arena truncation: Next-Laya 14.19%, Laya 12.43%, Julia 1 9.36%, Bekko 0.15%.
- **Fresh arena regimes differ:** Next-Laya is DecisionBank fine-tuned (transfer); Laya, Julia 1, and Bekko are zero-shot. The comparison measures practical position, not isolated architecture quality.
- **Fine-tuned runs (RUN_FT v3):** 12/12 complete (seed `20261224`, 2×T4 proof each run, 10,612 evaluation rows, 0 skip / 0 error); v2 archive had 3 Laya `eval_failed` cells from a fixed `act_costs` bug and is not used. Regressions are reported; no cross-dataset pooling.
- **Calibration:** dev-fitted temperatures slightly worsen test ECE (0.0397 → 0.0399) and are inconsistent per family/qtype; they improve overall Brier (0.2217 → 0.2152).
- **JEV:** exploratory/post-hoc external evaluation, zero-shot only, no text generation, not a Full score, not SOTA; `unsupported` counts as wrong and 37.48% of scored rows are unsupported (coverage 0.5078). JEV v1–v3 were infrastructure ERRORs, not results; v4 is the first valid run. The frozen-suite SGD defect disclosure above remains mandatory.
- **Timing:** inference-time numbers are one 2×T4 evaluation run including tokenization/preprocessing, not a controlled latency benchmark and not pure forward-pass latency.
- **No cross-dataset pooling:** metrics are per cell; overall micro/macro averages are descriptive only. This four-model comparison supports no SOTA or universal-superiority claim.

## License and usage

- **Weights license status: `other` / research-only pending clearance.** The checkpoint is a derivative of a mixed-license training corpus. `jgeuter/DecisionBank` (revision `fbeee67758966fe78bfb008b28fc771924c0bc71`) is labelled `license: other`, `license_name: mixed`. Its dataset card states: *"The rows keep the terms of their sources. ... Several sources restrict use. **Do not use this data commercially.**"* It lists non-commercial sources (CC BY-NC 4.0: ToxicChat, customer-support-tickets, ChaosNLI), research-use-only sources (RACE, MS MARCO, Microsoft WikiQA, dair-ai/emotion, Mind2Web, SuperGLUE COPA/WiC/MultiRC), copyleft/share-alike sources (FEVER, SNLI, BoolQ, ARC, DBpedia), no-licence-stated sources (e.g. AG News, Yahoo Answers, SST-2, SST-5, tweet_eval, SMS spam, Enron spam, OpenBookQA, HellaSwag, PIQA, SHP, MASSIVE and others), and other-terms sources (IMDB, Yelp, Amazon reviews, GLUE QQP). The card offers `source_license` filtering for permissive rows only. It neither grants nor prohibits redistribution of derived model weights; **public redistribution of these weights is not cleared**. See the license breakdown in `results-summary/v2-decisionbank-nextera-full/manifest.json` (includes `unknown`, `cc-by-nc-4.0`, research-only and non-commercial rows).
- Base encoder `RikkaBotan/NexteraBERTv2-base` is **MIT**; the Laya model and `laya` package (`convaiinnovations/laya-multilingual`) are **Apache-2.0**. Those upstream licenses do not override the DecisionBank training-data restrictions on this fine-tuned checkpoint.
- Published **publicly at the user's direction** for research and evaluation transparency; **no license clearance is implied**, and the checkpoint is **not cleared for commercial use or redistribution**; downstream use must comply with DecisionBank and upstream model/dataset terms. A license audit found mixed/unknown/non-commercial subsets and no explicit permission for derived-weight redistribution (see `docs/06-sota-hardening-protocol.md` §7, the DecisionBank dataset card, and the project repo [`NOTICE.md`](https://github.com/keinan21/next-laya/blob/master/NOTICE.md)). The NOTICE file lives in the project repo, not in this model repo. No warranty of any kind; use at your own risk.

## Project links and credits

- Project repo: `https://github.com/keinan21/next-laya` (docs, results, reproduction, `NOTICE.md`).
- Key docs: `docs/06-sota-hardening-protocol.md`, `docs/07-phase2-results.md`, `docs/kaggle-links.md`, `results-summary/`.
- Kaggle kernels (private unless noted): `muhammadyusufsintara/next-laya-fresh-ft` (RUN_FT v3), `muhammadyusufsintara/next-laya-laya-donor-a1`, `muhammadyusufsintara/next-laya-laya-donor-a2` (v3), `muhammadyusufsintara/next-laya-jev-decision-index` (v4).
- Dataset: `jgeuter/DecisionBank` (revision `fbeee67758966fe78bfb008b28fc771924c0bc71`, subset `DecisionBank-260k`).
- Encoder: `RikkaBotan/NexteraBERTv2-base` (revision `4c7e93dfc8480cfd9e1d91e8070866242ea0da9c`, MIT).
- Laya head architecture: `convaiinnovations/laya-multilingual` (revision `d271d5625fc09acfb6e28398584275fdbec9134f`, Apache-2.0).
- Comparison models and datasets: `SupersonicLabs/Julia-1`, `hotchpotch/bekko-system-one-v0-68m`; `freeideas/DecisionGator-yes-no`, `Tamarillo/prompt-routing-complexity-2026`, `Tamarillo/refusal-compliance-corpus-2026`, `Chris0035/decision-models-benchmark`, `DelvixAI/Delvix-Cyber-Decision-Benchmark`, `vongole83/live-qa-moderation` (pinned revisions and licenses in `docs/03`).
- No paper, DOI, or arXiv identifier exists for Next-Laya; do not cite one as a paper. If you reference the model or software, cite the model card using the BibTeX in [Contact & Citation](#contact--citation) and link the project repo documentation (`docs/01`–`docs/07`, `results-summary/`).

## Contact & Citation

- **Creator:** Muhammad Yusuf Sintara (`keinan21`)
- **Organization:** Independent research (affiliation: Universitas Diponegoro)
- **Contact & support:** yusufgamesintara@gmail.com · [GitHub issues](https://github.com/keinan21/next-laya/issues)
- **Commercial licensing:** Not available. License status is unresolved and the checkpoint is research-only pending clearance; see **License and usage** above.

If you use or reference Next-Laya, please cite:

```bibtex
@misc{sintara2026nextlaya,
  author       = {Muhammad Yusuf Sintara},
  title        = {Next-Laya: A 143.72M Encoder Decision Model with a NexteraBERTv2 Base and Laya Head},
  howpublished = {Hugging Face},
  year         = {2026},
  url          = {https://huggingface.co/keinan21/next-laya},
  note         = {Research checkpoint; weights research-only pending license clearance}
}
```

## Technical appendix

<details>
<summary>Click to open detailed tables, run history, and statistical notes</summary>

In tables and protocol documents, Next-Laya is called `arm2-FT` (or `arm 2`), and fully fine-tuned Laya is called `Laya-FT/A2`. The original Laya baseline checkpoint is called the Laya donor in the project repo; `Laya-FT/A2` is that same baseline after full fine-tuning on DecisionBank. After the label-order correction, **Laya-FT/A2 is significantly more accurate than arm2-FT** overall on the DecisionBank test split: 80.26% vs 76.46% (`-3.79 pp`, exact `-3.7946 pp`; 95% CI [-4.33, -3.27], n=21,399; exact McNemar p=2.85e-45). Paired dev replication is **unavailable** (`unavailable_no_arm2_dev_per_row`).

**DecisionBank test (n=21,399), accuracy by slice.** A1 = Laya zero-shot; A2/Laya-FT = Laya full fine-tune; Next-Laya = `arm2-FT`.

| Slice | n | A1 zero-shot | A2 Laya-FT | Next-Laya (arm2-FT) | Winner |
|---|---:|---:|---:|---:|---|
| overall | 21,399 | 0.4906 | **0.8026** | 0.7646 | Laya-FT |
| qtype choice | 9,198 | 0.5527 | **0.8890** | 0.8503 | Laya-FT |
| qtype score | 5,860 | 0.2206 | 0.5899 | **0.6210** | Next-Laya |
| qtype noul | 6,341 | 0.6501 | **0.8737** | 0.7731 | Laya-FT |
| family boolq | 2,094 | **0.9513** | 0.8744 | 0.5898 | A1 zero-shot |
| family helpsteer3_pref | 2,094 | 0.1977 | **0.4589** | 0.4145 | Laya-FT |
| family imdb | 2,094 | 0.8395 | 0.8988 | **0.9193** | Next-Laya |
| family j11_llm_router | 8,835 | 0.3510 | 0.8910 | **0.9162** | Next-Laya |
| family mnli | 2,094 | 0.7053 | **0.8214** | 0.6017 | Laya-FT |
| family prosocial_safety | 2,094 | 0.3372 | 0.3926 | **0.4293** | Next-Laya |
| family rules_boolean | 2,094 | 0.5019 | **0.9962** | 0.9933 | Laya-FT (ns) |

- Primary endpoint (test, n=21,399): Next-Laya correct 16,362 vs Laya-FT 17,174; delta **-3.7946 pp** (Next-Laya − Laya-FT); 95% paired bootstrap CI [-4.3274, -3.2711]; discordant `b=1,260`, `c=2,072`; exact two-sided McNemar p=2.8491e-45; `claim_allowed=true`.
- Significant slices: Next-Laya better on `score` (+3.1058 pp), `imdb` (+2.0535), `j11_llm_router` (+2.5241), `prosocial_safety` (+3.6772); Laya-FT better on `choice` (-3.8704), `noul` (-10.0615), `boolq` (-28.4623), `helpsteer3_pref` (-4.4413), `mnli` (-21.9675); `rules_boolean` not significant (-0.2865 pp, p=0.263).
- Dev descriptive (unpaired): A1 0.4987, A2 0.6723, Next-Laya 0.6374. ECE: A2 0.0345, A1 0.1892.
- Sensitivity: complete-case truncation n=14,099, delta -5.9153 pp (p=4.05e-65); cluster sign-flip 19,176 clusters, delta -3.7946 pp, CI [-4.3542, -3.2495], p_perm=4.99975e-05. Test truncation: A1/A2 33.83%, Next-Laya 33.21% (`score` 51.96%).
- Run history: Next-Laya first run used 24,000 train rows (test 0.6662, dev 0.5638); full run used 213,777 train rows (test 0.7646, dev 0.6374). A2 v1 errored at reload gate and v2 errored during installation before training; both are failures, not results. A2 v3 is the validated run.

**Fresh arena (29,194 labeled rows, 66 cells; per-dataset micro accuracy, descriptive):**

| Dataset | n | Next-Laya (DecisionBank-FT) | Laya (zero-shot) | Julia 1 (zero-shot) | Bekko (zero-shot) |
|---|---:|---:|---:|---:|---:|
| chris0035_enterprise | 1,855 | 0.6356 | 0.5472 | 0.5741 | **0.6496** |
| decisiongator | 4,346 | **0.6875** | 0.5957 | 0.5154 | 0.5676 |
| delvix_cyber | 14,538 | 0.3617 | 0.3307 | 0.3752 | **0.3911** |
| liveqa_moderation | 1,000 | **0.6270** | 0.3440 | 0.3150 | 0.4290 |
| tamarillo_refusal | 5,065 | **0.6746** | 0.5179 | 0.4956 | 0.5019 |
| tamarillo_routing | 2,390 | **0.5067** | 0.3008 | 0.4577 | 0.4707 |

- Overall descriptive micro/macro (no pooled claim): Next-Laya 0.5029/0.5582, Bekko 0.4608/0.5150, Julia 1 0.4343/0.4521, Laya 0.4144/0.4583.
- Paired cells vs Laya: 47 wins / 3 ties / 16 losses (BH significant 35: 30+/5−; Holm 32: 28+/4−); vs Julia 1: 47/0/19 (BH 41: 31+/10−; Holm 30: 25+/5−); vs Bekko: 37/7/22 (BH 23: 17+/6−; Holm 18: 14+/4−). Regimes are mixed; no pooled claim. 0 skips / 0 errors.

**Fine-tuned RUN_FT v3 (12 runs complete, seed `20261224`, 2×T4, 10,612 evaluation rows, 2,653 rows/model; per-cell descriptive):**

| Cell | n | Next-Laya | Laya | Julia 1 | Bekko |
|---|---:|---:|---:|---:|---:|
| decisiongator test/yes_no | 480 | **0.7438** | 0.6708 | 0.5646 | 0.7083 |
| decisiongator test/choices | 80 | **0.7250** | 0.6125 | 0.4750 | 0.6625 |
| routing phi4_ood_test | 334 | **0.9820** | 0.9491 | 0.9671 | 0.9581 |
| refusal phi4_disclaimer_stress | 252 | 0.7421 | **0.9881** | 0.6548 | 0.7857 |

- Validation/synthetic cells: decisiongator val/yes_no (n=352) 0.7727 / 0.7045 / 0.5795 / 0.7273; val/choices (n=34) 0.6176 / 0.6176 / 0.3824 / 0.6471; routing val (n=414), refusal synth_stress_test (n=534), synth_val (n=173) all 1.0000 for all four models.
- Paired (BH within each dataset family; 27 tests in 9 locked families, no cross-dataset pooling): decisiongator vs Laya 2/4 significant (test/yes_no +7.292 pp q=0.0302; val/yes_no +6.818 pp q=0.0473), vs Julia 4/4, vs Bekko 0/4; routing vs Laya phi4 +3.293 pp q=0.0148 (val tie), vs Julia/Bekko 0/2; refusal vs Laya phi4 -24.603 pp q=1.8e-16 (regression), vs Julia +8.730 pp q=0.0078, vs Bekko 0/3. Test/choices vs Laya (+11.25 pp) is not BH-significant (q=0.0848).
- Adaptation vs Next-Laya's DecisionBank checkpoint (`arm2-transfer`, descriptive): routing +48.8 pp; refusal phi4 -10.317 pp. Truncation routing: Next-Laya 37/748, Laya 33, Julia 1 29, Bekko 4; other datasets 0.

**JEV Decision Index public suite 0.3 — v4 (zero-shot, as-scored on frozen suite):**

- Frozen checkpoint `keinan21/next-laya` @ `11c55a83a8f7c8552911e27071a0be7d75eac527`, weights SHA-256 `85f24b4c...`; zero-shot only, no training/gradients/optimizer, no text generation, no `--upload`, no leaderboard/private suite, no `--fresh`. The adapter never truncates or filters options; requests exceeding model caps are raised as `Unsupported` (counted wrong).
- Kit pin `9eb2dbe2...` (pre-fix v0.3); suite rebuilt byte-identically. Kernel v4 COMPLETE 2026-12-29 12:52:14 UTC; 2×T4 proof (`world_size=2`, `device_count=2`, rank 0/1 device 0/1 Tesla T4, 70,310 rows each, peak 1,091.8/1,091.1 MB; merged 140,620 rows verified). JEV v1–v3 were infrastructure ERRORs, not results.
- Metrics: public `decision_index` 1.61 (`balanced_skill`), raw index 18.31, breadth skill 1.56, coverage 0.5078, completed 140,178 (`complete=true`), scoring counts ok 87,640 / unsupported 52,538, 43 benchmarks (37 in index + 6 shown), 0 errors/abstain/pending. Scoring excludes 442 suite-excluded rows from the 140,620 merged rows.
- Benchmarks with 0 answered (9 of 43): API-Bank (508), BANKING77 (3,080), CLINC150+OOS (5,500), RouterBench (10,000, shown), Home appliance simulator (88), SGD/SGD-X† (2,500, shown), POP909-CL (2,000), MuSR (752), Habermas Machine (1,676). Full 43-row table in `results-summary/v5-jev-decision-index/jev-summary.md`.
- Frozen-suite SGD disclosure (`docs/06` §13) applies in full: `SGD-service-given-intent` aliasing defect, upstream issue #274, fixed after freeze in `2d7791c`; suite not leakage-free for that family; SGD requests all unsupported and not counted; scores as-scored frozen suite only, not Full score, not SOTA, not clean-suite estimate.
- Release hygiene: 111 tests, deterministic manifest, `scripts/check_release.sh`; license unresolved (`NOTICE.md` only, no root `LICENSE`); HF upload public at the user's direction. Raw per-row predictions, tarballs, zips, and weights remain local/gitignored and are excluded from the release manifest.

**Inference timing and Pareto (descriptive; committed summaries only):**

- Fresh arena (`results-summary/v3-fresh-compare/stats/model_summary.csv`, `stats/summary.json`; one 2×T4 run, 29,284 rows / 29,194 labeled, batch 16, includes preprocessing): Next-Laya 196.7 s, 143.72M parameters, overall micro accuracy 0.5028773; Laya 203.8 s, 321.9M, 0.41440022; Julia 1 338.7 s, 144.29M, 0.43426732; Bekko 418.4 s, 68.0M, 0.46084812. Time–accuracy Pareto: Next-Laya alone. Size–accuracy Pareto: Next-Laya + Bekko. Overall accuracy is a descriptive pooled summary; 95% intervals overlap widely; regimes are mixed (Next-Laya DecisionBank fine-tuned, baselines zero-shot).
- DecisionBank test loop (separate runs, 21,399 rows, 2×T4, batch/GPU 16, descriptive): Next-Laya 122.0 s (`results-summary/v2-decisionbank-nextera-full/eval-after.log`); Laya zero-shot 122.7 s (`results-summary/v4-laya-donor-decisionbank/a1-zs/eval-zs.log`); Laya full fine-tune 116.9 s (`results-summary/v4-laya-donor-decisionbank/a2-ft/eval-after.log`). On DecisionBank, fully fine-tuned Laya is both more accurate and slightly faster than Next-Laya.
- JEV v4 latency (in-process, excludes model loading, no baseline timing; `results-summary/v5-jev-decision-index/jev-summary.json`): median 36.2 ms, p95 62.8 ms, mean 43.3 ms.

</details>
