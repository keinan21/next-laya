# Next-Laya — Protokol perbandingan fresh (arm 2 vs Laya vs Julia-1 vs Bekko-68M)

Proyek mandiri **Next-Laya**. Protokol ini mengunci arena segar selain
DecisionBank: dataset HF terbaru yang tidak dipakai melatih arm 2, dibandingkan
pada protokol identik untuk empat model. Dokumen ini ditulis **sebelum** hasil
fresh apa pun dilihat; angka apa pun di luar [`docs/02`](02-arm-decisionbank-nextera-full.md)
belum ada klaimnya.

## Tujuan dan batas klaim

- Pertanyaan: apakah arm 2 (143,72M, DecisionBank-FT) lebih akurat daripada
  baseline Laya (322M), dan bagaimana posisinya terhadap Julia-1 (144,29M) dan
  Bekko-68M (68M), pada arena keputusan segar?
- **Belum ada klaim "lebih akurat daripada Laya/Julia/Bekko"** sampai run di
  protokol ini selesai dan diperiksa. Klaim hanya boleh menyebut
  dataset/task/split spesifik yang benar-benar dijalankan.
- Arm 2 pada arena fresh adalah **transfer** (sudah fine-tuned di DecisionBank),
  bukan zero-shot. Laya/Julia/Bekko base pada arena fresh adalah **zero-shot**
  sejati. Keduanya dilaporkan dengan label itu, tidak dicampur.
- Varian fine-tuned target (`ft-*`) adalah perbandingan adaptasi terpisah dan
  tidak boleh disebut zero-shot.

## Model yang dibandingkan

| arm | checkpoint | params | asal | label di arena fresh |
|---|---|---:|---|---|
| arm 2 | lokal `results/arm2-decisionbank-nextera-full/model/` (NexteraBERTv2-base + head Laya 2 layer, DecisionBank-FT 2 epoch) | 143,72M | proyek ini | `arm2-transfer` |
| Laya | `convaiinnovations/laya-multilingual` @ `d271d5625fc09acfb6e28398584275fdbec9134f` | ±321,9M | upstream | `laya-zs` |
| Julia-1 | `SupersonicLabs/Julia-1` @ `9c4e0c5870f7841fb74a23033eab723b3fea7bd7` | 144,29M | upstream | `julia-zs` |
| Bekko-68M | `hotchpotch/bekko-system-one-v0-68m` @ `ab7685f23e5edbc1acb12ced4f2c4e12591efa69` | 68M | upstream | `bekko-zs` |
| ft per dataset (§Fine-tune target) | hasil FT dari checkpoint atas | sama | run ini | `arm2-ft-<dataset>`, `laya-ft-<dataset>`, `julia-ft-<dataset>`, `bekko-ft-<dataset>` |

Bobot tidak masuk git dan tidak diunggah ke HF (audit lisensi DecisionBank
untuk arm 2 tetap syarat rilis). Checkpoint upstream diunduh di Kaggle pada
revisi terpin di atas; kegagalan unduh = run gagal, bukan diganti revisi lain.

> **Catatan pasca-audit (2026-12-28; menambah, bukan mengubah teks protokol
> beku):** kalimat "tidak diunggah ke HF" adalah status saat protokol dibekukan.
> Pengguna kemudian mengarahkan upload publik bobot arm 2 ke
> https://huggingface.co/keinan21/next-laya meskipun lisensi DecisionBank
> campuran (`license: other (mixed)`) belum terselesaikan; tidak ada izin
> komersial/redistribusi yang jelas, model card mencantumkan risiko, dan risiko
> lisensi tetap belum terselesaikan. Salinan lokal `model.safetensors` telah
> dihapus setelah verifikasi SHA-256
> `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f`
> (287.471.824 byte). Lihat `docs/06` §7.

## Dataset terpin dan matriks split

Sumber mentah terpin di `/tmp/opencode/new-eval/`; SHA-256 per file dan
revisi per repo ada di `data/manifests/audit.json` (dibangkitkan
`scripts/build_manifests.py`, gagal loud bila hash beda). Manifest kanonik:
satu JSONL per dataset/task/split di `data/manifests/` (66 file; 29.284 baris;
29.194 berlabel; 90 tanpa label — semua Chris T3, lihat bawah).

Skema baris kanonik:

```json
{"uid": "...", "dataset": "...", "split": "...", "task": "...",
 "question_id": "...", "state": <str|dict|list>,
 "question": {"type": "choice|score|noul", "instructions": "...",
              "criteria": <dict untuk choice/noul | list untuk score>},
 "options": [{"key": "...", "text": "...", "value": <angka, score saja>}],
 "label_index": <int|null>, "target": <list[float]|null>, "meta": {...}}
```

`options` selalu urutan [0..k-1]; untuk noul urutan selalu `[false, true]`
(`label_index` 0=false, 1=true). `target` distribusi ternormalisasi: soft
hanya Tamarillo routing (`soft_target` sumber), selain itu one-hot dari
`label_index`. Baris tanpa label: `label_index=target=null`, tetap ditulis,
dikeluarkan dari penyebut metrik, dan dihitung eksplisit per file.

### Matriks (peran per split)

| dataset (repo @ revisi) | task | split (baris berlabel) | peran |
|---|---|---|---|
| DecisionGator `freeideas/DecisionGator-yes-no` @ `ad0e4142…` (CC0) | `yes_no` (noul) | train 2982 / validation 352 / calibration 192 / test 480 | zero-shot+transfer semua split; FT train→test |
| | `choices` (choice) | train 208 / validation 34 / calibration 18 / test 80 | sama |
| Tamarillo routing `Tamarillo/prompt-routing-complexity-2026` @ `b19e6f44…` (Apache-2.0) | `routing` (choice, soft) | train 1642 / val 414 (split deterministik baru, lihat bawah) / phi4_ood_test 334 | zero-shot+transfer semua split; FT train→phi4_ood_test (+val dilaporkan) |
| Tamarillo refusal `Tamarillo/refusal-compliance-corpus-2026` @ `3fc98600…` (Apache-2.0) | `refusal` (noul) | synth_train 4106 / synth_val 173 / synth_stress_test 534 / phi4_disclaimer_stress 252 | zero-shot+transfer semua split; FT synth_train→stress+phi4 |
| Chris0035 `Chris0035/decision-models-benchmark` @ `8ae6eacf…` (CC-BY-4.0) | T1–T6 (T3/T4 noul, lainnya choice) | d1_dev 60 kasus / d1_heldout 120 / d2_dev 56 / d2_heldout 119 | zero-shot+transfer saja (tidak ada split latih) |
| Delvix `DelvixAI/Delvix-Cyber-Decision-Benchmark` @ `686a5d58…` (non-komersial riset) | severity (score), verdict/primary_category/recommended_action (choice), has_prompt_injection/needs_human_approval (noul); track3: adversarial_tampering/soar_playbook/triage_disposition (choice), business_impact (score) | track1 1683 baris×6 / track2 300×6 / track3 300×4 / track4 240×6 | zero-shot+transfer saja |
| LiveQA `vongole83/live-qa-moderation` @ `28349f82…` (CC0) | safe (noul), breaks_rule (noul), kind (choice), duplicate_of (choice), usefulness (score) | test 200×5=1000 | zero-shot+transfer saja |

Bahasa: hanya English yang masuk (`qwen3_train`/`phi4_ood_test` filter
`language=="english"`, refusal filter `lang=="en"`); jumlah non-English yang
dikeluarkan dicatat di `audit.json` per file. Split routing baru:
stratified per `stratum`, salt `next-laya:tamarillo_routing:v1:20261224`,
kunci `sha256(salt + ':' + nomor_baris_sumber)`, 80% bawah (floor) train,
sisanya val — persis fungsi `routing_split_assignment` di builder.

### Eksklusi yang disengaja (dicatat, bukan cherry-pick diam-diam)

- DecisionGator subset `rule_pairs`/`hard_negatives`: tidak ada split test dan
  model rilisnya tidak dilatih di sana — aux dokumentasi saja, tidak dievaluasi.
- Banking policy compliance: **diskip dari arena 512 token** karena prompt
  native ±4514 karakter dan ekor policy yang menentukan keputusan terpotong.
- Delvix: kolom derived `rewards`/`soft_labels` tidak dipakai (bukan label
  kanonik); file `predictions/`/`viewer/` tidak dipakai. Varian instruksi per
  baris (track1/4 punya 2 varian per qid) dipakai apa adanya per baris.
- Chris T6 tanpa `T6_options`: 185 kasus tanpa label **dan** tanpa opsi —
  tidak dapat diinstansiasi sebagai keputusan, tidak ditulis ke manifest,
  dihitung di `audit.json` `missing_labels`.
- Chris T3 tanpa label: 90 baris ditulis dengan label null (dikeluarkan dari
  metrik, dihitung). Label yang hilang **tidak pernah** diisi manual.

## Arena seragam 512 token dan rendering native per model

Semua model menerima state+question yang sama dari manifest, dirender dengan
cara native masing-masing (bukan teks yang disamakan paksa):

| model | format | batas | truncation state | opsi |
|---|---|---|---|---|
| arm 2 / Laya | `[CLS] <type> question: <ins> [SEP] [MASK] opt0 … [SEP] state [SEP]` (`laya.common.build_sequence`) | `max_len=512`, `head_max_len=256` | kanan (kepala state dipertahankan), dicatat `state_tokens/state_room/truncated` | cap per opsi dari head budget Laya |
| Julia-1 | `[CLS] head [SEP]` lalu per opsi `[MASK] opt…`, `julia.data.sequence` non-strict | `max_text_length=512`, `head_length=256` | kanan `state_ids[:room]`; room<1 = skip tercatat | cap 48 token/opsi (non-strict memotong); opsi >48 atau head overflow dicatat |
| Bekko-68M | request native `{state_json, decisions}` via `input_groups` (`instruction_state`): query `Instruction: …\nState: …`, kandidat `Candidate: <id>: <desc>`; noul deskripsi tertanam di query sebagai `{"noul":{yes,no},"state":…}` | `context_length=512`, `query_length=510` (maks `capacity-2`), `document_length=256` | adaptive-v1 `prepare_groups`: bagi rata query/kandidat lalu pinjam sisa; kandidat potong kanan dalam total context | kandidat dipotong kanan ke batas dokumen |

Catatan orientasi noul (sudah diverifikasi terhadap sumber mentah): DecisionGator
`label=1` berarti *yes* (statement holds). Kriteria manifest
`{false: no_means, true: yes_means}`; build pertama sempat tertukar dan sudah
diperbaiki + manifest dibangun ulang sebelum run apa pun.

Skip per baris (semua model): baris yang gagal dirender model tertentu
dicatat dengan `uid` + alasan di output prediksi, dikeluarkan dari metrik
model itu, dan dihitung per dataset/task/split. Tidak ada baris yang dibuang
diam-diam; perbedaan jumlah metrik antar-model harus terbaca dari hitungan skip.

## Metrik (identik semua model, probabilitas raw)

Dihitung dari probabilitas **raw** (softmax logit model, tanpa suhu):

- `accuracy`: argmax probabilitas vs `label_index` kanonik.
- `loss` (CE/NLL): `-Σ target·log p` terhadap distribusi `target` manifest
  (soft untuk routing, one-hot lain-lainnya).
- `ece`: top-label ECE 15 bin seragam, semantik `laya.common.ece_score`
  (bin 0 memakai `conf >= lo`, bin lain `conf > lo`, semua `conf <= hi`).
- `brier`: multiclass `mean Σ(p − target)²`; `brier_top1`:
  `mean (max p − correct)²`.
- `mean_confidence`: rata-rata `max p`.
- Denominator: baris berlabel yang tidak diskip model itu. Per file output
  juga mencatat `n_rows, n_labeled, n_unlabeled_excluded, n_skipped,
  n_truncated, n_errors`.

Tidak ada pooling lintas dataset/split/task: setiap sel dataset×task×split
dilaporkan sendiri. Rata-rata global lintas dataset dilarang. Suhu arm 2
terpasang (`temperature` + `temperature_by_options` di
`rl_agent_config.json`) hanya metrik sekunder transparan; Laya base semua
suhunya 1.0 sehingga raw == terpasang. **Tidak ada fitting suhu post-hoc**
pada split fresh untuk metrik utama.

## Fine-tune target (ft-*)

Per dataset latih, per model — 12 run: {DecisionGator (yes_no+choices train
digabung, dievaluasi per task), routing, refusal} × {arm2, laya, julia, bekko}.
Zero-shot-only dataset (Chris/Delvix/LiveQA) tidak di-FT.

Resep terkunci (satu-satunya beda antar-model adalah LR yang memang native
masing-masing dan format batch):

- Full fine-tune encoder+head, soft CE terhadap `target` manifest, 2 epoch,
  seed `20261224`, AdamW wd 0,01, grad clip 1,0, cosine dengan warmup 3%
  (Bekko mengikuti jadwal native-nya), effective batch **64** = micro/GPU ×
  world 2 × accum: arm2/laya micro 8 accum 4; julia micro 8 accum 4; bekko
  micro 4 grup accum 8.
- LR encoder/head: arm2 & laya 2,5e-5 / 1e-4 (resep arm 2); julia 1e-5 / 1e-4;
  bekko 1e-5 / 1e-4.
- Arena sama: 512 token seperti tabel di atas, fp16 autocast (Bekko mengikuti
  autocast bfloat16 native-nya di forward; dicatat apa adanya).
- Tanpa seleksi berbasis test: checkpoint epoch terakhir saja yang dievaluasi;
  tidak ada early stopping, tidak ada fitting suhu dari split target.
- Pelatihan Bekko: loop resmi Bekko single-device tidak mendukung 2 GPU,
  jadi harness memakai shard per rank + allreduce grad manual (ekuivalen DDP
  untuk optimizer AdamW) — keduanya ditulis eksplisit di manifest run; gate
  2 GPU tetap sama.

## Gate 2×T4 dan harness

Harness: `scripts/fresh_compare.py` (subcommand `eval`, `ft`, `merge`,
`dry-adapters`, `metrics-selftest`). Eval/FT dijalankan via
`torchrun --nproc_per_node=2`; setiap rank membuktikan `device_count>=2`,
`world_size==2`, `local_rank==rank`, `current_device==local_rank` dan memakai
GPU miliknya; gagal salah satu = `RuntimeError` (fail loud, tidak fallback
1 GPU). Eval memakai shard stride per rank dan merge per `uid`; bukti per run
disimpan sebagai `rank_info_rank*.json` + log (peak memori per rank).

Urutan eksekusi dan anggaran (kuota Kaggle 30 GPU-jam tersisa):

1. `dry-adapters` + `metrics-selftest` lokal (tanpa GPU).
2. Sweep zero-shot/transfer semua model (prioritas itu urutan aman bila kuota
   menipis; kegagalan/skip per sel tetap dilaporkan).
3. FT per dataset sesuai urutan: refusal → routing → DecisionGator
   (dari yang terbesar pelatihannya ke terkecil), berhenti dan laporkan apa
   adanya bila kuota habis — **tidak** mengganti protokol di tengah jalan.

Packaging Kaggle: dataset privat berisi `data/manifests/*.jsonl` +
`audit.json` + `scripts/fresh_compare.py` + folder model arm 2 lokal;
checkpoint upstream diunduh di notebook pada revisi terpin. Bobot hasil FT
(belum dijalankan) tetap lokal/gitignored dan tidak di-commit ke git; status
rilis arm 2 lihat catatan pasca-audit di atas (`docs/06` §7).

## Pelaporan hasil

Hasil ditulis ke `results-summary/v3-fresh-compare/` (committed: CSV metrik
per sel, manifest run, rank_info, log ringkas) dan diringkas di
`docs/04-fresh-comparison-results.md`. Setiap sel yang gagal/skip dilaporkan.
Perbandingan arm 2 vs Laya hanya sah per sel yang sama-sama selesai; sel yang
belum selesai ditulis "belum dijalankan", bukan diisi nol atau dilewati diam.

## Addendum pasca-run (2026-12-29)

Ditambahkan tanpa mengubah teks protokol beku di atas.

- **RUN_FT target dieksekusi penuh (v3): 12/12 complete.** 12 run
  `{decisiongator, routing, refusal} × {arm2, laya, julia, bekko}`, seed
  `20261224`, 2×T4 terbukti tiap run, 0 skip / 0 error; v2 (arsip, 9/12
  complete; 3 sel Laya `eval_failed` karena bug `act_costs`) tidak dipakai
  untuk statistik resmi. Keluaran: `results-summary/v4-fresh-ft/` (`v3/`,
  `runs/`, `stats/`, arsip `v2/`). Kalimat "(belum dijalankan)" di badan
  protokol adalah status saat pembekuan.
- **Keluaran Phase 2 lain:** `results-summary/v4-laya-donor-decisionbank/`
  (A1/A2; metrik A1/A2 dikoreksi 2026-12-29, erratum `docs/06` §14) dan
  `results-summary/v5-jev-decision-index/` (evaluasi Decision Index).
  Ringkasan: `docs/07-phase2-results.md`.
- **Kuota Kaggle aktual:** setelah JEV v4 complete (13:48 UTC) 8,23 jam
  terpakai / 21,77 jam tersisa (reset 2027-01-02); riwayat kuota di
  `docs/kaggle-links.md` dan `docs/07`. Angka "kuota 30 GPU-jam tersisa" di
  badan protokol adalah status pra-run.
- **Lisensi dataset fresh:** lisensi dataset v3 (Delvix non-komersial riset,
  Chris0035 CC-BY-4.0, Tamarillo Apache-2.0, DecisionGator/LiveQA CC0; tabel
  di atas) **tidak tercakup** lisensi bobot HF; lihat [`NOTICE.md`](../NOTICE.md)
  dan `docs/06` §7. Bobot arm 2 publik atas arahan pengguna, bukan clearance.
