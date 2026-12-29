# JEV Decision Index public suite 0.3 — JEV v4 (COMPLETE)

- Status: **COMPLETE** (`full/status.json` event complete; `merged_verified=true`; `full/scores.json` `complete=true`).
- Waktu: di-push 2026-12-29 10:18:32 UTC (versi 4); selesai 2026-12-29 12:52:14 UTC; scoring 12:53:23 UTC; packaging 12:53:36 UTC.
- Kernel: `muhammadyusufsintara/next-laya-jev-decision-index` v4 (T4×2, privat).
- Kit Decision Index: pin `9eb2dbe2a358004c8782c66e40a83ac07b953fec` (commit v0.3 sebelum `2d7791c`), rebuild suite byte-identik (`suite-verify.json`: `match=true`, `uncompressed_match=true`, added/GSM8K/exclusions/subsets match).
- Model: `keinan21/next-laya` @ `11c55a83a8f7c8552911e27071a0be7d75eac527`, weights sha256 `85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f` (287.471.824 byte); adapter `f5efc6aa6a473362c15266dd67174a5eed9ee2ba17794daf0a57fa60a4548237`; helper `d8752cadb40b2fdae540db64056a712b27f7c64c506de9d7725e889c520406b8`; `laya 0.7.0` wheel resmi sha256 `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`.
- Zakupan: **zero-shot evaluation only** atas bobot beku; tidak ada training/gradien/optimizer pada JEV. Tidak ada teks generasi; adapter tidak memotong/menyaring opsi (raise `Unsupported` bila cap model tidak cukup). Tidak ada upload/leaderboard/private suite/`--fresh`.

## Pengungkapan wajib cacat suite beku (docs/06 §13)

Suite Decision Index 0.3 beku mengandung cacat builder SGD yang diketahui (isu upstream #274; diperbaiki setelah freeze di commit `2d7791c`): pada `SGD-service-given-intent`, `state.history` ter-aliasing dan terserialisasi dengan turn masa depan, bertentangan dengan prompt baris dan membocorkan informasi setelah turn target. Kami melaporkan suite beku yang tidak diubah, direbuild byte-identik dari commit kit pre-fix `9eb2dbe…` (artefak suite resmi di HF tidak dapat diakses publik). Subset SGD karenanya bukan ukuran bebas leakage dan dapat melebih-lebihkan performa pada famili tersebut. Pada run ini 2.500 request `SGD/SGD-X†` semuanya berstatus `unsupported` (0 dijawab) dan benchmark ditampilkan tetapi tidak dihitung dalam indeks 37 benchmark; cacat tetap diungkap karena suite yang dipakai adalah suite beku bersama. Skor agregat dilaporkan **as-scored pada suite beku** dan tidak boleh dibaca sebagai estimasi clean-suite atau dipakai untuk klaim SOTA/keunggulan suite bersih; skor hanya sebanding dengan run lain pada suite beku yang sama. Bukan Full score.

## Hasil public index 0.3 (as-scored pada suite beku)

| Metrik | Nilai |
|---|---:|
| Public decision_index 0.3 (`balanced_skill`) | **1.61** |
| Raw index (`balanced_raw`) | 18.31 |
| Breadth skill | 1.56 |
| Coverage | 0.5078 |
| Completed / complete | 140178 / True |
| Counts (scoring) | ok 87640; unsupported 52538 |
| Benchmark | 43 (37 di indeks + 6 ditampilkan tidak dihitung) |

Catatan: `unsupported` dihitung salah lewat scoring coverage-adjusted (setiap request unanswered/unsupported dianggap salah). Dari 140.178 baris ter-scoring, 87.640 `ok` dan 52.538 `unsupported`; 442 baris suite dikecualikan (`excluded`) dari 140.620 baris merged engine (`ok 87.655`, `unsupported 52.965`). Tidak ada error (0), abstain (0), pending (0). Latency median 36,2 ms, p95 62,8 ms, mean 43,3 ms (in-process, excludes model loading).

### Per area

| Area | n benchmark | Raw | Skill | Coverage |
|---|---:|---:|---:|---:|
| Knowledge & Reasoning | 11 | 0.2282 | 0.021 | 0.7365 |
| Language Understanding | 9 | 0.192 | 0.0087 | 0.6955 |
| Retrieval & Classification | 6 | 0.1612 | 0.0002 | 0.3724 |
| Tools & Automation | 5 | 0.0942 | 0.0342 | 0.1439 |
| Arts & Human Taste | 6 | 0.2498 | 0.0217 | 0.5906 |

## Bukti 2×T4 dan validasi merge

- `eval-ranks.json`: `verified=true`, `verified_disjoint=true`, `verified_complete=true`, `world_size=2`, `device_count=2`, `ranks=[0,1]`, `local_ranks=[0,1]`, `device_indices=[0,1]`, `device_names=["Tesla T4","Tesla T4"]`.
- Rank 0: device 0, 70.310 baris, peak allocated 1.091,8 MB, peak reserved 1.700,79 MB, 2.042,803 dtk; Rank 1: device 1, 70.310 baris, peak allocated 1.091,115 MB, peak reserved 1.631,584 MB, 2.071,66 dtk. Tanpa fallback 1-GPU (`mode=torchrun_two_gpu`).
- Merge: 140.620 baris (70.310/rank), `merged_verified=true`; 140.620 `run_id` unik; merged sha256 `b6c37db699b139114f655027c3fe89a8bc53983ab3acf4c60321051c3c06b094` = results sha256.
- `full/scores.json`: `complete=true`, `completed=140.178`, `counts ok=87.640 unsupported=52.538`, 43 benchmark, `errors=0`, `abstained=0`, `pending=0`, `scored_requests=86.958`. `suite.excluded=442` = 140.620 − 140.178; `suite.requests=110.201`, `added_requests=30.419` (110.201 + 30.419 = 140.620).
- Smoke: rows 3 (ok 2, unsupported 1), `resume_idempotent=true`, `validate_ok=true`, `raw_json_safe=true`, `two_rank_verified=true`, `device_indices=[0,1]`; sample20 rows 20 dengan proof 2 rank. `MISSING.txt` mencantumkan 4 item non-fatal saat packaging (path proof smoke lama, `deadline-partial.json` tidak ada karena run selesai penuh, salinan notebook); proof 2 rank penuh ada dan tervalidasi.
- Tarball hasil: `next-laya-jev-decision-index-return.tar.gz` sha256 `443397b166a7e770a5c07b379a5e9a64d8e386b875de4c3d00fef1301cb92968` (19.902.079 byte), cocok dengan sidecar; `MANIFEST.sha256` semua file OK.

## Per-benchmark (43 benchmark; SGD/SGD-X ditandai †)

† `SGD-service-given-intent` / `SGD/SGD-X` termasuk baris suite beku dengan cacat aliasing `state.history` (lihat pengungkapan wajib di atas). Benchmark ini `shown, not counted` (`in_index=false`); semua 2.500 request-nya `unsupported`. Hanya hasil as-scored pada suite beku; bukan estimasi clean-suite, bukan klaim SOTA.

| ID | Dataset | Req | Answered | Unsupported | Scored | Score | index_raw | index_skill | Coverage | In index | Errors |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | BFCL | 1694 | 732 | 962 | 732 | 0.8634 | 0.3731 | 0.1537 | 0.4321 | ya | 0 |
| 2 | ToolRet | 685 | 32 | 653 | 32 | 0.3534 | 0.0165 | 0.0000 | 0.0467 | ya | 0 |
| 3 | API-Bank | 508 | 0 | 508 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | ya | 0 |
| 4 | BANKING77 | 3080 | 0 | 3080 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | ya | 0 |
| 5 | CLINC150+OOS | 5500 | 0 | 5500 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | ya | 0 |
| 6 | RouterBench | 10000 | 0 | 10000 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | tidak (shown) | 0 |
| 9 | Home appliance simulator | 88 | 0 | 88 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | ya | 0 |
| 10 | SGD/SGD-X† | 2500 | 0 | 2500 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | tidak (shown) | 0 |
| 11 | ContractNLI | 123 | 2 | 121 | 2 | 0.3011 | 0.0088 | 0.0000 | 0.0163 | ya | 0 |
| 12 | ANLI | 3200 | 3200 | 0 | 3200 | 0.1941 | 0.1941 | 0.0000 | 1.0000 | ya | 0 |
| 20 | BPoMP | 5000 | 3156 | 1844 | 2474 | 0.4871 | 0.2343 | 0.0000 | 0.5438 | ya | 0 |
| 21 | Humicroedit | 2628 | 2628 | 0 | 2628 | 0.4680 | 0.4680 | 0.0000 | 1.0000 | ya | 0 |
| 22 | POP909-CL | 2000 | 0 | 2000 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | ya | 0 |
| 23 | cfcolor | 5000 | 5000 | 0 | 5000 | 0.5150 | 0.5126 | 0.0253 | 1.0000 | ya | 0 |
| 24 | MMLU | 14033 | 12740 | 1293 | 12740 | 0.3440 | 0.3123 | 0.0831 | 0.9079 | tidak (shown) | 0 |
| 25 | GPQA Diamond | 196 | 157 | 39 | 157 | 0.2930 | 0.2347 | 0.0000 | 0.8010 | ya | 0 |
| 26 | ARC-Easy | 2376 | 2376 | 0 | 2376 | 0.5749 | 0.5749 | 0.4330 | 1.0000 | tidak (shown) | 0 |
| 27 | ARC-Challenge | 1172 | 1172 | 0 | 1172 | 0.4027 | 0.4027 | 0.2034 | 1.0000 | tidak (shown) | 0 |
| 28 | WinoGrande | 1267 | 1267 | 0 | 1267 | 0.5367 | 0.5367 | 0.0734 | 1.0000 | ya | 0 |
| 29 | HellaSwag | 10042 | 5407 | 4635 | 5407 | 0.4557 | 0.2454 | 0.0000 | 0.5384 | ya | 0 |
| 30 | GSM8K | 2638 | 2638 | 0 | 2638 | 0.1869 | 0.1869 | 0.0149 | 1.0000 | ya | 0 |
| 31 | ChessBench | 5000 | 572 | 4428 | 572 | 0.3094 | 0.0354 | 0.0000 | 0.1144 | ya | 0 |
| 32 | MuSR | 752 | 0 | 752 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | ya | 0 |
| 33 | SATA-Bench | 1650 | 898 | 752 | 898 | 0.0089 | 0.0048 | 0.0000 | 0.5442 | ya | 0 |
| 34 | SimpleBench | 10 | 10 | 0 | 10 | 0.2000 | 0.2000 | 0.0400 | 1.0000 | tidak (shown) | 0 |
| 36 | BRIGHT | 220 | 4 | 216 | 4 | 0.1234 | 0.0022 | 0.0000 | 0.0182 | ya | 0 |
| 37 | Amazon ESCI | 5000 | 3316 | 1684 | 3316 | 0.2484 | 0.1546 | 0.0000 | 0.6632 | ya | 0 |
| 38 | ACOS | 1565 | 1565 | 0 | 1565 | 0.0296 | 0.0296 | 0.0000 | 1.0000 | ya | 0 |
| 39 | FinEntity | 979 | 979 | 0 | 979 | 0.3365 | 0.3365 | 0.0241 | 1.0000 | ya | 0 |
| 40 | iSarcasmEval | 4600 | 4577 | 23 | 4577 | 0.2677 | 0.2677 | 0.0579 | 1.0000 | ya | 0 |
| 41 | VAST | 3006 | 2856 | 150 | 2856 | 0.3182 | 0.2953 | 0.0000 | 0.9501 | ya | 0 |
| 42 | NLI4CT | 5500 | 3251 | 2249 | 3251 | 0.5199 | 0.3073 | 0.0000 | 0.5911 | ya | 0 |
| 43 | CRUXEval | 570 | 567 | 3 | 567 | 0.3492 | 0.3474 | 0.0000 | 0.9947 | ya | 0 |
| 44 | CLadder | 5000 | 4887 | 113 | 4887 | 0.4991 | 0.4878 | 0.0000 | 0.9774 | ya | 0 |
| 45 | HLE | 501 | 310 | 191 | 310 | 0.1742 | 0.1078 | 0.0000 | 0.6188 | ya | 0 |
| 50 | Habermas Machine | 1676 | 0 | 1676 | 0 | NA | 0.0000 | 0.0000 | 0.0000 | ya | 0 |
| 56 | PhishNChips phishing decisions | 2000 | 1998 | 2 | 1998 | 0.5010 | 0.5005 | 0.0010 | 0.9990 | ya | 0 |
| 57 | MMLU-Pro | 12032 | 11090 | 942 | 11090 | 0.1712 | 0.1578 | 0.0527 | 0.9217 | ya | 0 |
| 58 | BBH fixed-option tasks | 5507 | 5495 | 12 | 5495 | 0.3603 | 0.3595 | 0.0716 | 0.9978 | ya | 0 |
| 59 | RAGTruth response-level hallucination | 2700 | 361 | 2339 | 361 | 0.2392 | 0.0320 | 0.0000 | 0.1337 | ya | 0 |
| 61 | HoVer claim verification | 4000 | 3095 | 905 | 3095 | 0.5247 | 0.4060 | 0.0000 | 0.7738 | ya | 0 |
| 62 | When2Call MCQ | 3652 | 774 | 2878 | 774 | 0.2106 | 0.0446 | 0.0000 | 0.2119 | ya | 0 |
| 64 | New Yorker caption matching | 528 | 528 | 0 | 528 | 0.2841 | 0.2841 | 0.1051 | 1.0000 | ya | 0 |

## Batas klaim

- Hasil ini **hanya as-scored pada public suite 0.3 beku**; **bukan Full score**, bukan klaim SOTA/clean-suite, tidak sebanding dengan run pada suite berbeda/versi berbeda.
- Public index 0.3 bukan Full score: menurut catatan kit, public index adalah 20% dari Full score di papan; 80% sisanya tes privat maintainer dan tidak dijalankan/diakses.
- `unsupported` dihitung salah; 37,48% baris ter-scoring `unsupported` (52.538/140.178), sehingga indeks sangat dipengaruhi coverage; 0 answered pada 9 benchmark (7 di indeks: API-Bank, BANKING77, CLINC150+OOS, Home appliance simulator, POP909-CL, MuSR, Habermas Machine; 2 shown: RouterBench, SGD/SGD-X) - lihat tabel.
- JEV adalah evaluasi eksternal eksploratif/post-hoc (docs/06 §9), bukan endpoint primer pra-registrasi; tidak ada text generation; adapter zero-shot hanya memilih dari opsi yang diberikan.
- Jev v1–v3 ERROR adalah kegagalan infrastruktur (bukan hasil); v4 adalah run pertama yang valid.
- Lisensi DecisionBank belum selesai; bobot publik HF atas arahan pengguna dengan caveat; lihat docs/07 dan docs/kaggle-links.

## Reproduksibilitas

- Artefak lengkap: `results-summary/v5-jev-decision-index/next-laya-jev-decision-index-return/`; log kernel `results-summary/v5-jev-decision-index/kernel.log` (sha256 `9a46949a…`).
- Tarball sha256 `443397b1…`; `full/scores.json` `49da2731…`; `full/index.json` `0968f248…`; `full/eval-ranks.json` `9802acc3…`; `full/status.json` `080a500a…`; `full/results.jsonl.gz` `3b1ac5f0…`; `full/environment.json` `16addf80…`; `full/benchmark-summary.json` `3823d737…`; `suite-verify.json` `e3c7cbf1…`; `return-summary.json` `64bf37cb…`.
- Sumber notebook: `scripts/build_jev_kaggle_notebook.py` sha256 `7d6532f4…`; notebook 08 sha256 `69756320…`; amendemen `docs/06` §13 sha file `7e82fd35…`.
