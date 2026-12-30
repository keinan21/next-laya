# Next-Laya

![Next-Laya banner](docs/figures/gh_banner.jpeg)

Next-Laya adalah percobaan membuat **model pengambil keputusan yang lebih ringan dari Laya**. Model ini memakai encoder `RikkaBotan/NexteraBERTv2-base` (128,75 juta parameter) ditambah kepala keputusan Laya 2 lapis, sehingga totalnya **143,72 juta parameter** — sekitar 45% ukuran Laya (321,9 juta). Model dilatih penuh pada data DecisionBank berbahasa Inggris: 213.777 baris latih, 15.621 baris dev, dan 21.399 baris uji.

Bobot model tersedia di Hugging Face: [`keinan21/next-laya`](https://huggingface.co/keinan21/next-laya). Status lisensi belum selesai; baca bagian [Provenance data dan lisensi](#provenance-data-dan-lisensi) sebelum memakai model ini.

**Status: Phase 2 selesai.** Semua angka di halaman ini berasal dari run yang selesai dan sudah diperiksa. Tiga temuan utamanya:

1. Di DecisionBank, Next-Laya menjawab benar **76,46%** dari 21.399 soal uji. Laya yang juga dilatih penuh menjawab benar **80,26%**; Laya tanpa pelatihan ulang **49,06%**. Laya tetap lebih akurat secara keseluruhan (selisih 3,79 poin persen), tetapi Next-Laya lebih unggul di beberapa bagian, misalnya soal tipe `score` dan beberapa sumber data.
2. Setelah dilatih pada tiga arena keputusan baru, Next-Laya mendapat angka tertinggi di sebagian besar sel uji, tetapi kalah jauh di satu uji penolakan (*refusal*): 74,2% berbanding 98,8% milik Laya.
3. Di uji eksternal JEV Decision Index, Next-Laya menjawab 62,5% permintaan dan sisanya tidak didukung (dihitung salah). Skornya 1,61 pada suite publik 0,3 — **bukan Full score dan bukan klaim SOTA**.

## Hasil

### 1. DecisionBank: akurasi keseluruhan

![Akurasi DecisionBank test: Laya tanpa pelatihan tambahan 49,1%, Next-Laya 24.000 baris latih 66,6%, Next-Laya 213.777 baris latih 76,5%, Laya dilatih penuh 80,3%](docs/figures/plain_decisionbank_overall.png)

*Gambar 1. Akurasi pada 21.399 soal uji DecisionBank English. Semakin panjang batang, semakin banyak jawaban benar.*

Dengan 24.000 baris latih saja, Next-Laya mencapai 66,62%. Setelah data latih diperbesar ke seluruh 213.777 baris, akurasinya naik ke **76,46%** (+9,84 poin persen). Model ini tetap kalah **3,79 poin persen** dari Laya yang dilatih penuh (80,26%), tetapi Laya berukuran sekitar 2,24 kali lebih besar.

### 2. Di bagian mana Next-Laya unggul dan kalah

![Akurasi DecisionBank per jenis pertanyaan dan sumber data: Next-Laya 213.777 baris latih vs Laya dilatih penuh](docs/figures/plain_decisionbank_slices.png)

*Gambar 2. Perbandingan per bagian pada test DecisionBank. Semua selisih yang terlihat signifikan kecuali Rules boolean (selisihnya sangat kecil).*

Next-Laya lebih baik pada soal bertipe `score` (62,1% vs 59,0%) dan pada sumber data IMDb, J11 LLM router, serta Prosocial safety. Laya yang dilatih penuh lebih baik pada soal pilihan (`choice`), soal ya/tidak (`noul`), dan sumber data BoolQ, HelpSteer3 preference, serta MNLI. Pada Rules boolean keduanya hampir sama (99,3% vs 99,6%) dan selisihnya tidak signifikan.

### 3. Pindah ke dataset baru tanpa pelatihan tambahan

![Akurasi fresh arena per dataset untuk Next-Laya yang sudah dilatih di DecisionBank, Laya tanpa pelatihan tambahan, Julia 1 tanpa pelatihan tambahan, dan Bekko tanpa pelatihan tambahan](docs/figures/plain_fresh_arena.png)

*Gambar 3. Akurasi pada enam dataset keputusan baru (29.194 baris berlabel). Perhatikan bahwa Next-Laya sudah dilatih di DecisionBank, sedangkan tiga pembanding belum (zero-shot); ini perbandingan kondisi nyata, bukan perbandingan arsitektur yang setara.*

Next-Laya mendapat angka tertinggi di empat dari enam dataset: DecisionGator (68,8%), LiveQA moderation (62,7%), Tamarillo refusal (67,5%), dan Tamarillo routing (50,7%). Bekko tertinggi di Chris0035 Enterprise (65,0%) dan Delvix Cyber (39,1%). Delvix Cyber adalah dataset tersulit: semua model berada di kisaran 33–39%. Angka per dataset bersifat deskriptif; tidak ada klaim gabungan lintas dataset.

### 4. Setelah dilatih pada tiga arena baru

![Hasil uji utama setelah fine-tuning pada DecisionGator, routing, dan refusal untuk Next-Laya, Laya, Julia 1, dan Bekko](docs/figures/plain_finetuned_cells.png)

*Gambar 4. Sel uji utama setelah keempat model dilatih pada tiga arena baru (12 run lengkap, 10.612 baris evaluasi). Sel routing dan refusal lainnya (validasi dan sintetis) mencapai 100% untuk keempat model.*

Setelah dilatih pada data yang sama, Next-Laya mendapat angka tertinggi di DecisionGator test/yes-no (74,4%), DecisionGator test/choices (72,5%), dan routing phi4 OOD (98,2%). Namun pada uji penolakan phi4 disclaimer stress, Laya mencapai **98,8%** sedangkan Next-Laya hanya **74,2%** — turun 24,6 poin persen dari Laya. Ini regresi nyata yang harus dibaca bersama hasil lainnya. Klaim hanya berlaku per sel; tidak ada penggabungan lintas dataset.

### 5. Uji eksternal JEV Decision Index

![Komposisi 140.178 permintaan JEV: 87.640 dijawab dan 52.538 tidak didukung](docs/figures/plain_jev_coverage.png)

*Gambar 5. Status 140.178 permintaan yang dinilai pada suite publik JEV Decision Index 0.3.*

Evaluasi ini hanya **zero-shot** (bobot beku, tanpa pelatihan ulang) pada suite publik 0.3. Dari 140.178 permintaan yang dinilai, 87.640 dijawab dan **52.538 tidak didukung** lalu dihitung salah. Hasilnya: indeks publik **1,61**, raw index 18,31, coverage 0,5078, 43 benchmark (37 dihitung, 6 ditampilkan), 0 error, dan 9 benchmark tanpa jawaban sama sekali. Ini **bukan Full score** (indeks publik adalah 20% dari Full score) dan bukan klaim SOTA.

**Cacat wajib pada suite beku (`docs/06` §13).** Suite Decision Index 0.3 yang dibekukan mengandung bug builder SGD (isu upstream #274, diperbaiki setelah freeze di commit `2d7791c`): pada `SGD-service-given-intent`, riwayat percakapan berisi giliran masa depan yang seharusnya belum terlihat. Kami melaporkan suite beku yang direbuild byte-identik dari commit pre-fix `9eb2dbe…`; pada run ini 2.500 permintaan `SGD/SGD-X†` semuanya tidak didukung dan benchmark ditampilkan tetapi tidak dihitung. Skor ini **as-scored pada suite beku**, bukan estimasi suite bersih; bandingkan hanya dengan run lain pada suite beku yang sama.

### 6. Kecepatan inferensi dan garis Pareto

Bagian ini membandingkan **waktu satu putaran evaluasi penuh** pada fresh arena: 29.284 baris (29.194 berlabel), dijalankan sekali per model pada 2×T4 dengan batch 16 per GPU. Waktu ini mencakup tokenisasi dan prapemrosesan data, jadi yang diukur adalah kecepatan evaluasi praktis, bukan latensi *forward-pass* murni dan bukan benchmark latensi terkontrol. Kondisinya juga campuran: Next-Laya sudah dilatih pada DecisionBank, sedangkan Laya, Julia 1, dan Bekko *zero-shot*.

![Waktu evaluasi fresh arena per model: Next-Laya 196,7 detik, Laya 203,8 detik, Julia 1 338,7 detik, Bekko 418,4 detik](docs/figures/plain_inference_time.png)

*Gambar 6. Satu putaran evaluasi penuh pada 29.284 baris fresh arena (2×T4, batch 16). Waktu mencakup tokenisasi/prapemrosesan; satu run per model dan bukan benchmark latensi terkontrol.*

![Pareto fresh arena: panel waktu evaluasi vs akurasi keseluruhan hanya Next-Laya di garis Pareto; panel ukuran parameter vs akurasi menempatkan Next-Laya dan Bekko di garis Pareto](docs/figures/plain_pareto_time_accuracy.png)

*Gambar 7. Dua pandangan Pareto deskriptif: waktu evaluasi vs akurasi keseluruhan (kiri) dan jumlah parameter vs akurasi keseluruhan (kanan). Garis Pareto memakai estimasi titik saja; interval kepercayaan 95% saling tumpang tindih lebar.*

Next-Laya adalah yang tercepat dengan **196,7 detik**, lalu Laya 203,8 detik, Julia 1 338,7 detik, dan Bekko 418,4 detik. Pada Pareto waktu–akurasi, Next-Laya adalah **satu-satunya titik di garis Pareto**: tidak ada model lain yang sekaligus lebih cepat dan lebih akurat. Pada Pareto ukuran–akurasi, Next-Laya (143,72 juta parameter) dan Bekko (68 juta parameter) berada di garis Pareto. Akurasi keseluruhan di sini hanya ringkasan deskriptif; angka per dataset dan per sel adalah bukti utama, dan protokol melarang klaim gabungan lintas dataset.

**Bandingkan dengan DecisionBank.** Di DecisionBank, Laya yang dilatih penuh lebih akurat (80,26% berbanding 76,46%), dan loop uji-nya sedikit lebih cepat: 116,9 detik berbanding 122,0 detik pada log run terpisah (2×T4, batch 16). Jadi Next-Laya **bukan** titik Pareto pada bidang kecepatan–akurasi DecisionBank. Untuk JEV, checkpoint beku yang sama mencatat median 36,2 ms per permintaan (p95 62,8 ms, rata-rata 43,3 ms); pengukuran itu tidak termasuk waktu memuat model dan tidak ada pembanding waktu di suite tersebut. Semua angka ini bukan klaim keunggulan universal.

## Di mana akurat — dan di mana masih meleset

Next-Laya paling berguna ketika jawaban harus dipilih dari opsi yang jelas dan berbasis konteks. Dengan ukuran 143,72 juta parameter, model ini mendekati Laya yang 321,9 juta parameter pada DecisionBank (76,5% vs 80,3%), dan unggul pada soal `score`, IMDb, J11 LLM router, serta Prosocial safety. Setelah dilatih pada tiga arena baru, model ini juga unggul di DecisionGator dan routing.

Yang masih meleset:

- **Secara keseluruhan masih kalah dari Laya** di DecisionBank, dan kalah cukup jauh pada BoolQ (59,0% vs 87,4%), MNLI (60,2% vs 82,1%), serta HelpSteer3 preference (41,5% vs 45,9%).
- **Tipe `score` tetap yang paling lemah** (62,1%), meskipun sedikit di atas Laya.
- **Regresi refusal:** setelah dilatih pada data baru, Next-Laya turun ke 74,2% pada phi4 disclaimer stress, jauh di bawah Laya (98,8%).
- **Dataset baru sulit:** di Delvix Cyber semua model hanya 33–39%, dan Next-Laya masih di bawah Bekko dan Julia 1.
- **JEV rendah karena coverage:** separuh lebih permintaan tidak didukung, dan `unsupported` dihitung salah. Skor 1,61 bukan gambaran kemampuan umum.
- **Sekitar sepertiga baris uji DecisionBank terpotong** pada batas 512/256 token (33,21% untuk Next-Laya, 33,83% untuk Laya). Hasil dihitung di bawah batasan ini; analisis *complete-case* tetap menunjukkan Laya lebih unggul.

## Batasan dan catatan metode

- **Satu seed.** Semua pelatihan memakai seed `20261224`. Varians baru boleh dilaporkan setelah minimal tiga seed selesai; sampai sekarang belum ada. Seed yang direncanakan: `20261225`, `20261226`.
- **Koreksi urutan label (erratum `docs/06` §14).** Versi awal metrik Laya A1/A2 salah membaca urutan label untuk soal `noul`. Metrik dihitung ulang secara deterministik di CPU dari probabilitas tersimpan dan baris dataset yang diverifikasi SHA-256; tidak ada run GPU ulang. Koreksi ini membalik arah hasil utama. Artefak pra-koreksi diarsipkan di `_archive_pre_label_fix/` dan log mentah tetap disimpan sebagai jejak audit.
- **Replikasi dev tidak tersedia.** Tidak ada prediksi per baris Next-Laya untuk dev, sehingga p-value dev tidak dihitung (`unavailable_no_arm2_dev_per_row`); perbandingan dev hanya deskriptif.
- **Tidak ada klaim gabungan lintas dataset.** Unit analisis adalah sel `dataset × split × task`; angka keseluruhan hanya deskriptif. Perbandingan dengan empat model ini bukan klaim SOTA atau keunggulan universal.
- **Truncation.** 33,21% baris uji DecisionBank Next-Laya terpotong (51,96% pada tipe `score`); Laya A1/A2 33,83%. Pada fresh arena, Next-Laya 14,19%, Laya 12,43%, Julia 1 9,36%, Bekko 0,15%.
- **Kalibrasi tidak berpindah mulus.** Suhu yang di-fit di dev memperbaiki Brier test secara keseluruhan, tetapi sedikit memperburuk ECE test dan tidak konsisten per bagian.
- **Waktu inferensi:** angka waktu adalah satu run evaluasi pada 2×T4 yang mencakup prapemrosesan/tokenisasi; bukan benchmark latensi terkontrol dan bukan latensi forward-pass murni.
- **JEV:** evaluasi eksternal eksploratif/post-hoc, bukan endpoint primer; hanya zero-shot tanpa generasi teks; bukan Full score.
- **Kegagalan yang bukan hasil:** JEV v1–v3 gagal karena infrastruktur; FT v2 memiliki 3 sel Laya `eval_failed` karena bug `act_costs` yang sudah diperbaiki. Statistik resmi memakai JEV v4 dan FT v3.

## Memuat model

Model card lengkap dan contoh pemuatan ada di [`huggingface/README.md`](huggingface/README.md). Checkpoint ini bukan `AutoModelForSequenceClassification` standar: perlu kode encoder NexteraBERTv2 (`trust_remote_code=True`) dan paket `laya` 0.7.0.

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

## Rincian angka (untuk audit)

<details>
<summary>Klik untuk membuka tabel angka lengkap dan angka statistik</summary>

Di tabel rinci dan dokumen teknis, Next-Laya disebut `arm2-FT` (atau `arm 2`), sedangkan Laya yang dilatih penuh disebut `Laya-FT/A2`. Setelah koreksi urutan label, **Laya-FT/A2 signifikan lebih akurat daripada arm2-FT** pada keseluruhan test DecisionBank (80,26% berbanding 76,46%; selisih −3,79 pp; 95% CI [−4,33; −3,27]; 21.399 soal).

**DecisionBank test (n=21.399), akurasi per bagian.** A1 = Laya zero-shot; A2/Laya-FT = Laya dilatih penuh; Next-Laya = `arm2-FT`.

| Bagian | n | Laya zero-shot | Laya-FT/A2 | Next-Laya (arm2-FT) | Selisih Next-Laya − Laya-FT |
|---|---:|---:|---:|---:|---:|
| Semua soal | 21.399 | 0,4906 | **0,8026** | 0,7646 | −3,79 pp |
| Tipe `choice` | 9.198 | 0,5527 | **0,8890** | 0,8503 | −3,87 pp |
| Tipe `score` | 5.860 | 0,2206 | 0,5899 | **0,6210** | +3,11 pp |
| Tipe `noul` | 6.341 | 0,6501 | **0,8737** | 0,7731 | −10,06 pp |
| Sumber `boolq` | 2.094 | **0,9513** | 0,8744 | 0,5898 | −28,46 pp |
| Sumber `helpsteer3_pref` | 2.094 | 0,1977 | **0,4589** | 0,4145 | −4,44 pp |
| Sumber `imdb` | 2.094 | 0,8395 | 0,8988 | **0,9193** | +2,05 pp |
| Sumber `j11_llm_router` | 8.835 | 0,3510 | 0,8910 | **0,9162** | +2,52 pp |
| Sumber `mnli` | 2.094 | 0,7053 | **0,8214** | 0,6017 | −21,97 pp |
| Sumber `prosocial_safety` | 2.094 | 0,3372 | 0,3926 | **0,4293** | +3,68 pp |
| Sumber `rules_boolean` | 2.094 | 0,5019 | **0,9962** | 0,9933 | −0,29 pp (tidak signifikan) |

- Uji utama: Next-Laya benar 16.362, Laya-FT 17.174; selisih **−3,7946 pp**; CI95 bootstrap berpasangan [−4,3274; −3,2711]; `b=1.260`, `c=2.072`; exact McNemar `p=2,8491e−45`; n=21.399.
- Dev (tidak berpasangan, deskriptif): Laya zero-shot 0,4987; Laya-FT 0,6723; Next-Laya 0,6374.
- Sensitivitas: complete-case truncation n=14.099, selisih −5,9153 pp (p=4,05e−65); cluster sign-flip 19.176 klaster, selisih −3,7946 pp, CI [−4,3542; −3,2495], p_perm=4,99975e−05.
- ECE test: Laya-FT/A2 0,0345; Laya A1 0,1892. Truncation test: Next-Laya 33,21% (`score` 51,96%), Laya A1/A2 33,83%.
- Fresh arena (29.194 baris berlabel, 66 sel, akurasi micro per dataset):

| Dataset | n | Next-Laya (DecisionBank-FT) | Laya (zero-shot) | Julia 1 (zero-shot) | Bekko (zero-shot) |
|---|---:|---:|---:|---:|---:|
| `chris0035_enterprise` | 1.855 | 0,6356 | 0,5472 | 0,5741 | **0,6496** |
| `decisiongator` | 4.346 | **0,6875** | 0,5957 | 0,5154 | 0,5676 |
| `delvix_cyber` | 14.538 | 0,3617 | 0,3307 | 0,3752 | **0,3911** |
| `liveqa_moderation` | 1.000 | **0,6270** | 0,3440 | 0,3150 | 0,4290 |
| `tamarillo_refusal` | 5.065 | **0,6746** | 0,5179 | 0,4956 | 0,5019 |
| `tamarillo_routing` | 2.390 | **0,5067** | 0,3008 | 0,4577 | 0,4707 |

- FT v3 (12 run, 10.612 baris, sel uji kunci; `arm2-ft` = Next-Laya):

| Sel | n | Next-Laya | Laya | Julia 1 | Bekko |
|---|---:|---:|---:|---:|---:|
| decisiongator test/yes_no | 480 | **0,7438** | 0,6708 | 0,5646 | 0,7083 |
| decisiongator test/choices | 80 | **0,7250** | 0,6125 | 0,4750 | 0,6625 |
| routing phi4_ood_test | 334 | **0,9820** | 0,9491 | 0,9671 | 0,9581 |
| refusal phi4_disclaimer_stress | 252 | 0,7421 | **0,9881** | 0,6548 | 0,7857 |

- Validasi/sintetis FT v3: decisiongator val/yes_no (n=352) 0,7727 / 0,7045 / 0,5795 / 0,7273; val/choices (n=34) 0,6176 / 0,6176 / 0,3824 / 0,6471; routing val (n=414), refusal synth_stress_test (n=534), synth_val (n=173) semuanya 1,0000 untuk keempat model.
- JEV v4 (zero-shot, suite publik 0.3): public decision_index 1,61; raw 18,31; breadth skill 1,56; coverage 0,5078; 140.178 dinilai (ok 87.640; unsupported 52.538); 43 benchmark; 0 error; 9 benchmark tanpa jawaban. Skor bukan Full score dan bukan estimasi suite bersih.
- Waktu fresh arena (satu run 2×T4, 29.284 baris / 29.194 berlabel, batch 16, termasuk prapemrosesan; `results-summary/v3-fresh-compare/stats/model_summary.csv`, `stats/summary.json`): Next-Laya 196,7 detik (143,72 juta parameter, akurasi overall 0,5028773); Laya 203,8 detik (321,9 juta; 0,41440022); Julia 1 338,7 detik (144,29 juta; 0,43426732); Bekko 418,4 detik (68,0 juta; 0,46084812).
- Waktu test loop DecisionBank (run terpisah, 21.399 baris, 2×T4, batch/GPU 16; deskriptif): Next-Laya 122,0 detik (`results-summary/v2-decisionbank-nextera-full/eval-after.log`), Laya zero-shot 122,7 detik (`results-summary/v4-laya-donor-decisionbank/a1-zs/eval-zs.log`), Laya full fine-tune 116,9 detik (`results-summary/v4-laya-donor-decisionbank/a2-ft/eval-after.log`).
- Latensi JEV v4 (in-process, tidak termasuk model loading, tanpa pembanding baseline; `results-summary/v5-jev-decision-index/jev-summary.json`): median 36,2 ms, p95 62,8 ms, rata-rata 43,3 ms.

</details>

## Isi folder

| Path | Isi |
|---|---|
| `notebooks/01-decisionbank-nextera.ipynb` | Notebook Next-Laya dengan 24.000 baris latih |
| `notebooks/02-decisionbank-nextera-full.ipynb` | Notebook Next-Laya dengan seluruh 213.777 baris latih |
| `results-summary/v1-decisionbank-nextera/` | Ringkasan hasil 24.000 baris |
| `results-summary/v2-decisionbank-nextera-full/` | Ringkasan hasil 213.777 baris + perbandingan |
| `docs/01-arm-decisionbank-nextera.md`, `docs/02-arm-decisionbank-nextera-full.md` | Laporan lengkap kedua run Next-Laya |
| `docs/03-fresh-comparison-protocol.md`, `docs/04-fresh-comparison-results.md` | Protokol dan hasil perbandingan fresh |
| `docs/05-statistical-analysis.md` | Analisis statistik fresh v3 |
| `docs/06-sota-hardening-protocol.md` | Protokol beku + amendemen append-only (§7 lisensi, §9 JEV, §13 cacat SGD, §14 erratum, §15–§21 catatan rilis) |
| `docs/07-phase2-results.md` | Hasil Phase 2 tervalidasi (FT v3, A1/A2, JEV v4) |
| `docs/figures/` | Gambar hasil: chart ringkas baru + heatmap/Pareto teknis + banner |
| `scripts/build_plain_charts.py` | Generator chart ringkas dari statistik committed |
| `notebooks/03-fresh-compare.ipynb`, `notebooks/04-fresh-ft.ipynb` | Notebook fresh compare dan RUN_FT v3 |
| `notebooks/05-laya-donor-a1.ipynb`, `notebooks/06-laya-donor-a2.ipynb` | Notebook Laya A1 zero-shot dan A2 full fine-tune |
| `notebooks/07-jev-decision-index-colab.ipynb` | Notebook Colab historis (tidak dipakai) |
| `notebooks/08-jev-decision-index-kaggle.ipynb` | Notebook JEV Decision Index public 0.3 (zero-shot, 2×T4) |
| `results-summary/v3-fresh-compare/stats/` | Statistik fresh v3 + `robustness/` |
| `results-summary/v4-fresh-ft/` | RUN_FT v3 (12/12) + `stats/` |
| `results-summary/v4-laya-donor-decisionbank/` | Metrik/stats A1/A2 terkoreksi |
| `results-summary/v5-jev-decision-index/` | Ringkasan JEV v4; artefak besar lokal/gitignored |
| `scripts/stat_fresh_compare.py`, `scripts/stat_robustness.py`, `scripts/stat_phase2_fresh_ft.py` | Skrip statistik dan gambar teknis |
| `scripts/laya_decisionbank_donor.py`, `scripts/recompute_laya_decisionbank_eval.py` | Harness Laya A1/A2 dan koreksi label-order |
| `scripts/jev_next_laya_engine.py`, `scripts/jev_kaggle_two_gpu.py` | Adapter JEV + helper 2 GPU |
| `scripts/upload_next_laya_hf.py` | Uploader HF dengan guard `--public` + `--i-have-license-clearance` |
| `requirements-kaggle.txt`, `requirements-analysis.txt` | Pin lingkungan Kaggle 2×T4 dan analisis CPU |
| `environments/kaggle-run-versions.json` | Versi paket dari run Kaggle |
| `huggingface/README.md` | Sumber model card HF (`keinan21/next-laya`) |
| `NOTICE.md` | Notice lisensi/provenance (bukan lisensi) |
| `MANIFEST.sha256`, `MANIFEST.json` | Ledger SHA-256 artefak rilis + provenance |
| `scripts/build_manifest_sha256.py`, `scripts/check_release.sh` | Generator/verifikasi ledger dan cek rilis |
| `tests/`, `Makefile`, `.github/workflows/checks.yml` | Unit test CPU, target lokal, CI |

## Reproduksi

### Analisis CPU (statistik dan gambar)

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements-analysis.txt
python3 scripts/stat_fresh_compare.py
python3 scripts/stat_robustness.py
python3 scripts/stat_phase2_fresh_ft.py
python3 scripts/laya_decisionbank_donor.py analyze \
  --a2-dir results-summary/v4-laya-donor-decisionbank/a2-ft \
  --a1-dir results-summary/v4-laya-donor-decisionbank/a1-zs \
  --ref-dir results/arm2-decisionbank-nextera-full/out \
  --out results-summary/v4-laya-donor-decisionbank/stats
python3 scripts/build_plain_charts.py
```

Skrip statistik membutuhkan prediksi mentah per baris dari unduhan kernel (lokal, gitignored); default path-nya menunjuk ke `/tmp/opencode/...`. Chart ringkas di `docs/figures/plain_*.png` dibangun dari file statistik committed tanpa prediksi mentah. Artefak committed yang masuk ledger adalah CSV/JSON ringkasan dan gambar; prediksi mentah, zip, tarball, dan bobot tidak di-commit. Rincian pola yang dikecualikan ada di [Verifikasi artefak](#verifikasi-artefak).

### Kernel Kaggle (2×T4)

```bash
pip install -r requirements-kaggle.txt
```

- Jangan `pip install torch` di Kaggle: torch/CUDA berasal dari image Kaggle; notebook 04–06 dan 08 memeriksa ketat `torch == 2.11.0+cu130`, `transformers==5.20.2`, `laya==0.7.0`.
- `laya 0.7.0` dipasang dari wheel resmi `laya-0.7.0-py3-none-any.whl` (sha256 `628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7`, dataset privat `next-laya-laya-wheel`).
- Latih/eval paralel wajib 2×T4: `torchrun --standalone --nproc_per_node=2`, tanpa fallback 1 GPU (gagal loud bila GPU < 2 atau `world_size != 2`).

## Verifikasi artefak

```bash
python3 scripts/build_manifest_sha256.py --check
sha256sum -c MANIFEST.sha256
bash scripts/check_release.sh
python3 -m unittest discover -s tests -v
```

- Scope `MANIFEST.sha256`/`MANIFEST.json`: `README.md`, `NOTICE.md`, `.gitignore`, docs, figures, `data/manifests/audit.json`, `results-summary/**` dikurangi pola mentah, `scripts/*.py` + `scripts/check_release.sh`, notebooks, `huggingface/README.md`, requirements, `environments/`, `Makefile`, CI, tests.
- `MANIFEST.sha256`, `MANIFEST.json`, dan `scripts/build_manifest_sha256.py` dikecualikan dari ledger sendiri. Eksklusi lain: `results/**`, `raw/**`, bobot (`*.safetensors`, `*.pt`), `*.zip`, serta di bawah `results-summary/` pola `*.jsonl`, `*.jsonl.gz`, `*.tar.gz`, `*.tgz`, `*.tar.gz.sha256`; ditambah `.slim/`, `__pycache__/`, file gitignored lain, dan `data/manifests/*.jsonl` (gitignored; dibangun ulang dari raw terpin + `data/manifests/audit.json` via `scripts/build_manifests.py`).
- Hash mengesahkan byte saat generasi; regenerate `MANIFEST` setelah setiap edit; `MANIFEST.json` mencatat git HEAD dan status dirty.
- Verifikasi manual HF (butuh network/token, tidak di CI): bandingkan sha256 README remote dengan `sha256sum huggingface/README.md`, mis.:
  `python3 -c 'import hashlib,pathlib; from huggingface_hub import hf_hub_download; p=hf_hub_download("keinan21/next-laya","README.md",repo_type="model"); print(hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest())'`.

## Provenance data dan lisensi

- **DecisionBank** (`jgeuter/DecisionBank`) berlisensi campuran (`license: other`, `mixed`): ada subset `unknown`, non-komersial (`non-commercial`), research-only, dan `cc-by-nc`. Dataset card menyatakan: **"Do not use this data commercially."** Lisensi dan clearance belum terselesaikan (*unresolved*). **Tidak ada izin eksplisit untuk redistribusi bobot turunan**.
- **Upload publik HF** (`keinan21/next-laya`) dilakukan **atas arahan pengguna** (2026-12-28) meskipun audit lisensi belum selesai; risiko dicatat di model card, `docs/06` §7, dan [`NOTICE.md`](NOTICE.md). Ini bukan clearance; tidak untuk komersial.
- **Dataset fresh v3** (tidak dipakai melatih Next-Laya): Delvix non-komersial riset, Chris0035 CC-BY-4.0, Tamarillo Apache-2.0, DecisionGator/LiveQA CC0. Lisensi dataset ini **tidak tercakup lisensi bobot HF**.
- **Upstream:** `RikkaBotan/NexteraBERTv2-base` MIT; model Laya dan paket `laya` Apache-2.0.
- **Tidak ada file `LICENSE` root**; kode repo belum dilisensikan ulang. Lihat [`NOTICE.md`](NOTICE.md), `docs/06` §7, dan bagian License pada [`huggingface/README.md`](huggingface/README.md).

## Langkah berikutnya

- **Multi-seed:** seed `20261224` baru satu-satunya; seed `20261225` dan `20261226` direncanakan. Varians baru dilaporkan setelah ≥3 seed selesai.
- **Truncation dan tipe `score`:** tetap batasan utama; uji complete-case mempertahankan arah hasil.
- **Lisensi:** status DecisionBank campuran/unknown/non-komersial belum selesai; bobot publik HF atas arahan pengguna, bukan clearance.
- **JEV:** tetap eksploratif as-scored pada suite beku; bukan Full score, bukan klaim suite bersih.
