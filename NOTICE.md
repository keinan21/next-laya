# NOTICE

Proyek Next-Laya terdiri dari kode asli, dataset pihak ketiga, dan artefak
model turunan. File ini adalah **pemberitahuan status lisensi/provenance**,
bukan lisensi, dan tidak memberikan izin apa pun.

## Tidak ada lisensi untuk bobot model dan data

- **Tidak ada lisensi yang diberikan** untuk bobot model (`model.safetensors`
  atau artefak turunannya) maupun untuk data latih.
- Tidak ada file `LICENSE` di root repo ini. Kode asli repo belum dilisensikan
  ulang dan tidak diberi lisensi permissive apa pun; keputusan lisensi kode
  menunggu keputusan pengguna. File `NOTICE.md` ini tidak mengubah status itu.

## DecisionBank — lisensi campuran, non-komersial, belum ada clearance

- Bobot arm 2/arm 1 dilatih pada `jgeuter/DecisionBank` (revisi
  `fbeee67758966fe78bfb008b28fc771924c0bc71`, subset `DecisionBank-260k`),
  yang berlabel `license: other (mixed)` dengan subset `unknown`,
  `non-commercial`, `research-only`, dan `cc-by-nc`.
- Dataset card DecisionBank menyatakan: **"Do not use this data commercially."**
- Tidak ada izin eksplisit untuk redistribusi **bobot turunan** (derived
  weights); **redistribution clearance belum ada / belum terselesaikan**.
- Publikasi bobot di Hugging Face (`https://huggingface.co/keinan21/next-laya`)
  dilakukan **atas arahan eksplisit pengguna** (2026-12-28) meskipun audit
  lisensi belum selesai. Publikasi tersebut **bukan clearance** dan tidak
  menghapus kewajiban/restriksi data latih DecisionBank. Risiko lisensi tetap
  ada dan belum terselesaikan.

## Lisensi upstream dan dataset pihak ketiga

- Encoder `RikkaBotan/NexteraBERTv2-base`: MIT.
- Model Laya (`convaiinnovations/laya-multilingual`) dan paket `laya`: Apache-2.0.
- Dataset perbandingan fresh v3 (tidak dipakai melatih arm 2): Delvix
  non-komersial riset, Chris0035 CC-BY-4.0, Tamarillo (routing/refusal)
  Apache-2.0, DecisionGator CC0, LiveQA CC0 (lihat tabel di `docs/03`).
  Lisensi dataset ini tidak tercakup oleh status/lisensi bobot HF dan tetap
  berlaku untuk masing-masing dataset.

## Rujukan

- Model card HF: `huggingface/README.md` (bagian License and usage).
- Protokol lisensi/rilis: `docs/06-sota-hardening-protocol.md` §7.
- Hasil Phase 2: `docs/07-phase2-results.md`.

Dokumen ini ada di repo proyek, bukan di repo model HF.
