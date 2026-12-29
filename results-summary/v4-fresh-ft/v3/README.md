# RUN_FT v3 — 12/12 complete (2026-12-29)

- Kernel: `muhammadyusufsintara/next-laya-fresh-ft` v3, COMPLETE 2026-12-29 ~05:37 UTC
- 12/12 run `complete` (`ft_failed=0, eval_failed=0, merge_failed=0, timeout=0, not_run=0`), seed `20261224`.
- 2-GPU T4×2 proof on every run: `world_size=2`, `device_count=2`, rank 0 device 0, rank 1 device 1, both Tesla T4, peak allocated 1830–9695 MB (per-run `runs/<run>/ft_evidence/rank_info_rank*.json`).
- Validasi statistik: 12/12 valid complete, 12/12 × locked cells (36 baris metrik), 27/27 primary tests, 10.612 baris eval total; max |acc diff| vs metrics = 0.0.

## File di direktori ini

- `next-laya-fresh-ft-results.zip` — arsip output kernel (sha256 `8b63321039fb5d4ecdeb87f06fc58adcde787c3de9cbf91b31791f34160327be`)
- `kernel-v3.log` — log kernel (sha256 `fd6c93ff62b209e16c06e1d73d0df276ad85355574fb8f2851cb4ba8ee5bb041`)
- `manifest.json` — manifest 12 run (sha256 `28ced6d1679aee6f9379b81af2b94311f931a618bfb91cfc34d6c1626a44df59`)

## Artefak terkait

- Ringkasan + uji statistik: `../stats/` (`summary.md`, `summary.json`, `cell_tests.csv`, `model_summary.csv`, `run_status.csv`, `adaptation_descriptive.csv`, `validation.json`)
- Artefak kecil per-run (metrics, ft-result, rank proof): `../runs/ft-<model>-<ds>/`
- Arsip v2 (9/12 complete, 3 Laya `eval_failed`): `../v2/`

## Catatan

- v2 dan v3 adalah eksekusi penuh dari 12 run dengan resep terkunci yang sama; v3 dijalankan setelah perbaikan preservasi `act_costs` pada `scripts/fresh_compare.py`. Metrik v3 adalah hasil resmi yang dianalisis di `../stats/`; v2 disimpan sebagai riwayat kegagalan.
- Beberapa sel v2 vs v3 berbeda kecil pada model non-bekko karena nondeterminisme GPU; bekko identik. Semua 12 run v3 valid dan lengkap.
