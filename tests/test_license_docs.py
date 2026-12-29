"""License/provenance documentation contract tests (Phase 3 release hygiene)."""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def flat(text: str) -> str:
    return " ".join(text.split())


def after(text: str, marker: str) -> str:
    index = text.index(marker)
    return text[index:]


def section(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    finish = text.index(end, begin)
    return text[begin:finish]


AFFIRMATIVE_CLEARANCE = (
    "commercial use is permitted",
    "is cleared for commercial use",
    "is cleared for redistribution",
    "license granted",
    "licence granted",
    "boleh digunakan untuk komersial",
    "izin komersial diberikan",
    "lisensi diberikan untuk",
    "redistribution is permitted",
)


class LicenseNoticeContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notice = read("NOTICE.md")
        cls.readme = read("README.md")
        cls.hf = read("huggingface/README.md")
        cls.docs06 = read("docs/06-sota-hardening-protocol.md")
        cls.docs01 = read("docs/01-arm-decisionbank-nextera.md")
        cls.docs02 = read("docs/02-arm-decisionbank-nextera-full.md")
        cls.docs03 = read("docs/03-fresh-comparison-protocol.md")
        cls.docs04 = read("docs/04-fresh-comparison-results.md")
        cls.docs05 = read("docs/05-statistical-analysis.md")

    def test_notice_file_exists_and_is_not_a_license(self):
        self.assertTrue((ROOT / "NOTICE.md").is_file())
        flat_notice = flat(self.notice)
        for phrase in (
            "bukan lisensi",
            "tidak memberikan izin apa pun",
            "Tidak ada lisensi yang diberikan",
            "Tidak ada file `LICENSE` di root repo ini",
            "Do not use this data commercially",
            "redistribution clearance belum ada / belum terselesaikan",
            "bukan clearance",
            "atas arahan eksplisit pengguna",
            "Risiko lisensi tetap ada dan belum terselesaikan",
            "MIT",
            "Apache-2.0",
            "CC-BY-4.0",
            "Delvix",
            "CC0",
            "tidak tercakup",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, flat_notice)

    def test_no_root_license_files(self):
        for name in ("LICENSE", "LICENSE.md", "COPYING", "COPYING.md"):
            with self.subTest(name=name):
                self.assertFalse((ROOT / name).exists())

    def test_non_commercial_statement_present(self):
        for rel, text in (
            ("README.md", self.readme),
            ("NOTICE.md", self.notice),
            ("huggingface/README.md", self.hf),
            ("docs/05-statistical-analysis.md", self.docs05),
            ("docs/01-arm-decisionbank-nextera.md", self.docs01),
            ("docs/02-arm-decisionbank-nextera-full.md", self.docs02),
            ("docs/04-fresh-comparison-results.md", self.docs04),
        ):
            with self.subTest(file=rel):
                self.assertIn("Do not use this data commercially", flat(text))

    def test_docs03_records_fresh_dataset_licenses(self):
        flat03 = flat(self.docs03)
        for needle in (
            "Delvix",
            "non-komersial riset",
            "Chris0035 CC-BY-4.0",
            "Tamarillo Apache-2.0",
            "DecisionGator/LiveQA CC0",
            "tidak tercakup",
            "bukan clearance",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, flat03)

    def test_mixed_unknown_noncommercial_unresolved_wording(self):
        for rel, text in (
            ("README.md", self.readme),
            ("NOTICE.md", self.notice),
            ("huggingface/README.md", self.hf),
            ("docs/01-arm-decisionbank-nextera.md", self.docs01),
            ("docs/02-arm-decisionbank-nextera-full.md", self.docs02),
            ("docs/06-sota-hardening-protocol.md", self.docs06),
        ):
            flat_text = flat(text).lower()
            with self.subTest(file=rel):
                for word in ("unknown", "clearance"):
                    self.assertIn(word, flat_text, f"{rel}: missing {word}")
                self.assertTrue(
                    "mixed" in flat_text or "campuran" in flat_text,
                    f"{rel}: missing mixed/campuran",
                )
                self.assertTrue(
                    "non-commercial" in flat_text or "non-komersial" in flat_text,
                    f"{rel}: missing non-commercial/non-komersial",
                )
                self.assertTrue(
                    "unresolved" in flat_text
                    or "belum terselesaikan" in flat_text
                    or "belum selesai" in flat_text,
                    f"{rel}: missing unresolved/belum terselesaikan/belum selesai",
                )

    def test_no_affirmative_clearance_claims(self):
        for rel, text in (
            ("README.md", self.readme),
            ("NOTICE.md", self.notice),
            ("huggingface/README.md", self.hf),
            ("docs/01-arm-decisionbank-nextera.md", self.docs01),
            ("docs/02-arm-decisionbank-nextera-full.md", self.docs02),
            ("docs/05-statistical-analysis.md", self.docs05),
            ("docs/06-sota-hardening-protocol.md", self.docs06),
        ):
            flat_text = flat(text).lower()
            for phrase in AFFIRMATIVE_CLEARANCE:
                with self.subTest(file=rel, phrase=phrase):
                    self.assertNotIn(phrase, flat_text)

    def test_docs06_section7_frozen_private_and_post_audit_note(self):
        sec7 = section(self.docs06, "## 7. Rilis bobot dan lisensi", "## 8. Artefak dan reproduksi")
        for needle in (
            "repo **privat**",
            "Rilis publik hanya setelah ada dasar lisensi yang jelas",
            "Catatan pasca-audit (2026-12-28)",
            "kini **publik**",
            "tidak ada izin komersial/redistribusi yang jelas",
            "Risiko lisensi tetap ada",
            "bukan sebagai izin lisensi",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, flat(sec7))

    def test_docs06_section15_release_hygiene_note(self):
        sec15 = after(self.docs06, "## 15. Amendemen pasca-Phase 2")
        flat15 = flat(sec15)
        for needle in (
            "`NOTICE.md` ditambahkan (bukan lisensi; tidak ada `LICENSE` root)",
            "Do not use this data commercially",
            "tidak ada clearance redistribusi bobot turunan",
            "bukan clearance",
            "MANIFEST.sha256",
            "scripts/build_manifest_sha256.py",
            "scripts/check_release.sh",
            "tests/",
            "requirements-kaggle.txt",
            "requirements-analysis.txt",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, flat15)

    def test_huggingface_card_license_metadata_and_upstream(self):
        yaml_head = self.hf.split("---", 2)[1]
        for needle in (
            "license: other",
            "license_name: decisionbank-mixed-research-only",
            "license_link: https://huggingface.co/datasets/jgeuter/DecisionBank",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, yaml_head)
        flat_hf = flat(self.hf)
        for needle in (
            "Do not use this data commercially",
            "not cleared for commercial use or redistribution",
            "no license clearance is implied",
            "publicly at the user's direction",
            "research-only pending clearance",
            "RikkaBotan/NexteraBERTv2-base",
            "MIT",
            "Apache-2.0",
            "NexteraBERTv2-base",
            "Laya donor",
            "NOTICE.md",
            "NOTICE file lives in the project repo, not in this model repo",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, flat_hf)
        for stale in (
            "Do not use this data commercially is waived",
            "commercial use is permitted",
        ):
            with self.subTest(stale=stale):
                self.assertNotIn(stale, flat_hf)

    def test_readme_status_license_and_upstream(self):
        flat_readme = flat(self.readme)
        for needle in (
            "Status: Phase 2 selesai",
            "Laya-FT/A2 signifikan lebih akurat daripada arm2-FT",
            "−3,79 pp",
            "keinan21/next-laya",
            "atas arahan pengguna",
            "Provenance data dan lisensi",
            "Do not use this data commercially",
            "Tidak ada izin eksplisit untuk redistribusi bobot turunan",
            "RikkaBotan/NexteraBERTv2-base",
            "MIT",
            "Apache-2.0",
            "CC-BY-4.0",
            "CC0",
            "Delvix",
            "Tidak ada file `LICENSE` root",
            "NOTICE.md",
            "docs/06` §7",
            "tidak tercakup lisensi bobot HF",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, flat_readme)
        self.assertNotIn("belum boleh dirilis ke HF sebelum audit", flat_readme)

    def test_docs01_and_docs02_public_upload_and_no_clearance(self):
        for rel, text in (
            ("docs/01-arm-decisionbank-nextera.md", self.docs01),
            ("docs/02-arm-decisionbank-nextera-full.md", self.docs02),
        ):
            flat_text = flat(text)
            with self.subTest(file=rel):
                for needle in (
                    "keinan21/next-laya",
                    "**publik**",
                    "arahan",
                    "tidak ada izin komersial/redistribusi yang jelas",
                    "NOTICE.md",
                    "`docs/06` §7",
                    "belum terselesaikan",
                ):
                    self.assertIn(needle, flat_text)

    def test_docs03_addendum_contract(self):
        text = self.docs03
        self.assertIn("(belum dijalankan)", text)  # frozen body retained
        add = flat(after(text, "## Addendum pasca-run (2026-12-29)"))
        for needle in (
            "RUN_FT",
            "v4-fresh-ft",
            "v4-laya-donor-decisionbank",
            "v5-jev-decision-index",
            "docs/07-phase2-results.md",
            "NOTICE.md",
            "Delvix",
            "CC-BY-4.0",
            "Apache-2.0",
            "CC0",
            "tidak tercakup",
            "bukan clearance",
            "arahan pengguna",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, add)

    def test_docs04_addendum_contract(self):
        add = flat(after(self.docs04, "## Addendum pasca-Phase 2 (2026-12-29)"))
        for needle in (
            "`RUN_FT` v3 complete 12/12",
            "0.8026",
            "0.7646",
            "−3,79 pp",
            "docs/07-phase2-results.md",
            "NOTICE.md",
            "Do not use this data commercially",
            "tidak tercakup lisensi bobot HF",
            "belum ada clearance redistribusi",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, add)

    def test_docs05_addendum_contract(self):
        add = flat(after(self.docs05, "## Addendum Phase 2 (2026-12-29)"))
        for needle in (
            "v4-fresh-ft",
            "v4-laya-donor-decisionbank",
            "docs/07-phase2-results.md",
            "NOTICE.md",
            "−3,79 pp",
            "Do not use this data commercially",
            "belum ada clearance",
            "arahan pengguna",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, add)

    def test_readme_folder_reproduction_and_verification_sections(self):
        flat_readme = flat(self.readme)
        for needle in (
            "## Reproduksi",
            "## Verifikasi artefak",
            "notebooks/04-fresh-ft.ipynb",
            "notebooks/05-laya-donor-a1.ipynb",
            "notebooks/06-laya-donor-a2.ipynb",
            "notebooks/07-jev-decision-index-colab.ipynb",
            "notebooks/08-jev-decision-index-kaggle.ipynb",
            "docs/05-statistical-analysis.md",
            "docs/06-sota-hardening-protocol.md",
            "docs/07-phase2-results.md",
            "huggingface/README.md",
            "tests/",
            "MANIFEST.sha256",
            "MANIFEST.json",
            "NOTICE.md",
            "requirements-kaggle.txt",
            "requirements-analysis.txt",
            "python3 scripts/build_manifest_sha256.py --check",
            "bash scripts/check_release.sh",
            "python3 -m unittest discover -s tests -v",
            "scripts/build_manifest_sha256.py`",
            "dikecualikan dari ledger sendiri",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, flat_readme)


class UploaderPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        script = ROOT / "scripts" / "upload_next_laya_hf.py"
        spec = importlib.util.spec_from_file_location("upload_next_laya_hf", script)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        cls.module = module
        cls.source = script.read_text(encoding="utf-8")

    def test_docstring_policy_contract(self):
        doc = flat(self.module.__doc__ or "")
        for needle in (
            "Policy",
            "private repo by default",
            "--i-have-license-clearance",
            "user override",
            "no derived-weight redistribution clearance",
            "not a clearance",
            "never print tokens",
            "unresolved",
        ):
            with self.subTest(needle=needle):
                self.assertIn(needle, doc)

    def test_cli_flags_default_private_and_public_gate(self):
        parser_args = self.module.parse_args
        defaults = parser_args([])
        self.assertTrue(defaults.private)
        self.assertFalse(defaults.public)
        self.assertFalse(defaults.i_have_license_clearance)
        self.assertFalse(defaults.dry_run)

        public = parser_args(["--public", "--i-have-license-clearance"])
        self.assertTrue(public.public)
        self.assertTrue(public.i_have_license_clearance)

    def test_public_custom_help_mentions_assertion_not_clearance(self):
        self.assertIn("NOT a license", self.source)
        self.assertIn("DecisionBank terms remain unresolved", self.source)
        self.assertIn("--i-have-license-clearance", self.source)


if __name__ == "__main__":
    unittest.main()
