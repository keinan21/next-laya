"""Static, CPU-only checks for the committed notebooks (JSON, AST, contracts)."""

from __future__ import annotations

import ast
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"

EXPECTED_TORCH = "2.11.0+cu130"
EXPECTED_TRANSFORMERS = "5.20.2"
EXPECTED_LAYA = "0.7.0"
WEIGHTS_SHA256 = "85f24b4c3cfec19c52e11870dfc7d6daa0fa3b113760778088c7630041eae06f"
LAYA_WHEEL_SHA256 = "628fd1ff83de20ba7d280637707851790af96c7a280c542164c52eb0e86928f7"
ADAPTER_SHA256 = "f5efc6aa6a473362c15266dd67174a5eed9ee2ba17794daf0a57fa60a4548237"
HELPER_SHA256 = "d8752cadb40b2fdae540db64056a712b27f7c64c506de9d7725e889c520406b8"


def load_nb(name):
    path = NOTEBOOKS / name
    return json.loads(path.read_text(encoding="utf-8"))


def cell_sources(nb):
    for cell in nb.get("cells", []):
        src = cell.get("source", "")
        yield cell.get("cell_type"), "".join(src) if isinstance(src, list) else src


def all_text(nb):
    return "\n".join(src for _, src in cell_sources(nb))


def code_text(nb):
    return "\n".join(src for kind, src in cell_sources(nb) if kind == "code")


def sanitize_code(src):
    """Strip IPython line magics/shell escapes so ast.parse accepts the cell."""
    lines = src.splitlines()
    if lines and lines[0].lstrip().startswith("%%"):
        return "pass\n"
    out = []
    for line in lines:
        if line.startswith("%") or line.startswith("!"):
            out.append("pass")
        else:
            out.append(line)
    return "\n".join(out)


class NotebookStructureTests(unittest.TestCase):
    def test_all_notebooks_are_valid_json_with_expected_metadata(self):
        paths = sorted(NOTEBOOKS.glob("*.ipynb"))
        self.assertEqual(
            [p.name for p in paths],
            [
                "01-decisionbank-nextera.ipynb",
                "02-decisionbank-nextera-full.ipynb",
                "03-fresh-compare.ipynb",
                "04-fresh-ft.ipynb",
                "05-laya-donor-a1.ipynb",
                "06-laya-donor-a2.ipynb",
                "07-jev-decision-index-colab.ipynb",
                "08-jev-decision-index-kaggle.ipynb",
            ],
        )
        for path in paths:
            with self.subTest(notebook=path.name):
                nb = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(nb.get("nbformat"), 4)
                self.assertEqual(nb.get("nbformat_minor"), 5)
                md = nb.get("metadata", {})
                self.assertEqual(md.get("kernelspec", {}).get("name"), "python3")
                cells = nb.get("cells", [])
                self.assertIsInstance(cells, list)
                self.assertGreater(len(cells), 0)
                kinds = [c.get("cell_type") for c in cells]
                self.assertIn("code", kinds)
                self.assertIn("markdown", kinds)
                for cell in cells:
                    self.assertIn(cell.get("cell_type"), ("code", "markdown", "raw"))
                    src = cell.get("source", "")
                    self.assertIsInstance(src, (str, list))
                    if isinstance(src, list):
                        self.assertTrue(all(isinstance(line, str) for line in src))
                    else:
                        self.assertIsInstance(src, str)

    def test_all_code_cells_parse_after_magic_preprocessing(self):
        for path in sorted(NOTEBOOKS.glob("*.ipynb")):
            nb = json.loads(path.read_text(encoding="utf-8"))
            for idx, (kind, src) in enumerate(cell_sources(nb)):
                if kind != "code":
                    continue
                with self.subTest(notebook=path.name, cell=idx):
                    cleaned = sanitize_code(src)
                    self.assertTrue(cleaned.strip(), "empty code cell")
                    ast.parse(cleaned, filename=f"{path.name}:cell{idx}")

    def test_no_cuda_visible_devices_override(self):
        for path in sorted(NOTEBOOKS.glob("*.ipynb")):
            text = code_text(json.loads(path.read_text(encoding="utf-8")))
            with self.subTest(notebook=path.name):
                self.assertNotIn("CUDA_VISIBLE_DEVICES", text)

    def test_newer_two_gpu_notebooks_have_no_loose_device_checks(self):
        # Notebooks 01-03 historically fail loud with `< 2`; 04/05/06/08 must
        # require exactly two T4s and never silently accept one GPU.
        forbidden = (
            "device_count() < 2",
            "device_count() == 1",
            "min(2,",
            "device_count() or 1",
        )
        for name in (
            "04-fresh-ft.ipynb",
            "05-laya-donor-a1.ipynb",
            "06-laya-donor-a2.ipynb",
            "08-jev-decision-index-kaggle.ipynb",
        ):
            text = code_text(load_nb(name))
            for pattern in forbidden:
                with self.subTest(notebook=name, pattern=pattern):
                    self.assertNotIn(pattern, text)


class Notebook04FreshFtTests(unittest.TestCase):
    def setUp(self):
        self.nb = load_nb("04-fresh-ft.ipynb")
        self.text = all_text(self.nb)

    def test_locked_run_configuration(self):
        self.assertIn("RUN_ZS = False", self.text)
        self.assertIn("RUN_FT = True", self.text)
        self.assertIn("SEED = 20261224", self.text)
        self.assertIn("SEED_ALLOWLIST = (20261224, 20261225, 20261226)", self.text)
        self.assertIn(
            'assert RUN_FT and not RUN_ZS and SEED in SEED_ALLOWLIST, "guard RUN_FT/seed salah"',
            self.text,
        )
        self.assertIn('DATASET_ORDER = ("refusal", "routing", "decisiongator")', self.text)
        self.assertIn('MODEL_ORDER = ("arm2", "laya", "julia", "bekko")', self.text)
        self.assertIn('"schema": "next-laya-fresh-ft-manifest/1"', self.text)
        self.assertIn('"seed": SEED', self.text)
        self.assertIn("12 run", self.text)

    def test_two_gpu_gate_and_rank_proof_validation(self):
        self.assertIn("ndev = torch.cuda.device_count()", self.text)
        self.assertIn("if ndev != 2:", self.text)
        self.assertIn(
            'raise RuntimeError(f"butuh tepat 2 GPU (Kaggle T4 x2); terdeteksi {ndev}")',
            self.text,
        )
        self.assertIn("def validate_rank_info(ri, rank, model):", self.text)
        self.assertIn('if ri.get("world_size") != 2:', self.text)
        self.assertIn('if ri.get("device_count") != 2:', self.text)
        self.assertIn('if "T4" not in str(ri.get("device_name", "")):', self.text)
        self.assertIn("--nproc_per_node=2", self.text)
        self.assertIn("torchrun", self.text)
        self.assertIn("tanpa fallback 1 GPU", self.text)
        self.assertIn(WEIGHTS_SHA256, self.text)

    def test_script_hashes_are_not_pinned_here(self):
        # Only the model weight hash is pinned in notebook 04.
        import re

        hashes = set(re.findall(r"\b[0-9a-f]{64}\b", self.text))
        self.assertEqual(hashes, {WEIGHTS_SHA256})


class Notebook05LayaA1Tests(unittest.TestCase):
    def setUp(self):
        self.nb = load_nb("05-laya-donor-a1.ipynb")
        self.text = all_text(self.nb)

    def test_version_pins(self):
        self.assertIn(f'EXPECTED_TORCH = "{EXPECTED_TORCH}"', self.text)
        self.assertIn(f'EXPECTED_TRANSFORMERS = "{EXPECTED_TRANSFORMERS}"', self.text)
        self.assertIn(f'EXPECTED_LAYA = "{EXPECTED_LAYA}"', self.text)
        self.assertIn('PAKET = ["laya==0.7.0", "transformers==5.20.2"', self.text)
        self.assertIn('if str(pkg_ver("transformers")) != EXPECTED_TRANSFORMERS:', self.text)
        self.assertIn('if str(pkg_ver("laya")) != EXPECTED_LAYA:', self.text)
        self.assertIn('if before_torch != EXPECTED_TORCH:', self.text)
        self.assertIn('if after_torch != EXPECTED_TORCH:', self.text)
        self.assertIn("SEED = 20261224", self.text)

    def test_two_gpu_gate_and_no_fallback(self):
        self.assertIn("n_gpu = int(torch.cuda.device_count())", self.text)
        self.assertIn('if n_gpu != 2 or names != ["Tesla T4", "Tesla T4"]:', self.text)
        self.assertIn(
            'raise RuntimeError("A1 wajib tepat 2 GPU Tesla T4 (T4x2); '
            'terdeteksi %d %r; TIDAK ADA fallback 1 GPU"',
            self.text,
        )
        self.assertIn('cmd = ["torchrun", "--standalone", "--nproc_per_node=2"', self.text)
        self.assertIn('if int(x.get("world_size", 0)) != 2 or int(x.get("device_count", 0)) != 2:', self.text)
        self.assertIn('raise RuntimeError("rank proof world_size/device_count != 2: %r" % x)', self.text)
        self.assertIn('if x.get("device_name") != "Tesla T4":', self.text)
        self.assertIn('"device_count": 2', self.text)
        self.assertIn('"world_size": 2', self.text)
        self.assertIn('"torchrun": "torchrun --standalone --nproc_per_node=2"', self.text)
        self.assertIn('"no_1gpu_fallback": True', self.text)
        self.assertIn("Tidak ada fallback 1 GPU; gagal loud.", self.text)


class Notebook06LayaA2Tests(unittest.TestCase):
    def setUp(self):
        self.nb = load_nb("06-laya-donor-a2.ipynb")
        self.text = all_text(self.nb)

    def test_version_and_wheel_pins(self):
        self.assertIn(f'EXPECTED_TORCH = "{EXPECTED_TORCH}"', self.text)
        self.assertIn(f'EXPECTED_TRANSFORMERS = "{EXPECTED_TRANSFORMERS}"', self.text)
        self.assertIn(f'EXPECTED_LAYA = "{EXPECTED_LAYA}"', self.text)
        self.assertIn(f'LAYA_WHEEL_SHA = "{LAYA_WHEEL_SHA256}"', self.text)
        self.assertIn('_wheel_name = "laya-0.7.0-py3-none-any.whl"', self.text)
        self.assertIn('PAKET = ["transformers==5.20.2"', self.text)
        self.assertIn('if _wheel_sha != LAYA_WHEEL_SHA:', self.text)
        self.assertIn('raise RuntimeError("sha256 wheel %s != pin %s" % (_wheel_sha, LAYA_WHEEL_SHA))', self.text)
        self.assertIn("SEED = 20261224", self.text)

    def test_no_warmup_cosine_scheduler_contract(self):
        self.assertIn('"name": "CosineAnnealingLR"', self.text)
        self.assertIn('"warmup": False', self.text)
        self.assertIn('"T_max": 6682', self.text)
        self.assertIn('"eta_min": 1e-6', self.text)
        self.assertIn('"step": "scheduler.step() after each optimizer update"', self.text)
        self.assertIn("Scheduler **no-warmup**", self.text)
        self.assertIn("CosineAnnealingLR(T_max=6682, eta_min=1e-6)", self.text)
        self.assertIn(
            'if sched.get("name") != "CosineAnnealingLR" or '
            'sched.get("warmup") is not False or int(sched.get("T_max", -1)) != 6682:',
            self.text,
        )
        self.assertIn('gagal("train", "scheduler bukan CosineAnnealingLR no-warmup T_max=6682: %r" % (sched,))', self.text)
        self.assertIn("no-warmup cosine", self.text)
        self.assertNotIn('"warmup": True', self.text)

    def test_two_gpu_gate_train_and_eval_and_no_fallback(self):
        self.assertIn("n_gpu = int(torch.cuda.device_count())", self.text)
        self.assertIn('if n_gpu != 2 or names != ["Tesla T4", "Tesla T4"]:', self.text)
        self.assertIn(
            'raise RuntimeError("A2 wajib tepat 2 GPU Tesla T4 (T4x2); '
            'terdeteksi %d %r; TIDAK ADA fallback 1 GPU"',
            self.text,
        )
        self.assertIn('train_cmd = ["torchrun", "--standalone", "--nproc_per_node=2"', self.text)
        self.assertIn('cmd = ["torchrun", "--standalone", "--nproc_per_node=2"', self.text)
        self.assertIn('"no_1gpu_fallback": True', self.text)
        self.assertIn('"torchrun": "torchrun --standalone --nproc_per_node=2"', self.text)
        self.assertIn('"world_size": 2', self.text)
        # Train result validation and eval rank-proof validation.
        self.assertIn('gagal("train", "world_size != 2: %r" % res.get("world_size"))', self.text)
        self.assertIn(
            'if int(res.get("device_count", 0)) != 2 or any(int(x.get("device_count", 0)) != 2 for x in rank_devs):',
            self.text,
        )
        self.assertIn('if int(x.get("world_size", 0)) != 2 or int(x.get("device_count", 0)) != 2:', self.text)
        self.assertIn('raise RuntimeError("rank proof world_size/device_count != 2: %r" % x)', self.text)

    def test_only_wheel_hash_is_embedded(self):
        import re

        hashes = set(re.findall(r"\b[0-9a-f]{64}\b", self.text))
        self.assertEqual(hashes, {LAYA_WHEEL_SHA256})


class Notebook07HistoricalTests(unittest.TestCase):
    def test_historical_notebook_keeps_recorded_weight_hash(self):
        nb = load_nb("07-jev-decision-index-colab.ipynb")
        text = all_text(nb)
        self.assertIn(f'WEIGHTS_SHA256 = "{WEIGHTS_SHA256}"', text)
        # Historical Colab notebook pinned an older adapter; keep the literal as
        # a recorded historical artifact (do not require it to match current scripts).
        self.assertIn(
            'ADAPTER_SHA256 = "bb5da5982a6e3dd77347287cbbe9250160f0b5d7ea32897853078286297d51d7"',
            text,
        )
        self.assertIn("def sha256_file(path):", text)


class Notebook08JevKaggleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = load_nb("08-jev-decision-index-kaggle.ipynb")
        cls.text = all_text(cls.nb)

    def test_pins_and_embedded_script_hashes_match_scripts(self):
        self.assertIn(f'WEIGHTS_SHA256 = "{WEIGHTS_SHA256}"', self.text)
        self.assertIn(f'LAYA_VERSION = "{EXPECTED_LAYA}"', self.text)
        self.assertIn(f'LAYA_WHEEL_SHA256 = "{LAYA_WHEEL_SHA256}"', self.text)
        self.assertIn(f'EXPECTED_TORCH = "{EXPECTED_TORCH}"', self.text)
        self.assertIn(f'ADAPTER_SHA256 = "{ADAPTER_SHA256}"', self.text)
        self.assertIn(f'HELPER_SHA256 = "{HELPER_SHA256}"', self.text)

        adapter = ROOT / "scripts" / "jev_next_laya_engine.py"
        helper = ROOT / "scripts" / "jev_kaggle_two_gpu.py"
        adapter_actual = hashlib.sha256(adapter.read_bytes()).hexdigest()
        helper_actual = hashlib.sha256(helper.read_bytes()).hexdigest()
        self.assertEqual(adapter_actual, ADAPTER_SHA256)
        self.assertEqual(helper_actual, HELPER_SHA256)
        self.assertIn("if hashlib.sha256(_adapter_raw).hexdigest() != ADAPTER_SHA256:", self.text)
        self.assertIn("if hashlib.sha256(_helper_raw).hexdigest() != HELPER_SHA256:", self.text)
        self.assertIn('raise RuntimeError(f"SHA-256 file tidak cocok: {_p}")', self.text)
        self.assertIn("if str(torch.__version__) != EXPECTED_TORCH:", self.text)

    def test_two_gpu_preflight_and_torchrun(self):
        self.assertIn('raise RuntimeError("CUDA tidak tersedia; notebook ini wajib 2xT4 CUDA")', self.text)
        self.assertIn("GPU_COUNT = int(torch.cuda.device_count())", self.text)
        self.assertIn("if GPU_COUNT != 2:", self.text)
        self.assertIn(
            'raise RuntimeError(f"wajib tepat 2 GPU T4; terdeteksi {GPU_COUNT}; TIDAK ADA fallback 1 GPU")',
            self.text,
        )
        self.assertIn('if any("T4" not in name for name in GPU_NAMES):', self.text)
        self.assertIn('raise RuntimeError(f"wajib 2x Tesla T4; terdeteksi {GPU_NAMES}")', self.text)
        self.assertGreaterEqual(self.text.count('"world_size": 2'), 2)
        self.assertGreaterEqual(self.text.count('*TORCHRUN_CMD, "--standalone", "--nproc_per_node=2"'), 3)
        self.assertIn('"device_count": GPU_COUNT', self.text)


if __name__ == "__main__":
    unittest.main()
