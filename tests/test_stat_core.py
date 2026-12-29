"""CPU-only unit tests for the core statistics helpers (Phase 3 release hygiene)."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import laya_decisionbank_donor as donor  # noqa: E402
import stat_fresh_compare as sfc  # noqa: E402
import stat_robustness as srob  # noqa: E402


class ExactMcNemarTests(unittest.TestCase):
    def test_both_discordant_absent_is_one(self):
        for fn in (srob.exact_mcnemar_p, donor.exact_mcnemar_p, donor._binom_two_sided_p):
            self.assertEqual(fn(0, 0), 1.0, fn)

    def test_known_closed_values_and_symmetry(self):
        cases = {
            (1, 0): 1.0,
            (0, 1): 1.0,
            (2, 0): 0.5,
            (0, 2): 0.5,
            (3, 0): 0.25,
            (0, 3): 0.25,
            (10, 0): 2.0 / 1024.0,
            (1, 3): 0.625,
            (3, 1): 0.625,
            (10, 10): 1.0,
        }
        for (b, c), expected in cases.items():
            for fn in (srob.exact_mcnemar_p, donor.exact_mcnemar_p, donor._binom_two_sided_p):
                self.assertAlmostEqual(fn(b, c), expected, places=15, msg=f"{fn}({b},{c})")

    def test_matches_scipy_binomtest_for_small_grid(self):
        for b in range(0, 9):
            for c in range(0, 9):
                expected = 1.0 if b + c == 0 else float(scipy_stats.binomtest(b, b + c, 0.5).pvalue)
                self.assertAlmostEqual(srob.exact_mcnemar_p(b, c), expected, places=14)
                self.assertAlmostEqual(donor.exact_mcnemar_p(b, c), expected, places=14)
                self.assertAlmostEqual(donor._binom_two_sided_p(b, c), expected, places=14)

    def test_k_equals_n_cluster_path_uses_exact_mcnemar(self):
        # Every row is its own cluster -> k == n -> exact McNemar path.
        ok_a = [1, 1, 1, 0, 0, 0, 1, 0]
        ok_b = [1, 0, 0, 0, 1, 0, 1, 0]
        keys = [f"c{i}" for i in range(len(ok_a))]
        out = donor.cluster_sensitivity(ok_a, ok_b, keys, slice_index=0, baseline_index=0)
        b_cnt = sum(1 for a, b in zip(ok_a, ok_b) if a == 1 and b == 0)
        c_cnt = sum(1 for a, b in zip(ok_a, ok_b) if a == 0 and b == 1)
        self.assertEqual(out["p_method"], "exact_mcnemar_k_eq_n")
        self.assertEqual(out["n_clusters"], len(ok_a))
        self.assertAlmostEqual(out["p_perm"], donor.exact_mcnemar_p(b_cnt, c_cnt), places=15)
        self.assertEqual(b_cnt, 2)
        self.assertEqual(c_cnt, 1)
        self.assertAlmostEqual(out["delta_pp"], 100.0 * (sum(ok_a) - sum(ok_b)) / len(ok_a), places=12)
        self.assertEqual(out["cluster_size_histogram"], {"1": len(ok_a)})
        self.assertEqual(out["max_cluster_size"], 1)

    def test_k_lt_n_small_and_large_cluster_paths(self):
        ok_a = [1, 0, 1, 0, 1, 0]
        ok_b = [0, 0, 1, 1, 0, 0]
        small = donor.cluster_sensitivity(ok_a, ok_b, ["a", "a", "b", "b", "c", "c"])
        self.assertEqual(small["p_method"], "exact_enum_2k")
        self.assertEqual(small["n_clusters"], 3)
        # Exact enumeration over 2**3 sign patterns.
        self.assertAlmostEqual(small["p_perm"] * 8.0, round(small["p_perm"] * 8.0), places=12)

        # k > 16 with shared clusters triggers the deterministic Monte Carlo path.
        n_rows = 34
        a = [1 if i % 2 == 0 else 0 for i in range(n_rows)]
        b = [1 if i % 3 == 0 else 0 for i in range(n_rows)]
        keys = [f"k{i // 2}" for i in range(n_rows)]  # 17 clusters of size 2
        first = donor.cluster_sensitivity(a, b, keys, slice_index=0, baseline_index=0)
        second = donor.cluster_sensitivity(a, b, keys, slice_index=0, baseline_index=0)
        self.assertEqual(first, second)
        self.assertEqual(first["n_clusters"], 17)
        self.assertEqual(first["p_method"], "mc_20000_plus1")
        self.assertGreaterEqual(first["p_perm"], 1.0 / (donor.N_PERM + 1))
        self.assertLessEqual(first["p_perm"], 1.0)

    def test_empty_cluster_sensitivity(self):
        out = donor.cluster_sensitivity([], [], [])
        self.assertEqual(out["n"], 0)
        self.assertEqual(out["n_clusters"], 0)
        self.assertEqual(out["p_method"], "empty")
        self.assertIsNone(out["delta_pp"])


class MultipleTestingTests(unittest.TestCase):
    PVALS = [0.01, 0.04, 0.03, 0.002]

    def test_bh_and_holm_hand_computed_vector(self):
        expected_bh = [0.02, 0.04, 0.04, 0.008]
        expected_holm = [0.03, 0.06, 0.06, 0.008]
        for fn in (sfc.bh_adjust, srob.bh_adjust, donor.bh_adjust):
            np.testing.assert_allclose(fn(self.PVALS), expected_bh, rtol=0, atol=1e-15)
        for fn in (sfc.holm_adjust, srob.holm_adjust, donor.holm_adjust):
            np.testing.assert_allclose(fn(self.PVALS), expected_holm, rtol=0, atol=1e-15)

    def test_monotonicity_bounds_and_ordering(self):
        p = [0.004, 0.01, 0.03, 0.04, 0.2, 0.75]
        for mod in (sfc, srob, donor):
            for adj in (mod.bh_adjust(p), mod.holm_adjust(p)):
                adj = np.asarray(adj, dtype=float)
                self.assertEqual(adj.shape, (len(p),))
                self.assertTrue(np.all(adj >= np.asarray(p) - 1e-15))
                self.assertTrue(np.all(adj >= 0.0))
                self.assertTrue(np.all(adj <= 1.0))
                order = np.argsort(p, kind="mergesort")
                self.assertTrue(np.all(np.diff(adj[order]) >= -1e-15))

    def test_clamp_at_one(self):
        for mod in (sfc, srob, donor):
            holm = np.asarray(mod.holm_adjust([0.6, 0.95]), dtype=float)
            np.testing.assert_allclose(holm, [1.0, 1.0], atol=1e-15)
            bh = np.asarray(mod.bh_adjust([0.9, 0.95]), dtype=float)
            self.assertTrue(np.all(bh <= 1.0))
            self.assertTrue(np.all(bh >= 0.0))

    def test_empty_and_single_input(self):
        for mod in (sfc, srob, donor):
            for fn in (mod.bh_adjust, mod.holm_adjust):
                empty = fn([])
                self.assertEqual(len(empty), 0)
                self.assertEqual(np.asarray(empty).dtype, np.float64)
                single = np.asarray(fn([0.037]), dtype=float)
                self.assertEqual(single.shape, (1,))
                self.assertAlmostEqual(float(single[0]), 0.037, places=15)


class BootstrapAndSignFlipTests(unittest.TestCase):
    def test_fresh_paired_bootstrap_deterministic(self):
        counts = [40, 10, 5, 45]
        c1 = sfc.paired_bootstrap_ci(counts, 100, 300, np.random.default_rng(20261228))
        c2 = sfc.paired_bootstrap_ci(counts, 100, 300, np.random.default_rng(20261228))
        self.assertEqual(c1, c2)
        self.assertEqual(len(c1), 2)
        self.assertLessEqual(c1[0], c1[1])
        self.assertTrue(all(math.isfinite(v) for v in c1))

    def test_fresh_cluster_bootstrap_deterministic_and_k1(self):
        n_cells = np.array([10, 20, 30], dtype=float)
        correct = np.array([5, 15, 25], dtype=float)
        c1 = sfc.cluster_bootstrap_ci(n_cells, correct, 400, np.random.default_rng(7))
        c2 = sfc.cluster_bootstrap_ci(n_cells, correct, 400, np.random.default_rng(7))
        self.assertEqual(c1, c2)
        self.assertLessEqual(c1[0], c1[1])
        single = sfc.cluster_bootstrap_ci(np.array([10.0]), np.array([7.0]), 100, np.random.default_rng(1))
        self.assertEqual(single, (0.7, 0.7))

    def test_robustness_cluster_bootstrap_deterministic_and_k1(self):
        d = np.array([1, -1, 2], dtype=np.int64)
        n_c = np.array([10, 20, 30], dtype=np.int64)
        first = srob.cluster_bootstrap_ci(d, n_c, np.random.default_rng(99))
        second = srob.cluster_bootstrap_ci(d, n_c, np.random.default_rng(99))
        self.assertEqual(first, second)
        self.assertLessEqual(first[0], first[1])
        point, hi = srob.cluster_bootstrap_ci(
            np.array([3], dtype=np.int64), np.array([10], dtype=np.int64), np.random.default_rng(1)
        )
        self.assertEqual((point, hi), (30.0, 30.0))

    def test_donor_paired_bootstrap_and_cluster_bootstrap_deterministic(self):
        ok_a = [1, 1, 0, 0, 1, 0, 1, 0]
        ok_b = [1, 0, 1, 0, 0, 0, 1, 1]
        c1 = donor.paired_bootstrap_ci(ok_a, ok_b, seed=20261228, n_boot=256)
        c2 = donor.paired_bootstrap_ci(ok_a, ok_b, seed=20261228, n_boot=256)
        self.assertEqual(c1, c2)
        self.assertLessEqual(c1[0], c1[1])

        d = [1, -1, 2]
        n_c = [10, 20, 30]
        b1 = donor.cluster_bootstrap_ci(d, n_c, rng_seed=[20261228, 102])
        b2 = donor.cluster_bootstrap_ci(d, n_c, rng_seed=[20261228, 102])
        self.assertEqual(b1, b2)
        self.assertLessEqual(b1[0], b1[1])
        self.assertEqual(donor.cluster_bootstrap_ci([3], [10], rng_seed=[1, 2]), (30.0, 30.0))

    def test_sign_flip_exact_and_deterministic(self):
        self.assertEqual(srob.sign_flip_p(np.array([2, 2], dtype=np.int64), np.random.default_rng(1)), 0.5)
        self.assertEqual(srob.sign_flip_p(np.array([1, 1, 1], dtype=np.int64), np.random.default_rng(1)), 0.25)
        self.assertEqual(srob.sign_flip_p(np.array([1, 0, 0], dtype=np.int64), np.random.default_rng(1)), 1.0)
        self.assertEqual(srob.sign_flip_p(np.zeros(5, dtype=np.int64), np.random.default_rng(1)), 1.0)
        self.assertEqual(donor.sign_flip_p([2, 2]), 0.5)
        self.assertEqual(donor.sign_flip_p([1, 1, 1]), 0.25)
        self.assertEqual(donor.sign_flip_p([0, 0, 0]), 1.0)

        d17 = np.array([1] * 17, dtype=np.int64)
        p1 = srob.sign_flip_p(d17, np.random.default_rng(123))
        p2 = srob.sign_flip_p(d17, np.random.default_rng(123))
        self.assertEqual(p1, p2)
        self.assertGreaterEqual(p1, 1.0 / (srob.N_PERM + 1))
        self.assertLessEqual(p1, 1.0)
        d1 = donor.sign_flip_p(d17, rng_seed=[20261228, 101])
        d2 = donor.sign_flip_p(d17, rng_seed=[20261228, 101])
        self.assertEqual(d1, d2)
        self.assertGreaterEqual(d1, 1.0 / (donor.N_PERM + 1))

    def test_donor_paired_mcnemar_fixtures(self):
        out = donor.paired_mcnemar([1, 1, 0, 0, 1], [1, 0, 0, 1, 0], do_ci=False)
        self.assertEqual(out["n"], 5)
        self.assertEqual(out["b_a_only"], 2)
        self.assertEqual(out["c_b_only"], 1)
        self.assertAlmostEqual(out["acc_a"], 0.6, places=15)
        self.assertAlmostEqual(out["acc_b"], 0.4, places=15)
        self.assertAlmostEqual(out["delta_pp"], 20.0, places=15)
        self.assertAlmostEqual(out["p_exact"], 1.0, places=15)
        self.assertIsNone(out["ci_low_pp"])
        self.assertIsNone(out["ci_high_pp"])

        swapped = donor.paired_mcnemar([1, 0, 0, 1, 0], [1, 1, 0, 0, 1], do_ci=False)
        self.assertAlmostEqual(swapped["delta_pp"], -20.0, places=15)
        self.assertEqual(swapped["p_exact"], out["p_exact"])
        self.assertEqual(swapped["b_a_only"], out["c_b_only"])
        self.assertEqual(swapped["c_b_only"], out["b_a_only"])

        empty = donor.paired_mcnemar([], [], do_ci=False)
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["acc_a"])
        self.assertIsNone(empty["delta_pp"])
        self.assertIsNone(empty["p_exact"])

        with_ci = donor.paired_mcnemar([1, 1, 0, 0, 1], [1, 0, 0, 1, 0], do_ci=True)
        self.assertIsNotNone(with_ci["ci_low_pp"])
        self.assertIsNotNone(with_ci["ci_high_pp"])
        self.assertLessEqual(with_ci["ci_low_pp"], with_ci["ci_high_pp"])


class ClusterResolutionTests(unittest.TestCase):
    def _manifest_rows(self):
        return {
            "u1": {"dataset": "tamarillo_refusal", "split": "phi4_disclaimer_stress",
                   "task": "refusal", "pair_id": None, "topic": "topic-a", "label_index": 1},
            "u2": {"dataset": "tamarillo_refusal", "split": "phi4_disclaimer_stress",
                   "task": "refusal", "pair_id": None, "topic": "topic-a", "label_index": None},
            "u3": {"dataset": "tamarillo_refusal", "split": "phi4_disclaimer_stress",
                   "task": "refusal", "pair_id": None, "topic": "topic-b", "label_index": 0},
            "u4": {"dataset": "decisiongator", "split": "validation", "task": "yes_no",
                   "group": "grp", "label_index": 0},
            "u5": {"dataset": "liveqa_moderation", "split": "test", "task": "T1",
                   "session_id": "sess-1", "label_index": 1},
            "u6": {"dataset": "chris0035_enterprise", "split": "d1_dev", "task": "T1",
                   "case_id": "case-1", "label_index": 0},
            "u7": {"dataset": "delvix_cyber", "split": "track1", "task": "T1",
                   "case_id": "case-2", "label_index": 1},
            "u8": {"dataset": "tamarillo_routing", "split": "val", "task": "routing",
                   "label_index": 0},
            "u9": {"dataset": "tamarillo_refusal", "split": "synth_val", "task": "refusal",
                   "pair_id": "pair-1", "topic": "topic-c", "label_index": 1},
        }

    def test_fallback_pair_id_null_uses_topic_for_disclaimer_split(self):
        rows = self._manifest_rows()
        clusters, labels, discrepancies = srob.resolve_clusters(rows, {})
        self.assertEqual(clusters["u1"], "topic-a")
        self.assertEqual(clusters["u2"], "topic-a")
        self.assertEqual(clusters["u3"], "topic-b")
        self.assertEqual(clusters["u4"], "grp")
        self.assertEqual(clusters["u5"], "sess-1")
        self.assertEqual(clusters["u6"], "case-1")
        self.assertEqual(clusters["u7"], "case-2")
        self.assertEqual(clusters["u8"], "u8")
        self.assertEqual(clusters["u9"], "pair-1")
        self.assertEqual(labels[("tamarillo_refusal", "phi4_disclaimer_stress", "refusal")], "meta.topic")
        self.assertEqual(labels[("tamarillo_refusal", "synth_val", "refusal")], "meta.pair_id")
        self.assertEqual(labels[("decisiongator", "validation", "yes_no")], "meta.group")
        self.assertEqual(labels[("liveqa_moderation", "test", "T1")], "meta.session_id")
        self.assertEqual(labels[("chris0035_enterprise", "d1_dev", "T1")], "meta.case_id")
        self.assertEqual(labels[("delvix_cyber", "track1", "T1")], "meta.case_id")
        self.assertEqual(labels[("tamarillo_routing", "val", "routing")], "uid")

        self.assertEqual(len(discrepancies), 1)
        d = discrepancies[0]
        self.assertEqual(d["dataset"], "tamarillo_refusal")
        self.assertEqual(d["split"], "phi4_disclaimer_stress")
        self.assertEqual(d["task"], "refusal")
        self.assertEqual(d["documented_cluster_key"], "meta.pair_id")
        self.assertEqual(d["fallback_cluster_key"], "meta.topic")
        self.assertIn("contradicting docs/06", d["issue"])
        self.assertEqual(d["n_rows_total"], 3)
        self.assertEqual(d["n_labeled_rows"], 2)
        self.assertEqual(d["n_missing_meta_pair_id"], 3)
        self.assertEqual(d["n_rows_using_fallback"], 3)
        self.assertEqual(d["n_clusters_with_fallback"], 2)
        self.assertEqual(d["cluster_size_distribution"], {"1": 1, "2": 1})
        self.assertIn("meta.topic", d["decision"])

    def test_missing_pair_id_outside_fallback_raises(self):
        rows = {
            "x": {"dataset": "tamarillo_refusal", "split": "synth_val", "task": "refusal",
                  "pair_id": None, "topic": "t", "label_index": 0},
        }
        with self.assertRaises(AssertionError):
            srob.resolve_clusters(rows, {})

    def test_fallback_without_topic_raises(self):
        rows = {
            "x": {"dataset": "tamarillo_refusal", "split": "phi4_disclaimer_stress",
                  "task": "refusal", "pair_id": None, "topic": "", "label_index": 0},
        }
        with self.assertRaises(AssertionError):
            srob.resolve_clusters(rows, {})

    def test_partial_missing_pair_id_raises(self):
        rows = {
            "x": {"dataset": "tamarillo_refusal", "split": "synth_val", "task": "refusal",
                  "pair_id": "p", "topic": "t", "label_index": 0},
            "y": {"dataset": "tamarillo_refusal", "split": "synth_val", "task": "refusal",
                  "pair_id": None, "topic": "t", "label_index": 0},
        }
        with self.assertRaises(AssertionError):
            srob.resolve_clusters(rows, {})

    def test_missing_required_cluster_field_raises(self):
        rows = {"x": {"dataset": "decisiongator", "split": "dev", "task": "yes_no",
                      "group": None, "label_index": 0}}
        with self.assertRaises(AssertionError):
            srob.resolve_clusters(rows, {})

    def test_unknown_dataset_raises(self):
        rows = {"x": {"dataset": "unknown_dataset", "split": "dev", "task": "T1",
                      "label_index": 0}}
        with self.assertRaises(AssertionError):
            srob.resolve_clusters(rows, {})


class EceAndCoverageTests(unittest.TestCase):
    def test_ece15_reference_values(self):
        self.assertAlmostEqual(srob.ece15([1.0, 1.0], [1, 1]), 0.0, places=15)
        self.assertAlmostEqual(srob.ece15([1.0, 1.0], [0, 0]), 1.0, places=15)
        self.assertAlmostEqual(srob.ece15([0.9, 0.9], [1, 0]), 0.4, places=15)
        self.assertAlmostEqual(srob.ece15([0.9, 0.1], [1, 0]), 0.1, places=15)
        self.assertTrue(math.isnan(srob.ece15([], [])))

        self.assertAlmostEqual(donor.ece15([1.0, 1.0], [1, 1]), 0.0, places=15)
        self.assertAlmostEqual(donor.ece15([1.0, 1.0], [0, 0]), 1.0, places=15)
        self.assertAlmostEqual(donor.ece15([0.9, 0.9], [1, 0]), 0.4, places=15)
        self.assertAlmostEqual(donor.ece15([0.9, 0.1], [1, 0]), 0.1, places=15)
        self.assertIsNone(donor.ece15([], []))

    def test_ece15_bin_edge_inclusive_lower_exclusive_upper(self):
        # First bin is [0, 1/15] inclusive on both ends; later bins are (lo, hi].
        # So the exact edge 1/15 stays in bin 0, while 0.07 lands in bin 1.
        self.assertAlmostEqual(srob.ece15([1.0 / 15.0], [0.0]), 1.0 / 15.0, places=15)
        self.assertAlmostEqual(donor.ece15([1.0 / 15.0], [0.0]), 1.0 / 15.0, places=15)
        conf = [0.0, 0.07]
        correct = [1.0, 0.0]
        expected = 0.5 * abs(0.0 - 1.0) + 0.5 * abs(0.07 - 0.0)
        self.assertAlmostEqual(srob.ece15(conf, correct), expected, places=15)
        self.assertAlmostEqual(donor.ece15(conf, correct), expected, places=15)

    def test_ceil_cov_uses_exact_fraction(self):
        self.assertEqual(srob.ceil_cov(0.1, 10), 1)
        self.assertEqual(srob.ceil_cov(0.1, 30), 3)  # float 0.1*30 would be 3.0000000000000004 -> 4
        self.assertEqual(srob.ceil_cov(0.15, 3), 1)
        self.assertEqual(srob.ceil_cov(1.0, 3), 3)
        self.assertEqual(srob.ceil_cov(0.0, 7), 0)
        for c, n in ((0.25, 9), (0.333, 30), (0.07, 100), (0.95, 20)):
            expected = math.ceil(__import__("fractions").Fraction(str(c)) * n)
            self.assertEqual(srob.ceil_cov(c, n), expected)


class FreshCompareHelperTests(unittest.TestCase):
    def test_expected_constants_match_release_counts(self):
        self.assertEqual(sfc.EXPECTED_ROWS, 29284)
        self.assertEqual(sfc.EXPECTED_LABELED, 29194)
        self.assertEqual(sfc.EXPECTED_CELLS, 66)
        self.assertEqual(sfc.EXPECTED_N_DATASETS, 6)
        self.assertEqual(sfc.ACC_MATCH_TOL, 2e-6)
        self.assertEqual(srob.EXPECTED_ROWS, 29284)
        self.assertEqual(srob.EXPECTED_LABELED, 29194)
        self.assertEqual(srob.EXPECTED_CELLS, 66)
        self.assertEqual(srob.EXPECTED_N_DATASETS, 6)

    def test_pareto_mask(self):
        mask = sfc.pareto_mask([1.0, 2.0, 0.5], [10.0, 5.0, 1.0])
        self.assertEqual(list(mask), [True, False, True])
        duplicate = sfc.pareto_mask([1.0, 1.0, 2.0], [5.0, 5.0, 4.0])
        self.assertEqual(list(duplicate), [True, True, False])
        # A point with equal y but smaller x dominates the larger-x point.
        equal_y = sfc.pareto_mask([1.0, 2.0], [5.0, 5.0])
        self.assertEqual(list(equal_y), [True, False])

    def test_fresh_bootstrap_and_cluster_functions_are_deterministic(self):
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        self.assertEqual(
            sfc.cluster_bootstrap_ci(np.array([5, 10]), np.array([10, 20]), 50, rng_a),
            sfc.cluster_bootstrap_ci(np.array([5, 10]), np.array([10, 20]), 50, rng_b),
        )
        self.assertEqual(
            sfc.paired_bootstrap_ci([1, 2, 3, 4], 10, 50, np.random.default_rng(42)),
            sfc.paired_bootstrap_ci([1, 2, 3, 4], 10, 50, np.random.default_rng(42)),
        )


if __name__ == "__main__":
    unittest.main()
