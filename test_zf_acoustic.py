# SPDX-License-Identifier: Apache-2.0
# MV2, Munim, Inc. Made with AI agents working in MV2's name.
"""Unit tests for stage ZF2 (zf_acoustic.py). numpy + stdlib; the Bhattacharyya test
also needs scikit-learn and skips without it. No data needed."""

import hashlib
import unittest

import numpy as np

import zf_acoustic as za
import zf_semantic as zs


class TestZF2(unittest.TestCase):
    def test_partial_single_matches_stage1(self):
        rng = np.random.default_rng(1)
        y = rng.normal(size=15)
        x = rng.normal(size=15)
        S = zs.partition_same_matrix(6, (1, 1, 2, 2))
        np.testing.assert_allclose(za.partial_T_multi(y, x, S), zs.partial_T(y, x, S),
                                   rtol=1e-10, atol=1e-10)

    def test_partial_duplicate_covariate(self):
        rng = np.random.default_rng(2)
        y = rng.normal(size=15)
        x = rng.normal(size=15)
        S = zs.partition_same_matrix(6, (1, 1, 2, 2))
        a = za.partial_T_multi(y, x, S)
        b = za.partial_T_multi(y, np.column_stack([x, x, 2 * x]), S)
        np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8)

    def test_partial_recovers_effect(self):
        rng = np.random.default_rng(3)
        ids = [0, 0, 1, 1, 2, 3]
        s = zs.same_vec(ids)
        x = rng.normal(size=s.size)
        y = 2.0 * x - 3.0 * s
        T = za.partial_T_multi(y, x, s[None, :])[0]
        self.assertAlmostEqual(T, 3.0, places=8)

    def test_calibrate_keys(self):
        rng = np.random.default_rng(4)
        ids = [0, 0, 1, 1, 2, 3]
        s = zs.same_vec(ids)
        S = zs.partition_same_matrix(6, zs.block_sizes(ids))
        y = zs.rankdata(rng.normal(size=s.size))
        x = zs.rankdata(rng.normal(size=s.size))
        c = za.calibrate(y, np.column_stack([x, x[::-1]]), s, S, rng, n=10)
        self.assertEqual(c["worlds"], 10)
        self.assertTrue(0.0 <= c["null_fpr_05"] <= 1.0)
        self.assertTrue(0.0 <= c["power_05_delta_sigma"] <= 1.0)

    def test_labels(self):
        self.assertEqual(za.norm_label("-A"), "Ag")
        self.assertEqual(za.norm_label(b"DC"), "DC")
        self.assertEqual(za.norm_label(" te "), "Te")
        self.assertEqual(za.norm_label("Song"), "So")
        self.assertIsNone(za.norm_label("Xx"))
        self.assertIsNone(za.norm_label(None))
        self.assertEqual(sorted(set(za.LABEL_MAP.values())), sorted(zs.CALL_LIST_DEFAULT))

    def test_confusion_and_accuracy(self):
        C = za.confusion_counts(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
        np.testing.assert_allclose(C, [[1, 1], [0, 2]])
        self.assertAlmostEqual(za.balanced_acc(C), 0.75)

    def test_lor_distance_symmetric(self):
        C = np.array([[8, 1, 1], [2, 6, 2], [0, 3, 7]], dtype=float)
        D = za.lor_distance(C)
        np.testing.assert_allclose(D, D.T)
        np.testing.assert_allclose(np.diag(D), 0.0)

    def test_centroid_distance(self):
        Z = np.array([[0.0, 0.0], [0.0, 0.0], [3.0, 4.0], [3.0, 4.0]])
        D = za.centroid_distance(Z, ["a", "a", "b", "b"], ["x", "y", "x", "y"], ["a", "b"])
        np.testing.assert_allclose(D, [[0, 5], [5, 0]])

    def test_standardize_impute(self):
        X = np.array([[1.0, np.nan, np.nan], [3.0, 2.0, np.nan], [5.0, 4.0, np.nan]])
        Z, keep = za.standardize_impute(X)
        self.assertEqual(list(keep), [True, True, False])
        self.assertFalse(np.any(np.isnan(Z)))
        np.testing.assert_allclose(Z.mean(axis=0), 0.0, atol=1e-12)

    def test_bhattacharyya(self):
        m = np.zeros(3)
        c = np.eye(3)
        self.assertAlmostEqual(za.bhattacharyya(m, c, m, c), 0.0, places=12)
        self.assertAlmostEqual(za.bhattacharyya(m, c, np.array([2.0, 0, 0]), c), 0.5,
                               places=12)
        try:
            import sklearn  # noqa: F401
        except ImportError:
            self.skipTest("scikit-learn not installed")
        rng = np.random.default_rng(5)
        Z = np.vstack([rng.normal(size=(40, 3)), rng.normal(size=(40, 3)) + 3.0])
        D = za.bhattacharyya_distance(Z, ["a"] * 40 + ["b"] * 40, ["a", "b"])
        self.assertGreater(D[0, 1], 0.5)
        np.testing.assert_allclose(D, D.T)

    def test_headline(self):
        h = za.headline2
        self.assertEqual(h(False, True, 0.01, 0.01, 0.01), "ACOUSTIC_LOADER_STOP")
        self.assertEqual(h(True, False, 0.01, 0.01, 0.01), "BEHAVIOUR_NOT_REPRODUCED")
        self.assertEqual(h(True, True, None, 0.01, 0.01), "ANALYSIS_STOP")
        self.assertEqual(h(True, True, 0.01, 0.05, 0.02), "HOLDS_ALL")
        self.assertEqual(h(True, True, 0.01, 0.20, 0.02), "HOLDS_PARTLY")
        self.assertEqual(h(True, True, 0.30, 0.20, 0.06), "EXPLAINED_BY_ACOUSTICS")

    def test_joint_members(self):
        self.assertEqual(za.JOINT[0], "authors")
        self.assertEqual(len(za.JOINT), 8)
        self.assertEqual(len(za.FEATURES), 22)
        self.assertNotIn("rms", za.FEATURES)

    def test_pinned_stage1_module(self):
        with open(zs.__file__, "rb") as fh:
            data = fh.read()
        h = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        self.assertEqual(h, "acaf3f95a6e9fb91e6a5f78d9cb84ba977c40df4")


if __name__ == "__main__":
    unittest.main()
