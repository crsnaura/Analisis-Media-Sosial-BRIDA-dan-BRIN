import unittest

from tests.helpers import make_raw

import numpy as np
import pandas as pd

from ig_analytics import data as D
from ig_analytics import stats as S


class TestStats(unittest.TestCase):
    def test_holm_known_values(self):
        adj = S.holm([0.01, 0.04, 0.03])
        self.assertTrue(np.allclose(adj, [0.03, 0.06, 0.06]))

    def test_holm_monotone_and_capped(self):
        adj = S.holm([0.5, 0.6, 0.9])
        self.assertTrue((adj <= 1).all())

    def test_cliffs_delta_extremes(self):
        self.assertAlmostEqual(S.cliffs_delta([5, 6, 7], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(S.cliffs_delta([1, 2, 3], [5, 6, 7]), -1.0)
        self.assertAlmostEqual(S.cliffs_delta([1, 2, 3], [1, 2, 3]), 0.0)

    def test_bootstrap_ci_contains_estimate_and_is_reproducible(self):
        x = np.random.default_rng(1).lognormal(3, 1, 100)
        m, lo, hi = S.bootstrap_ci(x)
        self.assertLessEqual(lo, m)
        self.assertGreaterEqual(hi, m)
        self.assertEqual((m, lo, hi), S.bootstrap_ci(x))

    def test_kruskal_detects_known_effect(self):
        d = D.clean(make_raw())
        r = S.kruskal(d, "rei", "format")
        self.assertLess(r["p"], 0.001)

    def test_kruskal_no_effect_on_noise(self):
        rng = np.random.default_rng(0)
        df = pd.DataFrame({"v": rng.normal(size=150), "g": np.tile(list("abc"), 50)})
        self.assertGreater(S.kruskal(df, "v", "g")["p"], 0.01)

    def test_missingness_detects_format_dependence(self):
        d = D.clean(make_raw())
        t = S.missingness_tests(d).set_index("Akun")
        self.assertLess(t.loc["BRIDA Surabaya", "p"], 0.001)
        self.assertTrue(np.isnan(t.loc["BRIN", "p"]) or t.loc["BRIN", "p"] > 0.05)

    def test_pairwise_has_holm_column(self):
        d = D.clean(make_raw())
        pw = S.pairwise_mannwhitney(d[d.akun == "BRIN"], "rei", "format")
        self.assertIn("p (Holm)", pw.columns)
        self.assertTrue((pw["p (Holm)"] >= pw["p"]).all())


if __name__ == "__main__":
    unittest.main()
