import unittest
import warnings

from tests.helpers import make_raw

import numpy as np
import pandas as pd

from ig_analytics import data as D
from ig_analytics import modeling as M
from ig_analytics import nlp
from ig_analytics import sus
from sklearn.feature_extraction.text import CountVectorizer


def corpus(n=120):
    a = ["mangrove kebun raya pohon lingkungan hijau", "mangrove pesisir pantai lingkungan konservasi"]
    b = ["profesor riset pengukuhan majelis sidang", "profesor pengukuhan orasi ilmiah riset"]
    c = ["selamat hari nasional semangat persatuan bangsa", "selamat peringatan hari bangsa semangat"]
    return [([a, b, c][i % 3])[i % 2] for i in range(n)]


class TestNLP(unittest.TestCase):
    def test_coherence_prefers_cooccurring_words(self):
        cv = CountVectorizer(binary=True)
        X = cv.fit_transform(corpus()).tocsc()
        vocab = cv.vocabulary_
        good = nlp.npmi_coherence([["mangrove", "lingkungan", "kebun"]], X, vocab, 3)[0]
        bad = nlp.npmi_coherence([["mangrove", "profesor", "semangat"]], X, vocab, 3)[0]
        self.assertGreater(good, bad)

    def test_diversity_bounds(self):
        self.assertEqual(nlp.diversity([["a", "b"], ["c", "d"]], 2), 1.0)
        self.assertEqual(nlp.diversity([["a", "b"], ["a", "b"]], 2), 0.5)

    def test_sweep_and_choose_k(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sw = nlp.sweep_k(corpus(), range(2, 5))
        self.assertEqual(list(sw["k"]), [2, 3, 4])
        self.assertIn(nlp.choose_k(sw), [2, 3, 4])
        self.assertTrue(sw["Stabilitas"].between(0, 1).all())

    def test_fit_topics_recovers_three_themes(self):
        d = pd.DataFrame({"caption_bersih": corpus(), "jumlah_kata": 6, "url_post": [f"u{i}" for i in range(120)]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = nlp.fit_topics(d, k=3, k_range=range(2, 4))
        self.assertTrue(r["ok"])
        self.assertEqual(r["k"], 3)
        self.assertEqual(r["assign"]["topik_id"].nunique(), 3)

    def test_fit_topics_graceful_on_tiny_data(self):
        d = pd.DataFrame({"caption_bersih": ["a b c d e"] * 5, "jumlah_kata": 5, "url_post": list("abcde")})
        self.assertFalse(nlp.fit_topics(d)["ok"])

    def test_log_odds_sign(self):
        txt = ["kebijakan daerah baru"] * 20 + ["selamat hari raya"] * 20
        d = pd.DataFrame({"caption_bersih": txt, "jumlah_kata": 4, "engagement_tinggi": [1.0] * 20 + [0.0] * 20})
        lo = nlp.log_odds(d).set_index("kata")
        self.assertGreater(lo.loc["kebijakan", "z"], 0)
        self.assertLess(lo.loc["selamat", "z"], 0)


class TestModeling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = D.clean(make_raw(80))
        cls.num = M.NUM_CONTENT + M.NUM_TIMING + M.NUM_CONTROL
        cls.cat = M.CAT_CONTENT + M.CAT_TIMING
        warnings.simplefilter("ignore")

    def test_baseline_is_chance(self):
        cv = M.cross_validate(self.d, self.num, self.cat, models=("Baseline (Dummy)",), n_repeats=1)
        self.assertAlmostEqual(cv["ROC-AUC"].mean(), 0.5, places=6)

    def test_model_beats_baseline_when_signal_exists(self):
        cv = M.cross_validate(self.d, self.num, self.cat, models=("Regresi Logistik",), n_repeats=1)
        self.assertGreater(cv["ROC-AUC"].mean(), 0.7)  # efek format sengaja ditanam di data sintetis

    def test_cv_is_deterministic(self):
        a = M.cross_validate(self.d, self.num, self.cat, models=("Regresi Logistik",), n_repeats=1)
        b = M.cross_validate(self.d, self.num, self.cat, models=("Regresi Logistik",), n_repeats=1)
        self.assertTrue(a["ROC-AUC"].equals(b["ROC-AUC"]))

    def test_ablation_shows_naive_label_is_confounded_by_account(self):
        ab = M.ablation(self.d).set_index("Skenario")
        naive = ab.loc["Label naif (interaksi mentah > median global)", "ROC-AUC"]
        rei = ab.loc["Label REI (di atas median akunnya sendiri)", "ROC-AUC"]
        self.assertGreater(naive, 0.8)
        self.assertLess(rei, 0.6)

    def test_permutation_significance_runs(self):
        r = M.permutation_significance(self.d, self.num, self.cat, n_perm=20)
        self.assertLess(r["p-value"], 0.1)

    def test_temporal_holdout_no_overlap_sizes(self):
        h = M.temporal_holdout(self.d, self.num, self.cat)
        self.assertEqual(h["n latih"].iloc[0] + h["n uji"].iloc[0], len(M.modeling_frame(self.d)))

    def test_feature_importance_finds_format(self):
        imp = M.feature_importance(self.d, self.num, self.cat, model="Regresi Logistik", n_splits=3, n_repeats=2)
        self.assertEqual(imp.iloc[0]["Fitur"], "format")


class TestSUS(unittest.TestCase):
    def test_extremes(self):
        self.assertEqual(sus.score_row([5, 1] * 5), 100.0)
        self.assertEqual(sus.score_row([1, 5] * 5), 0.0)
        self.assertEqual(sus.score_row([3] * 10), 50.0)

    def test_invalid_rejected(self):
        with self.assertRaises(ValueError):
            sus.score_row([6] + [3] * 9)
        with self.assertRaises(ValueError):
            sus.score_row([3] * 9)

    def test_grade(self):
        self.assertTrue(sus.grade(85).startswith("Sangat baik"))
        self.assertTrue(sus.grade(40).startswith("Buruk"))


if __name__ == "__main__":
    unittest.main()
