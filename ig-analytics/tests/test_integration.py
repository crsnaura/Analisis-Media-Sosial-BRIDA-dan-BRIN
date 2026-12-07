"""Uji integrasi pada dataset nyata di data/raw (melewati bila file tidak ada)."""
import unittest
import warnings

from tests.helpers import make_raw  # noqa: F401  (menyiapkan sys.path)

from ig_analytics import config as C
from ig_analytics import data as D
from ig_analytics import evaluation as E
from ig_analytics import export


@unittest.skipUnless(list(C.DATA_DIR.glob("*.csv")), "dataset nyata tidak tersedia")
class TestRealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.simplefilter("ignore")
        raw = D.load_raw()
        cls.n_raw = len(raw)
        cls.d = D.clean(raw)
        cls.core = E.compute_core(cls.d, cls.n_raw)

    def test_counts_match_known_audit(self):
        self.assertEqual(len(self.d), 300)
        self.assertEqual(self.d["akun"].nunique(), 3)
        self.assertEqual(int((~self.d["like_tersedia"]).sum()), 74)

    def test_core_has_all_sections(self):
        for k in ["quality", "account_summary", "format_effect", "missingness", "findings", "priority", "topics"]:
            self.assertIn(k, self.core)
        self.assertTrue(self.core["topics"]["ok"])
        self.assertGreaterEqual(self.core["topics"]["k"], 4)

    def test_pipeline_is_fast_enough(self):
        self.assertLess(self.core["seconds_core"], 30)

    def test_excel_export_is_valid_xlsx(self):
        blob = export.build_workbook(self.d, self.core)
        self.assertEqual(blob[:2], b"PK")
        self.assertGreater(len(blob), 10_000)


if __name__ == "__main__":
    unittest.main()
