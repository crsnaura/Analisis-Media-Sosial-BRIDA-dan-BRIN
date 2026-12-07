import io
import unittest

from tests.helpers import make_raw

import numpy as np
import pandas as pd

from ig_analytics import data as D
from ig_analytics import features as F


class TestData(unittest.TestCase):
    def setUp(self):
        self.raw = make_raw()
        self.d = D.clean(self.raw)

    def test_minus_one_is_missing_not_zero(self):
        self.assertTrue(self.d.loc[self.raw["likesCount"] == -1, "likes"].isna().all())
        self.assertEqual(int((self.d["likes"] == 0).sum()), int((self.raw["likesCount"] == 0).sum()))

    def test_interaction_missing_when_likes_missing(self):
        self.assertTrue(self.d.loc[~self.d["like_tersedia"], "interaksi_tercatat"].isna().all())
        ok = self.d[self.d["like_tersedia"]]
        self.assertTrue(np.allclose(ok["interaksi_tercatat"], ok["likes"] + ok["komentar"]))

    def test_account_mapping_and_unknown_account(self):
        self.assertEqual(set(self.d["akun"]), {"BRIDA Surabaya", "BRIDA Provinsi Jawa Timur", "BRIN"})
        raw = self.raw.copy()
        raw["inputUrl"] = "https://www.instagram.com/akunbaru/"
        self.assertEqual(set(D.clean(raw)["akun"]), {"akunbaru"})

    def test_duplicates_removed(self):
        dup = pd.concat([self.raw, self.raw.head(5)])
        self.assertEqual(len(D.clean(dup)), len(self.raw))

    def test_schema_validation(self):
        with self.assertRaises(D.DataSchemaError):
            D.validate_schema(self.raw.drop(columns=["likesCount"]))
        with self.assertRaises(D.DataSchemaError):
            D.validate_schema(self.raw.head(0))

    def test_load_raw_reads_buffer_with_only_needed_columns(self):
        wide = self.raw.copy()
        wide["kolom_tak_perlu"] = 1
        buf = io.StringIO(wide.to_csv(index=False))
        self.assertNotIn("kolom_tak_perlu", D.load_raw(buf).columns)

    def test_quality_gates_flag_missing_likes(self):
        q = D.quality_report(self.d, len(self.raw))
        row = q["gates"][q["gates"]["Pemeriksaan"].str.startswith("Likes valid")].iloc[0]
        self.assertFalse(row["Lulus"])  # BRIDA Surabaya: 1/3 unggahan tanpa likes (Image)


class TestFeatures(unittest.TestCase):
    def test_clean_caption(self):
        s = F.clean_caption("Cek https://x.id @brin #Riset 😀 Seru!!")
        self.assertEqual(s, "cek riset seru")

    def test_hashtags(self):
        self.assertEqual(F.hashtags("A #Satu b #dua_tiga"), ["satu", "dua_tiga"])

    def test_robust_z_median_zero(self):
        z = F.robust_z(pd.Series([1.0, 2, 3, 4, 100]))
        self.assertAlmostEqual(float(z.median()), 0.0)

    def test_rei_removes_account_scale(self):
        d = D.clean(make_raw())
        meds = d.groupby("akun")["rei"].median()
        self.assertTrue((meds.abs() < 0.25).all())
        self.assertAlmostEqual(float(d["engagement_tinggi"].mean()), 0.5, delta=0.1)

    def test_constant_series_does_not_crash(self):
        self.assertTrue((F.robust_z(pd.Series([5.0, 5, 5])) == 0).all())


if __name__ == "__main__":
    unittest.main()
