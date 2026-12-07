import unittest

from tests.helpers import make_raw  # noqa: F401

try:
    import plotly  # noqa: F401
    HAS = True
except ImportError:  # pragma: no cover
    HAS = False


@unittest.skipUnless(HAS, "plotly belum terpasang")
class TestViz(unittest.TestCase):
    def test_all_figures_build(self):
        import warnings
        warnings.simplefilter("ignore")
        from ig_analytics import data as D, evaluation as E, viz
        d = D.clean(make_raw())
        core = E.compute_core(d, len(d))
        figs = [viz.format_mix(core["format_mix"]), viz.monthly_posts(d), viz.box_rei(d), viz.heatmap_time(d),
                viz.scatter_words(d), viz.likes_valid_by_format(core["quality"]["missing_by_format"]),
                viz.log_odds_bar(core["log_odds"])]
        self.assertTrue(all(hasattr(f, "to_dict") for f in figs))


if __name__ == "__main__":
    unittest.main()
