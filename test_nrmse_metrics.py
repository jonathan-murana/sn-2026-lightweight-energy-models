import unittest

import numpy as np

from nrmse_metrics import summarize_nrmse


class NRMSEMetricsTests(unittest.TestCase):
    def test_unequal_cell_populations_distinguish_global_and_weighted_mean(self):
        metrics = summarize_nrmse([np.full(90, 0.02), np.full(10, -0.10)])
        self.assertAlmostEqual(metrics['global_NRMSE'], np.sqrt(13.6), places=12)
        self.assertAlmostEqual(metrics['weighted_mean_NRMSE'], 2.8, places=12)
        self.assertNotAlmostEqual(metrics['global_NRMSE'], 6.0)

    def test_global_is_unchanged_by_repartitioning_the_same_observations(self):
        grouped = summarize_nrmse([[0.01, -0.03, 0.02], [0.1]])
        regrouped = summarize_nrmse([[0.01], [-0.03, 0.02, 0.1]])
        self.assertAlmostEqual(grouped['global_NRMSE'], regrouped['global_NRMSE'])
        self.assertNotAlmostEqual(
            grouped['weighted_mean_NRMSE'], regrouped['weighted_mean_NRMSE']
        )

    def test_empty_cells_have_no_weight_and_invalid_residuals_are_rejected(self):
        self.assertEqual(summarize_nrmse([[], [0.02]]), summarize_nrmse([[0.02]]))
        for cells in ([], [[]], [[np.nan]], [[np.inf]], [[[0.01, 0.02]]]):
            with self.subTest(cells=cells), self.assertRaises(ValueError):
                summarize_nrmse(cells)


if __name__ == '__main__':
    unittest.main()
