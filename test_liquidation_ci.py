import unittest
import numpy as np
from calibrated import summary, liquidation_stats


class MeanIntervalTests(unittest.TestCase):
    def test_known_t_critical_value(self):
        result = liquidation_stats([400,500,600])
        half = 4.30265273*.1/np.sqrt(3)
        self.assertAlmostEqual(result["liquidation_ci_low"],.5-half)
        self.assertAlmostEqual(result["liquidation_ci_high"],.5+half)

    def test_all_trials_including_zero_baseline(self):
        result = summary(np.array([0.,.3]),np.array([0.,.1]),np.array([0,800]))
        self.assertEqual(result["valid"],1)
        self.assertEqual(result["liquidation_n"],2)
        self.assertEqual(result["liquidated_share"],.4)

    def test_no_estimated_variation(self):
        for counts in [[0],[0,0,0]]:
            self.assertTrue(np.isnan(liquidation_stats(counts)["liquidation_ci_low"]))
