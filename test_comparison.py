import unittest
import numpy as np
from compare_markets import backgrounds, bootstrap_weights, estimates


class ComparisonTests(unittest.TestCase):
    def test_observed_order_and_training_isolation(self):
        rng = np.random.default_rng(2)
        train,test = rng.normal(0,.001,(2,8,1440))
        a,b = [backgrounds(train,test*k,np.random.default_rng(1)) for k in (1,2)]
        np.testing.assert_array_equal(a['BTC'].ravel(),test.ravel())
        for name in ['Gaussian','Student']:
            np.testing.assert_array_equal(a[name],b[name])
        np.testing.assert_allclose(a['Matched']*2,b['Matched'])

    def test_paired_blocks_and_zero_denominators(self):
        w=bootstrap_weights(10,np.random.default_rng(3),100)
        np.testing.assert_allclose(w.sum(axis=1),1)
        r=estimates((np.ones(480),np.tile([0.,.5,1.],160),np.full(480,500)),w)
        np.testing.assert_allclose(r['cascade'],.5)
        np.testing.assert_allclose(r['liquidated'],.5)
