import unittest
import numpy as np
from calibrated import paired, wilson
from cascade_loop import simulate


class CalibratedTests(unittest.TestCase):
    def setUp(self):
        self.u = np.random.default_rng(0).random((3, 1000))

    def test_matches_original_when_noise_and_recovery_are_off(self):
        for sale in [.01, .047, .1]:
            on, off, count = paired(self.u, np.zeros((3000,3)), 0, sale, dt=.01, kappa=0)
            for enabled, loss in [(True,on),(False,off)]:
                original, n = simulate(enabled, sale_size=sale)
                self.assertAlmostEqual(loss[0], -np.expm1(min(original)), places=11)
                if enabled:
                    self.assertEqual(count[0], n)

    def test_against_direct_threshold_loop(self):
        dw = np.random.default_rng(51).normal(0,.2,(600,3))
        on,off,count = paired(self.u,dw,.001)
        for i in range(3):
            levels = np.log((1-1/(2+18*self.u[i]))/.995)
            for enabled, loss in [(True,on),(False,off)]:
                alive = np.ones(1000, dtype=bool)
                low = x = 0.
                b = .047
                for step in dw[:,i]:
                    sold = b*(1-np.exp(-.05))
                    x += -.01005*x*.05+.001*step-sold
                    b -= sold
                    if enabled:
                        hit = alive & (x <= levels)
                        alive[hit] = False
                        b += .0002*hit.sum()
                    low = min(x,low)
                self.assertAlmostEqual(loss[i], -np.expm1(low), places=11)
                if enabled:
                    self.assertEqual(count[i], (~alive).sum())

    def test_no_forced_sales_when_shock_is_small(self):
        on,off,count = paired(self.u,np.zeros((600,3)),0,.01,kappa=0)
        np.testing.assert_allclose(on,off)
        np.testing.assert_allclose(off,-np.expm1(-.01*(1-np.exp(-30))))
        self.assertFalse(count.any())

    def test_wilson(self):
        np.testing.assert_allclose(wilson(50,100),[.4038315,.5961685],atol=1e-6)
