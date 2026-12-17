import unittest
import numpy as np
from scipy.integrate import solve_ivp
from calibrated import liquidity_step, paired


class DepthTests(unittest.TestCase):
    def test_constant_depth(self):
        d, impact = liquidity_step(1., .047, .05, 0., .5)
        self.assertAlmostEqual(d,1.)
        self.assertAlmostEqual(impact,.047)

    def test_no_replenishment(self):
        u = np.zeros((2,1000))
        losses = paired(u,np.zeros((600,2)),0,.1,cap=1,kappa=0,depletion=4,recovery=0)
        volume = .1*(1-np.exp(-30))
        expected = -np.expm1(-np.expm1(4*volume)/4)
        for loss in losses[:2]:
            np.testing.assert_allclose(loss,expected,atol=1e-12,rtol=0)

    def test_recovery_and_bounds(self):
        d = .25
        for _ in range(20):
            d,_ = liquidity_step(d,0,.05,4,.5)
        self.assertAlmostEqual(d,1-.75*np.exp(-.5))
        for v in np.linspace(0,.1,50):
            d,_ = liquidity_step(d,v,.05,4,.5)
            self.assertTrue(0<d<=1)

    def test_independent_continuous_solver(self):
        # Before any threshold is crossed the smooth ODE has no jumps.
        def rhs(t,state):
            x,b,d = state
            return [-.01005*x-b/d,-b,.5*(1-d)-4*b*d]
        ref = solve_ivp(rhs,[0,2],[0,.04,1],rtol=1e-11,atol=1e-13)
        self.assertTrue(ref.success)
        target = -np.expm1(ref.y[0,-1])
        errors = []
        for dt in [.05,.025]:
            on,off,count = paired(np.zeros((1,1000)),np.zeros((round(2/dt),1)),
                                  0,.04,dt=dt,depletion=4,recovery=.5)
            self.assertEqual(count[0],0)
            self.assertAlmostEqual(on[0],off[0],places=14)
            errors.append(abs(target-on[0]))
        self.assertLess(errors[1],errors[0])
        self.assertLess(errors[1],1e-5)
