import unittest
import numpy as np
from block_model import blocks, background_steps, rolling, paired


class BlockChecks(unittest.TestCase):
    def test_contiguous(self):
        p = blocks(np.arange(1000),200,np.random.default_rng(7))
        np.testing.assert_array_equal(np.diff(p,axis=1),1)

    def test_recovery_tracks_background(self):
        p = np.random.default_rng(5).normal(0,.001,(10,30))
        expected = -np.expm1(np.minimum(0,p.cumsum(1).min(1)))
        for dt in [.05,.025]:
            steps = background_steps(p,dt)
            on,off,n = paired(np.zeros((10,1000)),steps,1.,0,dt=dt,depletion=4)
            np.testing.assert_allclose(off,expected,atol=1e-14)
            np.testing.assert_allclose(on,expected,atol=1e-14)
            self.assertFalse(n.any())

    def test_last_day_cannot_change_simulated_paths(self):
        data = np.random.default_rng(0).normal(0,.001,(12,1440))
        before,_ = rolling(data[:8],data[8:],"test",2)
        data[-1] *= 5
        after,_ = rolling(data[:8],data[8:],"test",2)
        self.assertTrue(before.equals(after))
