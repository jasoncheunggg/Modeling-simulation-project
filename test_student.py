import unittest
import numpy as np
from calibrated import validate
from student import compare, fit_df, student_steps, scales


class StudentTests(unittest.TestCase):
    def test_fit(self):
        data = np.random.default_rng(7).standard_t(5, size=(100,1440))
        self.assertAlmostEqual(fit_df(data),5,delta=.4)

    def test_shared_minute_scale(self):
        z = np.random.default_rng(4).normal(size=(80,12))
        fine = student_steps(z,.025,np.random.default_rng(12),4)
        coarse = student_steps(z.reshape(-1,2,12).sum(1),.05,np.random.default_rng(12),4)
        np.testing.assert_allclose(fine.reshape(-1,2,12).sum(1),coarse,atol=1e-14)

    def test_gaussian_reference(self):
        data = np.random.default_rng(4).normal(0,.001,(6,1440))
        base = validate(data[:4],data[4:])
        _, runs = compare(data[:4],data[4:],4,3)
        np.testing.assert_allclose(runs.loc[0,base.index].to_numpy(float),base.model)

    def test_variance(self):
        rng = np.random.default_rng(3)
        with self.assertRaises(ValueError):
            scales(rng,2,(1,))
        samples = rng.normal(size=200000)*scales(rng,6,(200000,))
        self.assertAlmostEqual(samples.var(),1,delta=.025)
