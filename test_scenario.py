import unittest
import numpy as np
from three_traders import simulate_three, random_three
from model_checks import verify


class ScenarioChecks(unittest.TestCase):
    def test_trace_and_quantity_balance(self):
        trace = simulate_three()
        self.assertEqual([r[4] for r in trace], [["A"],[],["B"],[],[]])
        self.assertAlmostEqual(sum(r[1] for r in trace)+trace[-1][-1],.14)
        self.assertAlmostEqual(trace[0][3],-.1*(1-np.exp(-1)))

    def test_randomised_pairs(self):
        a,b = np.random.default_rng(9), np.random.default_rng(9)
        for _ in range(100):
            args = random_three(a,.00049)
            self.assertAlmostEqual(args[1].sum(),.06)
            trace = simulate_three(*args)
            self.assertEqual(trace,simulate_three(*random_three(b,.00049)))
            off = simulate_three(*args,feedback=False)
            self.assertTrue(all(x[3] <= y[3]+1e-12 for x,y in zip(trace,off)))
            names = [name for row in trace for name in row[4]]
            self.assertEqual(len(names),len(set(names)))
            forced = sum(args[1]["ABC".index(name)] for name in names)
            self.assertAlmostEqual(sum(r[1] for r in trace)+trace[-1][-1],.1+forced)

    def test_unleveraged_and_price_impact(self):
        checks = verify()
        self.assertTrue(checks.simulated_loss.is_monotonic_increasing)
        self.assertTrue((checks.liquidations==0).all())
