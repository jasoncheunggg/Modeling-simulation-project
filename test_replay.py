import unittest

import numpy as np

from cascade_loop import simulate
from replay import load_windows


class ReplayTests(unittest.TestCase):
    def test_replay_without_sale(self):
        _, windows = load_windows()
        moves = windows[0]
        path, count = simulate(False, sale_size=0, minute_returns=moves)
        np.testing.assert_allclose(path[100::100], moves.cumsum(), atol=1e-12)
        self.assertEqual(count, 0)

    def test_sale_only(self):
        path, count = simulate(False)
        self.assertAlmostEqual(path[-1], -.1, places=12)
        self.assertEqual(count, 0)

    def test_zero_returns(self):
        self.assertEqual(simulate(True), simulate(True, minute_returns=np.zeros(30)))

    def test_no_repeat_liquidations(self):
        path, count = simulate(True, sale_size=1)
        self.assertEqual(count, 1000)
        self.assertAlmostEqual(path[-1], -1.2, places=10)
