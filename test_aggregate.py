"""Check the accounting independently of CT access."""

import unittest
from itertools import combinations, product

import numpy as np

from aggregate import costs, macro, series


def row(block, value, rank, tree=1):
    return dict(
        block=block,
        tree=tree,
        impact=rank,
        dispersal=0,
        split=-rank,
        length=rank,
        auto=6.0,
        ask=6.0 - value,
        ask_soft=6.0 - value / 2,
        ask_noise20=6.0 - 0.6 * value,
        ask_soft_noise20=6.0 - 0.3 * value,
        middle=6.0 - value / 3,
    )


class TestStudy(unittest.TestCase):
    def setUp(self):
        self.data = {
            "s": [row("s", 2, 4), row("s", -1, 4, 2), row("s", 0, 2, 2)],
            "t": [row("t", -1, 8), row("t", 4, 9), row("t", 2, 5), row("t", 1, 3), row("t", 3, 1)],
        }

    def test_uniform_expectation(self):
        # 1 out of 3 and 2 out of 5. Exhaust every choice.
        sets = [list(combinations(self.data["s"], 1)), list(combinations(self.data["t"], 2))]
        gains = []
        for left, right in product(*sets):
            gains.append(sum(6.0 - x["ask"] for x in left + right))
        r = costs(self.data, 0.4)
        self.assertEqual(r["budget"], 3)
        self.assertAlmostEqual(r["uniform"]["gain_per_answer"], np.mean(gains) / 3)
        self.assertAlmostEqual(r["uniform"]["mean"], 6.0 - np.mean(gains) / 8)

    def test_fixed_rank_tie_and_mixed_answers(self):
        r = costs(self.data, 0.4)["impact"]
        self.assertAlmostEqual(r["gain_per_answer"], 5 / 3)
        self.assertAlmostEqual(r["mean"], 6.0 - 5 / 8)
        self.assertAlmostEqual(r["mean_midpoint"], 6.0 - 5 / 24)
        self.assertAlmostEqual(r["mean_flip20"], 6.0 - 3 / 8)
        self.assertAlmostEqual(r["soft_flip20"], 6.0 - 1.5 / 8)
        self.assertEqual(r["worsened"], 1)
        self.assertEqual(r["asked_over4"], 3)
        self.assertEqual(r["mean_over4"], 6)

    def test_full_review(self):
        r = costs(self.data, 1)
        for method in ("uniform", "length", "split", "dispersal"):
            self.assertEqual(r["impact"], r[method])

    def test_tree_across_two_blocks(self):
        r = self.data["s"] + self.data["t"]
        self.assertAlmostEqual(macro(r, "ask"), (4.0 + 6.5 + 4.2) / 3)

    def test_partial_data_rejected(self):
        with self.assertRaises(ValueError):
            series([dict(a="NaN")], "a")
        with self.assertRaises(ValueError):
            costs(self.data, 0.05)
