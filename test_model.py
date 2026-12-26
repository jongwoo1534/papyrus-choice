"""Behavioral and algebraic checks. No external data, GPU or network."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from blocks import tracks, windows
from papyrus_choice import Bridge, Settings
from papyrus_choice.synthetic import example
from study import analyze, at_crossing, gaps


class TestBridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.image, cls.a, cls.b = example()
        cls.br = Bridge(cls.image, cls.a, cls.b)
        cls.opt = cls.br.opt

    def test_geometry(self):
        br = self.br
        np.testing.assert_allclose(br.frame @ br.frame.T, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(br.mass.sum(1), 1.0, atol=1e-6)
        self.assertGreaterEqual(float(br.mass.min()), 0.0)
        for arr in (br.center, br.choices().left, br.choices().right):
            np.testing.assert_allclose(arr[[0, -1]], [self.a, self.b], atol=1e-6)
            np.testing.assert_allclose((arr - br.a) @ br.frame[0], br.d, atol=1e-6)
        self.assertIn(br.at, br.valid)
        self.assertTrue(np.all(br.scores[br.valid] <= br.scores[br.at] + 1e-9))
        self.assertGreater(br.choices().gap, 1.0)

    def test_transpose(self):
        rng = np.random.default_rng(989)
        for i in [1, self.br.at, self.br.count - 2]:
            for channels in [1, 7]:
                x = rng.standard_normal((len(self.br.grid), channels)).astype(np.float32)
                y = rng.standard_normal(x.shape).astype(np.float32)
                lhs = np.sum(self.br.transfer(x, i, 1) * y, dtype=np.float64)
                rhs = np.sum(x * self.br.transfer(y, i, -1), dtype=np.float64)
                np.testing.assert_allclose(lhs, rhs, rtol=1e-5, atol=4e-5)

    def test_separate_path_integration_and_score(self):
        br = self.br
        for t in range(3, br.count - 3, 3):
            paths = br.choices(t)
            p = paths.probability_a
            self.assertGreaterEqual(p + 1e-6, br.opt.minority)
            self.assertLessEqual(p, 1.0 - br.opt.minority + 1e-6)
            ax, k = br.cuts[t]
            side = br.bins[ax] <= k
            by_geometry = br.grid @ paths.cut.direction < paths.cut.threshold - 1e-8
            np.testing.assert_array_equal(side, by_geometry)
            other, q = br.conditioned(t, ~side)
            self.assertAlmostEqual(p + q, 1.0, places=5)
            np.testing.assert_allclose(paths.right, other, atol=1e-4)
            np.testing.assert_allclose(paths.center, p * paths.left + (1 - p) * other, atol=1e-4)
            # Directly recompute the objective from a pair of independently
            # conditioned full paths. The production sweep uses moments.
            difference = (paths.left - other) @ br.frame[1:].T
            direct = p * (1 - p) * np.square(br.basis.T @ difference).sum() / (br.count - 1)
            np.testing.assert_allclose(direct, paths.cut.expected_gain, rtol=4e-5, atol=1.0e-5)
            # Independent conditional means occupy the requested sides.
            self.assertTrue(at_crossing(br, paths.left, paths.cut)[0])
            self.assertFalse(at_crossing(br, other, paths.cut)[0])

    def test_order_symmetry(self):
        reverse = Bridge(self.image, self.b, self.a, self.opt)
        np.testing.assert_allclose(reverse.center[::-1], self.br.center, atol=0.025)

    def test_oblique_and_boundary(self):
        a = np.array([2.1, 8.0, 2.1])
        b = np.array([15.0, 22.25, 87.0])
        br = Bridge(self.image, a, b)
        self.assertTrue(br.outside.any())
        self.assertFalse((br.mass.reshape(br.tiles.shape)[br.outside] > 0).any())
        for s in (br.center, br.choices().right, br.choices().left):
            self.assertTrue((s >= -1e-4).all())
            self.assertTrue((s <= np.asarray(self.image.shape) - 1 + 1e-4).all())
            np.testing.assert_allclose(s[[0, -1]], [a, b], atol=1.0e-5)

    def test_invalid_inputs(self):
        for b in (self.a, self.a - 70, [1, np.nan, 12], [1, 4], [1, 8, 999]):
            with self.assertRaises(ValueError):
                Bridge(self.image, self.a, b)
        with self.assertRaises(ValueError):
            Bridge(self.image[0], self.a, self.b)
        with self.assertRaises(ValueError):
            Bridge(self.image, self.a, self.b, Settings(radius=500))
        with self.assertRaises(ValueError):
            self.br.choices(0)
        with self.assertRaises(ValueError):
            self.br.choices(-1)

    def test_distances(self):
        curve = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 6.0]])
        test = np.array([[5.0, 1.0, 0.0], [10.0, 2.0, 3.0], [-3.0, 0.0, 0.0], [10.0, 0.0, 6.0]])
        np.testing.assert_allclose(gaps(test, curve), [1.0, 2.0, 3.0, 0.0])

    def test_simulation_has_one_bit_and_noisy_expectation(self):
        p = self.br.choices().left[::3]
        self.assertTrue(np.allclose(p[-1], self.b))
        row = analyze(self.br, p)
        self.assertLess(row["ask"], 1e-5)
        self.assertGreater(row["auto"], row["ask"])
        self.assertAlmostEqual(row["ask_noise20"], 0.8 * row["ask"] + 0.2 * row["ask_flip"])
        self.assertLess(row["far_n"], len(p) - 2)

    def test_nml_walk_and_offset(self):
        root = '<things><thing id="8"><nodes>'
        nodes = "".join(f'<node id="{j}" x="{100 + j * 16}" y="230" z="345"/>' for j in range(1, 9))
        edges = "".join(f'<edge source="{j + 1}" target="{j}"/>' for j in range(1, 7))
        edges += '<edge source="8" target="2"/>'
        nml = root + nodes + "</nodes><edges>" + edges + "</edges></thing></things>"
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "mini.nml"
            f.write_text(nml, encoding="utf-8")
            origin = np.array([300.0, 200.0, 100.0])
            curves = list(tracks(f, origin))
            self.assertEqual(len(curves), 3)
            self.assertEqual(sum(len(c[1]) - 1 for c in curves), 7)
            cases = list(windows(f, origin, (150, 150, 150), span=80, mininterior=4))
            self.assertEqual(len(cases), 1)
            self.assertEqual((cases[0].i, cases[0].j), (2, 7))
            np.testing.assert_allclose(cases[0].clicks[0], [45.0, 30.0, 32.0])


if __name__ == "__main__":
    unittest.main()
