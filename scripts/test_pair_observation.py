"""Checks for the bounded-error experiment, including all three delay exponents."""

import math
import unittest

import observation_time as ot
import pair_motion as pm
from test_pair_cartesian import TRIANGLE, cartesian_derivatives


class BoundedError(unittest.TestCase):
    def test_gap_vectors_from_cartesian_derivatives(self):
        for order, snapshot in enumerate(ot.EXAMPLES, start=3):
            with self.subTest(order=order):
                pos = TRIANGLE if order > 3 else ((0, 0, 0), (1, 0, 0), (0, 2, 0))
                traces = []
                for sign in (1, -1):
                    if order == 4:
                        vel = [(x - sign * y, sign * x, x + sign * y) for x, y, _ in pos]
                    else:
                        vel = [
                            (-sign * y, sign * x, int(order == 5 and i == 2))
                            for i, (x, y, _) in enumerate(pos)
                        ]
                    _, derivatives = cartesian_derivatives(ot.MASSES, pos, vel)
                    for observed, expected in zip(sum(derivatives[:3], ()), snapshot, strict=True):
                        self.assertAlmostEqual(observed, expected)
                    traces.append(derivatives)
                n, gap = ot.leading_gap(ot.MASSES, snapshot)
                self.assertEqual(n, order)
                for i in range(3):
                    for j in range(n):
                        self.assertAlmostEqual(traces[0][j][i], traces[1][j][i])
                    self.assertAlmostEqual(
                        gap[i], (traces[0][n][i] - traces[1][n][i]) / math.factorial(n)
                    )

    def test_sampled_delay_and_half_step(self):
        expected = ([10, 12], [43, 51], [103, 118])
        for snapshot, times in zip(ot.EXAMPLES, expected, strict=True):
            for steps in (1, 2):
                _, _, actual = ot.experiment(snapshot, 2e-6, 0.001, steps)
                self.assertEqual(actual, times)

    def test_small_noise_limit(self):
        for snapshot in ot.EXAMPLES:
            order, gap = ot.leading_gap(ot.MASSES, snapshot)
            eps = 2e-10
            scale = (4 * eps / max(map(abs, gap))) ** (1 / order)
            _, estimate, (exact, shifted) = ot.experiment(snapshot, eps, scale / 300)
            self.assertAlmostEqual(estimate, scale)
            self.assertAlmostEqual(exact / 300, 2 ** (-1 / order), delta=0.01)
            self.assertAlmostEqual(shifted / 300, 1, delta=0.01)

    def test_touching_intervals_and_cutoff(self):
        a, b = pm.demo_states()
        self.assertIsNone(ot.first_separation(ot.MASSES, (a, b), 0, 0.001, 0))
        self.assertIsNone(ot.first_separation(ot.MASSES, (a, b), 2e-6, 0.001, 102))
        shifted = (a[0] + 0.25, *b[1:])
        self.assertIsNone(ot.first_separation(ot.MASSES, (a, shifted), 0.125, 0.001, 0))
        self.assertEqual(ot.first_separation(ot.MASSES, (a, shifted), 0.124, 0.001, 0), 0)
        with self.assertRaises(ValueError):
            ot.first_separation(ot.MASSES, (a, b), 0, 0, 1)
