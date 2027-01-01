"""Independent checks on the controlled opposite-spin trajectories."""

import math
import unittest

import forced_motion as fm
import mask_spin as ms
from test_pair_cartesian import cartesian_derivatives


class SpinMask(unittest.TestCase):
    def test_independent_cartesian_derivatives(self):
        both = []
        for spin in (1, -1):
            bodies = ms.model(spin).bodies
            self.assertEqual(tuple(b.mass for b in bodies), (1, 4, 1))
            _, derivatives = cartesian_derivatives(
                (1, 4, 1), tuple(b.pos for b in bodies), tuple(b.vel for b in bodies)
            )
            both.append(derivatives)
            expected = (0, -6 * spin * math.sqrt(3), 24 * spin * math.sqrt(3))
            for value, ref in zip(derivatives[5], expected):
                self.assertAlmostEqual(value, ref, delta=1e-11)
        for plus, minus in zip(both[0][:5], both[1][:5]):
            self.assertLess(math.dist(plus, minus), 1e-11)

    def test_initial_position_velocity_and_acceleration_are_unchanged(self):
        for trial in ms.trials(0, steps=1):
            for before, after in zip(trial.nominal, trial.masked):
                for p, q in zip(before, after):
                    for x, y in ((p.x, q.x), (p.d, q.d), (p.dd, q.dd)):
                        self.assertAlmostEqual(x, y, delta=1e-13)
            self.assertLess(max(math.hypot(*a) for a in trial.control), 1e-13)

    def test_fifth_order_gap_and_shared_target(self):
        t = 0.01
        pair = ms.trials(t)
        expected = (0, -math.sqrt(3) / 10, 4 * math.sqrt(3) / 10)
        for (i, j), coefficient in zip(ms.EDGES, expected):
            # Use Euclidean distance directly rather than the jet dot product.
            def length_squared(path):
                return math.dist([p.x for p in path[i]], [p.x for p in path[j]])**2

            plus, minus = (length_squared(trial.nominal) for trial in pair)
            self.assertAlmostEqual((plus - minus) / t**5, coefficient, delta=0.0003)
            for trial in pair:
                self.assertAlmostEqual(length_squared(trial.masked), (plus + minus) / 2, delta=2e-15)

    def test_normalized_acceleration_tends_to_one(self):
        ratios = []
        for t in (0.08, 0.04, 0.02, 0.01, 0.005):
            ratio, before, after = ms.summary(t)
            ratios.append(ratio)
            self.assertGreater(before, 1e-12)
            self.assertLess(after, 3e-15)
        self.assertTrue(all(a > b for a, b in zip(ratios, ratios[1:])))
        self.assertAlmostEqual(ratios[-1], 1, delta=0.01)

    def test_reintegrating_controls_reproduces_the_corrected_paths(self):
        # Sample controls at every RK4 stage. Start from the original states
        # and integrate Newton's equations with those controls as the only input.
        end, steps = 0.08, 32
        half_step = end / (2 * steps)
        table = [ms.trials(i * half_step, steps=16) for i in range(2 * steps + 1)]
        for index, (spin, trial) in enumerate(zip((1, -1), ms.trials(end))):
            def control(t):
                return table[round(t / half_step)][index].control

            final = fm.simulate(ms.model(spin), end, steps, disturbance=control)
            for row, target in zip(final, trial.masked):
                self.assertLess(math.dist(row, [p.x for p in target]), 2e-12)
