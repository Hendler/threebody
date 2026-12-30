"""Direct checks of the arbitrary-body example."""

import unittest
from itertools import combinations

import many_body as mb


def dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def snapshot(positions, velocities):
    accelerations = mb.accelerations(positions)
    rows = []
    for i, j in combinations(range(len(positions)), 2):

        def relative(values):
            return [b - a for a, b in zip(values[i], values[j])]

        r, u, a = map(relative, (positions, velocities, accelerations))
        rows.append((dot(r, r), 2 * dot(r, u), 2 * (dot(u, u) + dot(r, a))))
    return rows


class ManyBodyWitness(unittest.TestCase):
    def test_same_snapshot_and_distinct_third_derivative(self):
        for n in (3, 4, 8):
            with self.subTest(n=n):
                self.assertEqual(snapshot(*mb.initial(n, 1)), snapshot(*mb.initial(n, -1)))
                a, b, *_ = mb.accelerations(mb.initial(n, 1)[0])
                self.assertAlmostEqual(8 * (b[1] - a[1]), mb.JERK_GAP)
                # The common lower derivatives cancel in the short-time difference.
                time = 0.01
                plus, minus = (mb.ab_squared(mb.simulate(n, spin, time)) for spin in (1, -1))
                self.assertAlmostEqual(6 * (plus - minus) / time**3, mb.JERK_GAP, delta=0.001)

    def test_only_the_projected_spin_reverses(self):
        # Mixed heights, rates along the axis, and common expansion.
        positions = [(0, 0, 0), (1, 0, 0), (0, 2, 0), (0, 0, 3), (2, 1, 1)]
        axial = (0, 2, 1, -3, 5)

        def motion(spin):
            return [
                (x - spin * y, y + spin * x, w) for (x, y, _), w in zip(positions, axial, strict=True)
            ]

        plus, minus = motion(2), motion(-2)
        self.assertEqual(snapshot(positions, plus), snapshot(positions, minus))
        self.assertNotEqual(dot(plus[1], positions[2]), dot(minus[1], positions[2]))

        # A shear across the plane breaks the shared snapshot.
        def shear(velocities):
            return [(u + y, v, w) for (_, y, _), (u, v, w) in zip(positions, velocities, strict=True)]

        self.assertNotEqual(snapshot(positions, shear(plus)), snapshot(positions, shear(minus)))

    def test_step_halving_converges_quadratically(self):
        gaps = []
        for steps in (25, 50, 100):
            plus, minus = (mb.ab_squared(mb.simulate(4, spin, steps=steps)) for spin in (1, -1))
            gaps.append(plus - minus)
        ratio = (gaps[0] - gaps[1]) / (gaps[1] - gaps[2])
        self.assertAlmostEqual(ratio, 4, delta=0.01)

    def test_axis_bodies_move_and_attract_the_triangle(self):
        positions, _ = mb.initial(4, 1)
        self.assertEqual(mb.accelerations(positions)[0][2], 1)
        final = mb.simulate(4, 1)
        self.assertGreater(final[0][2], 0)
        self.assertLess(final[3][2], 1)
