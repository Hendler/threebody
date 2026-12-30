"""Compare the distance model with Newton's equations in Cartesian coordinates."""

import math
import unittest

import pair_motion as pm


EDGES = ((0, 1), (1, 2), (2, 0))
MASSES = (1, 2, 1)
TRIANGLE = ((0, 0, 0), (1, 0, 0), (0.5, math.sqrt(3) / 2, 0))
POSITIONS = ((0.5, 0.25, -0.5), (2, -0.5, 1), (-0.75, 1.5, 1.25))
VELOCITIES = ((0.25, -0.25, 0.5), (-0.75, 0.5, 0.125), (0.5, 0.25, 0.25))


def difference(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross_term(positions, velocities):
    p, q = (difference(x, positions[0]) for x in positions[1:])
    u, v = (difference(x, velocities[0]) for x in velocities[1:])
    return dot(p, v) - dot(q, u)


def inverse_cube_derivative(s, n):
    """Explicit chain rule for s(t)^(-3/2), through n=3."""
    if n == 0:
        return s[0] ** -1.5
    first = -1.5 * s[0] ** -2.5
    if n == 1:
        return first * s[1]
    second = 3.75 * s[0] ** -3.5
    if n == 2:
        return first * s[2] + second * s[1] ** 2
    third = -13.125 * s[0] ** -4.5
    return first * s[3] + 3 * second * s[1] * s[2] + third * s[1] ** 3


def cartesian_derivatives(masses, positions, velocities):
    """Return derivatives of positions and squared distances through order five."""
    coords = [positions, velocities]
    distances = [[] for _ in EDGES]
    vectors = [[] for _ in EDGES]
    factors = [[] for _ in EDGES]
    for n in range(6):
        acceleration = [[0.0] * 3 for _ in masses]
        for (i, j), r, s, f in zip(EDGES, vectors, distances, factors):
            r.append(difference(coords[n][j], coords[n][i]))
            s.append(sum(math.comb(n, k) * dot(r[k], r[n - k]) for k in range(n + 1)))
            if n > 3:
                continue
            f.append(inverse_cube_derivative(s, n))
            for axis in range(3):
                force = sum(math.comb(n, k) * r[k][axis] * f[n - k] for k in range(n + 1))
                acceleration[i][axis] += masses[j] * force
                acceleration[j][axis] -= masses[i] * force
        if n <= 3:
            coords.append(acceleration)
    return coords, tuple(zip(*distances))


def taylor(derivatives, dt):
    """Advance Cartesian positions or velocities with their local Taylor series."""
    return tuple(
        tuple(sum(x * dt**k / math.factorial(k) for k, x in enumerate(axis)) for axis in zip(*body))
        for body in zip(*derivatives)
    )


class CartesianComparison(unittest.TestCase):
    def check_observation(self, positions, velocities, order, spin=None, expansion=0):
        _, s = cartesian_derivatives(MASSES, positions, velocities)
        snapshot = s[0] + s[1] + s[2]
        if order >= 4:
            # Avoid roundoff in the exact equality tests at the equilateral snapshot.
            snapshot = (1, 1, 1) + snapshot[3:]
        if order == 5:
            snapshot = snapshot[:3] + (2 * expansion,) * 3 + snapshot[6:]
        obs = pm.observation(MASSES, snapshot)
        self.assertEqual(obs.order, order)
        if order != 5 or expansion:
            self.assertGreater(abs(obs.offset), 1e-6)
        b = cross_term(positions, velocities)
        if spin is not None:
            self.assertAlmostEqual(b, -spin * math.sqrt(3))
        measured = s[order][obs.edge]
        self.assertAlmostEqual(obs.offset + obs.gain * b, measured, places=10)
        self.assertAlmostEqual(obs.recover(measured), b, places=10)

    def test_jerk(self):
        self.check_observation(POSITIONS, VELOCITIES, 3)

    def test_opposite_spins(self):
        for spin in (-1, 1):
            with self.subTest(order=4, spin=spin):
                velocities = tuple((x - spin * y, spin * x, x + spin * y) for x, y, _ in TRIANGLE)
                self.check_observation(TRIANGLE, velocities, 4, spin)
            for expansion in (0, 1):
                with self.subTest(order=5, spin=spin, expansion=expansion):
                    velocities = tuple(
                        (expansion * x - spin * y, expansion * y + spin * x, int(i == 2))
                        for i, (x, y, _) in enumerate(TRIANGLE)
                    )
                    self.check_observation(TRIANGLE, velocities, 5, spin, expansion)

    def test_nonplanar_rollout(self):
        masses = (1.25, 2.0, 0.75)
        positions, velocities = POSITIONS, VELOCITIES
        state = pm.from_cartesian(masses, positions, velocities)
        dt = 1 / 256
        for _ in range(96):
            coords, s = cartesian_derivatives(masses, positions, velocities)
            expected = s[0] + s[1] + s[2] + (cross_term(positions, velocities),)
            for actual, reference in zip(state, expected, strict=True):
                self.assertAlmostEqual(actual, reference, delta=1e-8)
            positions = taylor(coords, dt)
            velocities = taylor(coords[1:], dt)
            state = pm.step(masses, state, dt)
