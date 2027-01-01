"""Cartesian checks for the tetrahedron and the shared-field construction."""

import itertools
import math
import unittest
from unittest.mock import patch

import mask_spin as ms


def squared_series(positions, velocities, order=7):
    """Independent four-body Taylor series from direct unit-mass pair forces."""
    x = [positions, velocities]
    edges = tuple(itertools.combinations(range(4), 2))
    squared = {edge: [] for edge in edges}
    vectors = {edge: [] for edge in edges}
    factors = {edge: [] for edge in edges}
    for n in range(order + 1):
        acc = [[0.0] * 3 for _ in positions]
        for i, j in edges:
            r, s, f = vectors[i, j], squared[i, j], factors[i, j]
            r.append(tuple(a - b for a, b in zip(x[n][j], x[n][i])))
            s.append(sum(ms.dot(r[k], r[n-k]) for k in range(n+1)))
            if n + 2 > order:
                continue
            # The inverse cube f = s^(-3/2) satisfies 2 s f' = -3 s' f.
            if n:
                f.append(-sum((2*n+k)*s[k]*f[n-k] for k in range(1, n+1)) / (2*n*s[0]))
            else:
                f.append(s[0] ** -1.5)
            for axis in range(3):
                force = sum(f[k]*r[n-k][axis] for k in range(n+1))
                acc[i][axis] += force
                acc[j][axis] -= force
        if n + 2 <= order:
            x.append([[a / ((n+1)*(n+2)) for a in row] for row in acc])
    return squared


def spin_gaps(positions, omega, expansion, vertical):
    series = []
    for w in (omega, -omega):
        velocities = [(expansion*x - w*y, expansion*y + w*x, vertical*z)
                      for x, y, z in positions]
        series.append(squared_series(positions, velocities))
    plus, minus = series
    return {e: [p - m for p, m in zip(plus[e], minus[e])] for e in plus}


class Tetrahedron(unittest.TestCase):
    def test_first_gap_at_each_order(self):
        u, y = 2/3, math.sqrt(11)/6
        w = math.sqrt(37/32)
        # Order, initial y, spin, horizontal and vertical rates, (g-f)^(order-3).
        cases = [
            (3, 1, w, 0, 0, 1 - (1.25 + u*u) ** -1.5),
            (4, y, w, 0, 1, 3*u*u),
            (5, y, 1, 0, 0, -3*u*u*(1-w*w)),
            (6, y, w, 1, 1, 3*u*u*w*w),
            (7, y, w, 0, 0, 3*u*u*w*w*(w*w-4)),
        ]
        for order, height, omega, gamma, vertical, derivative in cases:
            with self.subTest(order=order):
                p = [(0, 0, u), (0, 0, -u), (-0.5, height, 0), (0.5, height, 0)]
                gaps = spin_gaps(p, omega, gamma, vertical)
                expected = -8*omega*height*derivative / math.factorial(order)
                self.assertGreater(abs(expected), 1e-4)
                for edge, gap in gaps.items():
                    self.assertLess(max(map(abs, gap[:order])), 1e-11)
                    sign = {(0, 2): 1, (1, 2): 1, (0, 3): -1, (1, 3): -1}.get(edge, 0)
                    self.assertAlmostEqual(gap[order], sign*expected, delta=1e-11)

    def test_rotating_equilateral_base(self):
        a = math.sqrt(3)/2
        p = [(1, 0, 0), (-0.5, a, 0), (-0.5, -a, 0), (0, 0, 2)]
        for gap in spin_gaps(p, 1, 0.2, -0.1).values():
            self.assertLess(max(map(abs, gap)), 1e-11)


class SharedField(unittest.TestCase):
    def test_static_cost_and_interpolation_slopes(self):
        r = math.sqrt(3)
        e = ms.POSITIONS[2]
        for d in (0, r/20, r/10):
            with self.subTest(d=d):
                a = tuple(-d*x for x in e)
                b = ms.along(a, (0, 1, 0), 0.3)
                c = tuple((r/5-d)*x for x in e)
                w = (a, b, c)
                self.assertAlmostEqual(max(math.hypot(*v) for v in w), r/5-d)
                for (i, j), target in zip(ms.EDGES, (0, -r/10, 4*r/10)):
                    edge = ms.along(ms.POSITIONS[j], ms.POSITIONS[i], -1)
                    self.assertAlmostEqual(2*ms.dot(edge, ms.along(w[j], w[i], -1)), target)
                for t in (0.02, 0.01, 0.005):
                    with patch.object(ms, "W", w):
                        plus, minus = ms.trials(t, steps=32)
                    for i in range(3):
                        distance = math.dist([v.x for v in plus.masked[i]],
                                             [v.x for v in minus.masked[i]])
                        slope = math.dist(plus.control[i], minus.control[i]) / distance
                        if i == 0:
                            self.assertAlmostEqual(slope, 60*d/math.sqrt(21), delta=t)
                        else:
                            self.assertLess(slope, 4*t*t)
