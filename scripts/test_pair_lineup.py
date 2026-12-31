"""Check the first-lineup examples against direct Cartesian free fall."""

from math import sqrt
import unittest

import first_lineup as lineup


EDGES = ((1, 2), (2, 0), (0, 1))
CASES = ((4, 1, 1), (1, 4, 1))


def area(q):
    return ((q[0] - q[1]).conjugate() * (q[2] - q[1])).imag


def field(m, q, v):
    """Cartesian accelerations and their physical time derivatives."""
    acc, jerk = [0j] * 3, [0j] * 3
    for i, k in EDGES:
        x, w = q[k] - q[i], v[k] - v[i]
        d = abs(x)
        g = x / d**3
        dg = (w - 3*x*(x.conjugate()*w).real / d**2) / d**3
        acc[i] += m[k]*g
        acc[k] -= m[i]*g
        jerk[i] += m[k]*dg
        jerk[k] -= m[i]*dg
    return acc, jerk


def hermite(m, q, v, dt):
    """An independent fourth-order Hermite predictor and two corrections."""
    acc, jerk = field(m, q, v)
    pos = [x + dt*(w + dt*(a/2 + dt*j/6)) for x, w, a, j in zip(q, v, acc, jerk)]
    vel = [w + dt*(a + dt*j/2) for w, a, j in zip(v, acc, jerk)]
    for _ in range(2):
        end_acc, end_jerk = field(m, pos, vel)
        vel = [w + dt*((a+b)/2 + dt*(j-k)/12)
               for w, a, b, j, k in zip(v, acc, end_acc, jerk, end_jerk)]
        pos = [x + dt*((w+z)/2 + dt*(a-b)/12)
               for x, w, z, a, b in zip(q, v, vel, acc, end_acc)]
    return pos, vel


def cartesian_first(m, x):
    """Use physical positions, time and signed area throughout, for regular crossings."""
    q, v, t = [0.5, -0.5, x + 1.2j], [0j] * 3, 0.
    for _ in range(3000):
        # Take 1% of the shortest instantaneous two-body time scale.
        dt = .01 * min(sqrt(abs(q[i]-q[k])**3 / (m[i]+m[k])) for i, k in EDGES)
        pos, vel = hermite(m, q, v, dt)
        if area(pos) <= 0:
            low, high = 0., dt
            for _ in range(36):
                mid = (low+high)/2
                trial, _ = hermite(m, q, v, mid)
                if area(trial) > 0:
                    low = mid
                else:
                    high = mid
            return t+mid, trial
        q, v, t = pos, vel, t+dt
    raise AssertionError("Cartesian integration did not resolve the first crossing")


class FirstLineup(unittest.TestCase):
    def test_cartesian_crossings(self):
        for m in CASES:
            for x in (.02, .05, .30):
                with self.subTest(m=m, x=x):
                    t, q = cartesian_first(m, x)
                    state = lineup.first(m, x, ds=1/256)
                    p = lineup.points(m, state)
                    self.assertAlmostEqual(state[-1], t, delta=2e-9)
                    self.assertLess(abs(area(p)), 1e-13)
                    for i, k in EDGES:
                        self.assertLess(abs((p[i]-p[k]) - (q[i]-q[k])), 5e-9)
                    # At the closest of these lineups AB is only about 8e-6.
                    a, b, c = lineup.lengths(m, state)
                    self.assertAlmostEqual(c / abs(q[0]-q[1]), 1., delta=1e-6)
                    self.assertAlmostEqual(abs(a-b), c, delta=1e-13)
                    self.assertEqual(b > a, m == (4, 1, 1) and x == .02)

    def test_conservation_along_the_path(self):
        for m in CASES:
            a, b, c = m
            mu, nu = a*b/(a+b), c*(a+b)/sum(m)
            x = .05
            initial = -a*b - a*c/abs(x-.5+1.2j) - b*c/abs(x+.5+1.2j)
            state = lineup.start(m, x, 1.2)
            end = lineup.first(m, x, ds=1/128)
            for _ in range(256):
                w, p, y, v, e, t = state
                bc, ac, ab = lineup.lengths(m, state)
                energy = mu*e + nu*abs(v)**2/2 - a*c/ac - b*c/bc
                spin = 2*mu*(w.conjugate()*p).imag + nu*(y.conjugate()*v).imag
                self.assertAlmostEqual(energy, initial, delta=3e-9)
                self.assertAlmostEqual(spin, 0, delta=2e-10)
                self.assertAlmostEqual(2*abs(p)**2, a+b+ab*e, delta=2e-9)
                if state == end:
                    break
                self.assertGreater(area(lineup.points(m, state)), 0)
                trial = lineup.step(m, state, 1/128)
                state = end if lineup.margin(trial) <= 0 else trial
                self.assertGreater(state[-1], t)
            else:
                self.fail("first lineup missing from sampled path")

    def test_right_angle_opens_but_acute_release_can_cross_twice(self):
        m = (16, 1, 1)
        for x in (.5, .2):
            state = lineup.start(m, x, 1.2)
            end = lineup.first(m, x, ds=1/256)
            gaps, cosines = [], []
            for _ in range(256):
                a, b, c = lineup.lengths(m, state)
                gaps.append(a-b)
                cosines.append((b*b+c*c-a*a)/(2*b*c))
                if state == end:
                    break
                trial = lineup.step(m, state, 1/256)
                state = end if lineup.margin(trial) <= 0 else trial
            self.assertEqual(state, end)
            self.assertGreater(gaps[0], 0)
            self.assertGreater(gaps[-1], 0)
            if x == .5:
                self.assertAlmostEqual(cosines[0], 0.)
                self.assertTrue(all(v < u for u, v in zip(cosines, cosines[1:])))
                self.assertGreater(min(gaps), 0)
            else:
                self.assertLess(min(gaps), -.012)
                _, q = cartesian_first(m, x)
                self.assertAlmostEqual(gaps[-1], abs(q[1]-q[2])-abs(q[0]-q[2]), delta=1e-9)

    def test_transition_refinement_and_nearby_samples(self):
        # Numerical agreement around one transition does not certify uniqueness.
        coarse, medium, fine = (lineup.boundary(ds=1/k) for k in (64, 128, 256))
        self.assertLess(abs(fine-medium), abs(medium-coarse)/8)
        self.assertAlmostEqual(fine, .03354879058, delta=1e-10)
        m = (4, 1, 1)
        for dx in (-1e-5, 1e-5):
            t, q = cartesian_first(m, fine + dx)
            state = lineup.first(m, fine + dx)
            self.assertAlmostEqual(state[-1], t, delta=2e-9)
            self.assertEqual(abs(q[1]-q[2]) > abs(q[0]-q[2]), dx > 0)
            a, b, c = lineup.lengths(m, state)
            self.assertEqual(a > b, dx > 0)
            self.assertTrue(2e-12 < c < 6e-12)
            self.assertAlmostEqual(c/abs(q[0]-q[1]), 1., delta=.005)

    def test_symmetric_binary_and_invalid_inputs(self):
        m = (1, 1, 1)
        a, b, c = lineup.lengths(m, lineup.first(m, 0))
        self.assertAlmostEqual(a, b, delta=1e-14)
        self.assertGreater(a, .6)
        self.assertLess(c, 1e-20)
        for args in [((1, 0, 1), 0), (m, float("nan")), (m, 0, -1),
                     (m, 0, 1.2, 0), (m, 0, float("inf"))]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                lineup.first(*args)


if __name__ == "__main__":
    unittest.main()
