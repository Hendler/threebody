"""Algebra, scale, work counts and reference checks for Kepler splitting."""

from math import cos, dist, hypot, pi, sin, sqrt
import unittest
from unittest.mock import patch

import curve_lab
import fitted_orbit as fit
import kepler_comparison as kc
from triangle import add, scale, sub


class KeplerComparison(unittest.TestCase):
    def test_two_body_drift_circle_and_eccentric_ellipse(self):
        r, v = kc._kepler(8., (2., 0., 0.), (0., 2., 0.), .7)
        self.assertLess(dist(r, (2*cos(.7), 2*sin(.7), 0)), 1e-14)
        self.assertLess(dist(v, (-2*sin(.7), 2*cos(.7), 0)), 1e-14)
        for e in (.3, .85):
            start = (1-e, 0., 0.)
            vel = (0., 0., sqrt((1+e)/(1-e)))
            r, v = kc._kepler(1., start, vel, pi)
            self.assertLess(dist(r, (-1-e, 0, 0)), 3e-13)
            self.assertLess(dist(v, (0, 0, -1/vel[2])), 3e-13)
            r, v = kc._kepler(1., start, vel, .71)
            x, u = kc._kepler(1., r, v, -.71)
            self.assertLess(dist(x, start), 2e-13)
            self.assertLess(dist(u, vel), 2e-13)

    def test_kick_plus_kepler_matches_cartesian_gravity(self):
        a, b, c = masses = (1.7, .3, .5)
        xyz = [(2., .3, -.1), (.2, -.8, .1), (.5, .4, .3)]

        def gravity(d):
            return scale(d, hypot(*d)**-3)

        def jacobi(values):
            x, planet, moon = values
            center = scale(add(scale(planet, b), scale(moon, c)), 1/(b+c))
            return sub(moon, planet), sub(x, center)

        acc = []
        for i, x in enumerate(xyz):
            u = (0., 0., 0.)
            for j, y in enumerate(xyz):
                if j != i:
                    u = add(u, scale(gravity(sub(y, x)), masses[j]))
            acc.append(u)
        inner, outer = jacobi(acc)
        r, y = jacobi(xyz)
        kick_r, kick_y = kc._kick(masses, r, y)
        self.assertLess(dist(inner, sub(kick_r, scale(gravity(r), b+c))), 1e-14)
        self.assertLess(dist(outer, sub(kick_y, scale(gravity(y), a+b+c))), 1e-14)

    def test_kick_nodes_and_work(self):
        case = fit.satellite()
        for name, rule in kc.RULES.items():
            for power in range(2*len(rule)):
                self.assertAlmostEqual(sum(w*x**power for x, w in rule), 1/(1+power))
            with patch.object(kc, "_kick", wraps=kc._kick) as kick, \
                 patch.object(kc, "_kepler", wraps=kc._kepler) as drift:
                kc.propagate(case, 64, name)
                count = 64//len(rule)*len(rule)
                self.assertEqual(kick.call_count, count)
                self.assertEqual(drift.call_count, 2*(count+1))
                elapsed = sum(call.args[-1] for call in drift.call_args_list[::2])
                self.assertAlmostEqual(elapsed, case["duration"], places=15)

    def test_published_satellite_cases(self):
        self.assertEqual(kc.METRES, curve_lab.METRES)
        for e in (0., .0001, .001, .3):
            ref = curve_lab.oracle(fit.satellite(eccentricity=e))
            errors = [kc.miss(e, n, ref) for n in (32, 64, 128, 256)]
            self.assertLess(errors[1], errors[0]/20)
            self.assertLess(errors[2], errors[1]/4)
            self.assertLess(errors[3], 1e-6)
            self.assertLess(errors[1], kc.miss(e, 64, ref, "SABA2"))
            if e == 0:
                self.assertTrue(1e-7 < errors[1] < 1e-6)
                self.assertTrue(.02 < kc.miss(e, 64, ref, "Strang") < .025)
            elif e == .3:
                self.assertTrue(1e-5 < errors[1] < 2e-5)

    def test_domain_guards(self):
        for velocity in ((1., 0., 0.), (0., 2., 0.)):
            with self.assertRaises(ValueError):
                kc._kepler(1., (1., 0., 0.), velocity, .1)
        for n in (0, 2, 1.5):
            with self.assertRaises(ValueError):
                kc.propagate(fit.satellite(), n)


if __name__ == "__main__":
    unittest.main()
