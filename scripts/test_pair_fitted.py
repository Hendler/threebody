"""Regression checks for the signed force-curve fit in fitted_orbit.py."""

from math import cos, cosh, dist, pi, sin, sinh, sqrt
import unittest

import fitted_orbit as fit
import triangle as tr


def initial(case):
    return tr.State.from_model(tr.model_for(case))


class FittedOrbit(unittest.TestCase):
    def test_both_signs_and_removable_zero(self):
        self.assertEqual(fit._weights(0.), (1., .5, 1/6, 1/12))
        for k, wave, base in ((1, sin, cos), (-1, sinh, cosh)):
            for z in (.00001, .01, .1, .7):
                s, c, d, b = fit._weights(k*z*z)
                self.assertAlmostEqual(z*s, wave(z))
                self.assertAlmostEqual(1-k*z*z*c, base(z))
                self.assertAlmostEqual(s+k*z*z*d, 1)
                self.assertAlmostEqual(.5*(1+base(z))+k*z*b*wave(z), s)
        with self.assertRaises(ValueError):
            fit._weights(pi*pi)

    def test_unequal_lagrange_and_collinear_euler(self):
        ring = tr.presets()["ring"]["x"]
        line = [(-1, 0, 0), (1, 0, 0), tr.ZERO]
        for x, m, w in ((ring, (1, 3, .5), sqrt(4.5/sqrt(3)**3)),
                        (line, (1, 1, 1), sqrt(1.25))):
            v = [(1-w*b, 2+w*a, .5) for a, b, _ in x]
            start = initial(dict(m=m, x=x, v=v))
            duration = 1.7
            end = fit.integrate(start, duration, 5)
            c, s = cos(w*duration), sin(w*duration)
            for values, predicted in ((start.edges, end.edges), (start.rates, end.rates)):
                for (a, b, z), p in zip(values, predicted):
                    self.assertLess(dist(p, (c*a-s*b, s*a+c*b, z)), 2e-13)
            expected = tr.add(start.origin, tr.scale(start.velocity, duration))
            self.assertLess(dist(end.origin, expected), 1e-14)

    def test_cartesian_reference_and_convergence(self):
        case = dict(tr.presets()["tilt"], duration=1.)
        model = tr.model_for(case)
        start = initial(case)
        ref = fit.reference(case, 12)
        x, v = fit.fm.simulate_state(model, case["duration"], 120)
        self.assertLess(fit.error((tr.two(x), tr.two(v)), ref, start), 5e-10)
        for method, order in (("fitted", 4), ("hermite", 4), ("sixth", 6)):
            errs = []
            for n in (16, 32):
                end = fit.integrate(start, case["duration"], n, method)
                errs.append(fit.error((end.edges, end.rates), ref, start))
            ratio = errs[0]/errs[1]
            self.assertTrue(.65*2**order < ratio < 1.35*2**order, (method, ratio))

    def test_hierarchy_scaling_and_a_loss(self):
        errs = []
        for size in (.004, .002, .001):
            case = fit.satellite(size)
            start = initial(case)
            ref = fit.reference(case, 32)
            end = fit.integrate(start, case["duration"], 64)
            errs.append(fit.error((end.edges, end.rates), ref, start))
        for a, b in zip(errs, errs[1:]):
            self.assertTrue(7.9 < a/b < 8.2)
        for eccentricity in (0., .3):
            case = fit.satellite(eccentricity=eccentricity)
            start = initial(case)
            ref = fit.reference(case, 64)
            def score(method):
                end = fit.integrate(start, case["duration"], 64, method)
                return fit.error((end.edges, end.rates), ref, start)
            if eccentricity == 0:
                self.assertLess(score("fitted"), 2e-9)
                self.assertGreater(score("sixth"), 2e-7)
                self.assertGreater(score("hermite"), .00009)
            else:
                self.assertGreater(score("fitted"), score("sixth"))

    def test_invalid_inputs(self):
        state = initial(fit.satellite())
        for duration, steps in ((0, 1), (1., -1), (1., .5), (float("nan"), 2)):
            with self.assertRaises(ValueError):
                fit.integrate(state, duration, steps)
        with self.assertRaises(ValueError):
            fit.integrate(state, 1., 1)
        with self.assertRaises(ValueError):
            fit.integrate(state, 1., 1, "unknown")
