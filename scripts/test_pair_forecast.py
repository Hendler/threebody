"""Checks for the short-time distance forecast and its model error bounds."""

import json
import math
import subprocess
import sys
import unittest

import forced_motion as fm
import forecast


class Forecast(unittest.TestCase):
    def test_sample_constants_and_refinement(self):
        model = fm.parse(json.loads(forecast.SAMPLE.read_text()))
        nominal, lower, upper = forecast.forecast(model)
        # Minimum distance 4, maximum other mass 0.55, maximum drag 0.3.
        lipschitz = 4 * 0.55 / 8 + 0.3 * 0.15 + 0.05 * math.sqrt(0.05)
        self.assertAlmostEqual(lower, 0.002 / (1.03 + 0.005 * lipschitz), places=14)
        self.assertAlmostEqual(upper, 0.002 / (1 - 0.005 * lipschitz), places=14)
        self.assertAlmostEqual(nominal, 3.979814784, places=9)
        refined, lo, hi = forecast.forecast(model, unknown_accel=0, steps=200)
        self.assertEqual((lo, hi), (0, 0))
        self.assertAlmostEqual(refined, nominal, places=11)

    def test_two_admissible_worlds_attain_the_lower_bound_gap(self):
        # Bias cancels gravity at rest. Prescribe distances 4 ± c t² by
        # compensating for gravity and drag along those exact trajectories.
        mass, gamma, horizon, bound = 0.16, 0.3, 0.5, 0.2
        bodies = [
            dict(mass=mass, drag=gamma, pos=[x, 0, 0], vel=fm.ZERO, bias=[bias, 0, 0])
            for x, bias in [(0, -mass / 16), (4, mass / 16)]
        ]
        model = fm.parse(dict(bodies=bodies))
        nominal, lower, upper = forecast.forecast(model, horizon, bound)
        self.assertEqual(nominal, 4)
        c = lower / horizon**2
        ranges = []
        for sign in (-1, 1):
            def disturbance(t):
                separation = 4 + sign * c * t**2
                u = sign * c * (1 + gamma * t) + mass * (1 / separation**2 - 1 / 16)
                self.assertLessEqual(abs(u), bound)
                return [(-u, 0, 0), (u, 0, 0)]

            a, b = fm.simulate(model, horizon, disturbance=disturbance)
            distance = math.dist(a, b)
            ranges.append(distance)
            self.assertAlmostEqual(distance, 4 + sign * lower, places=10)
            self.assertLessEqual(abs(distance - nominal), upper)
        self.assertAlmostEqual(ranges[1] - ranges[0], 2 * lower, places=10)

    def test_refuse_unresolved_or_oversized_inputs(self):
        model = fm.parse(json.loads(forecast.SAMPLE.read_text()))
        for t, bound, steps in [(0, 1, 1), (math.inf, 1, 1), (1, -1, 1), (1, 1, 0),
                                (1, 1, 2001), (1, math.nan, 1), (3, 1, 100)]:
            with self.subTest(t=t, bound=bound, steps=steps), self.assertRaises(ValueError):
                forecast.forecast(model, t, bound, steps)
        with self.assertRaises(ValueError):
            forecast.bounds(fm.Model(model.bodies[:1]), 0.1, 0.2)

    def test_cli_verdicts_and_no_forecast_after_failed_preflight(self):
        def run(*args):
            return subprocess.run([sys.executable, "-B", forecast.__file__, *args],
                                  capture_output=True, text=True, timeout=5)

        for tol, verdict in [("0.001", "below"), ("0.002", "inside"), ("0.003", "covers")]:
            result = run("--tolerance", tol)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(verdict, result.stdout)
            self.assertIn("rounding", result.stdout)
        result = run("--horizon", "10")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("short-time conditions failed", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
