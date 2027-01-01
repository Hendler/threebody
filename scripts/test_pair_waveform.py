"""Proof regressions for waveform uncertainty and tapered pushes."""

from dataclasses import replace
from itertools import product
import math
import subprocess
import sys
import unittest

import angle_recovery as recovery
import forced_motion as fm
import spin_probe as probe


class TimingVariance(unittest.TestCase):
    def test_blind_schedule_matches_flat_and_tapered_pushes_in_a_medium(self):
        durations = {"box": .003, "tent": .003*math.sqrt(2)}
        blind = recovery.moment_schedule(1, 1e-6, probe.FINITE_JERK, .003**2/12,
                                         durations["tent"]/2)
        self.assertAlmostEqual(blind.error, .71948152)
        estimates = []
        for profile, width in durations.items():
            ref = recovery.schedule(1, 1e-6, probe.FINITE_JERK, width, profile)
            self.assertLess(math.dist(ref.times, blind.times), 1e-14)
            self.assertAlmostEqual(ref.error, blind.error)
            angles = probe.readings(ref, 1, air=True)
            self.assertAlmostEqual(blind.estimate(angles), ref.estimate(angles))
            estimates.append(blind.estimate(angles))
        self.assertGreater(abs(estimates[0]-estimates[1]), 1e-5)

    def test_unknown_skewed_waveform_attains_bound_for_the_estimator(self):
        # Two disjoint uniform intervals, with weights giving mean 0.
        blocks = [(1/3, -.4), (2/3, .2)]
        width = .08
        variance = sum(weight*(center**2+width**2/3) for weight, center in blocks)
        eps, m, omega = 1e-5, 3e-5, .0001
        plan = recovery.moment_schedule(1, eps, m, variance, .48)

        def angle(t):
            # E[(t-T)₊²] integrated exactly on both pulse segments.
            effect = sum(w*(max(t-c+width, 0)**3-max(t-c-width, 0)**3)/(6*width)
                         for w, c in blocks)
            return 1.2+.04*t+.02*t**2+omega*effect+m*t**3/6

        samples = [angle(t)+sign*eps for t, sign in zip(plan.times, (-1, 1, -1, 1))]
        self.assertAlmostEqual(plan.estimate(samples)-omega, plan.error, delta=1e-14)

    def test_rejects_unsupported_moment_assumptions(self):
        for variance, width in [(-.1, .5), (.1, .2), (.4, .9), (.01, 1.5),
                                (math.nan, .7), (.3, math.inf)]:
            with self.assertRaises(ValueError):
                recovery.moment_schedule(1, 1, 3, variance, width)
        instant = recovery.moment_schedule(1, 1, 3, 0, 0)
        self.assertAlmostEqual(instant.error, 3*math.sqrt(3))

    def test_plan_first_then_read_four_angles(self):
        args = [sys.executable, "-B", probe.__file__, "--variance", "7.5e-7",
                "--duration", ".003", "--jerk", "144"]
        plan = subprocess.check_output(args, text=True, timeout=5)
        self.assertIn("0.719481", plan)
        self.assertIn("--angles", plan)
        ref = recovery.schedule(1, 1e-6, 144, .003)
        values = list(map(str, probe.readings(ref, -1, air=True)))
        output = subprocess.check_output(args+["--angles", *values], text=True, timeout=5)
        self.assertIn("away from AC", output)


class TaperedPush(unittest.TestCase):
    def test_peak_limited_design_and_continued_extremals(self):
        # h=1. A tent of half-width d and a box of half-width d/2
        # have identical peak and total fractional acceleration.
        for d in (.01, .2, .82842, .82843, 1, 2, 3, 4, 7, 60):
            plan = recovery.schedule(1, 1, 3, 2*d, "tent")
            box = recovery.schedule(1, 1, 3, d)
            self.assertLess(box.error, plan.error)
            self.assertGreaterEqual(plan.error, 1.5*d)
            u, v, s = recovery.turning_points(d, "tent")
            for x, expected in [(u, -1), (v, 1)]:
                g, dg, _ = recovery.extremal(x, d, "tent")
                self.assertAlmostEqual(g, expected, delta=1e-10)
                self.assertAlmostEqual(dg, 0, delta=1e-10)
            prev = 0
            for i in range(801):
                x = v*i/100
                g, _, curvature = recovery.extremal(x, d, "tent")
                r = 1 - max(0, 1-x/d)**2
                residual = curvature-3*s*r
                self.assertLessEqual(abs(g), 1+1e-10)
                self.assertLessEqual(abs(residual-prev), 3*v/100+1e-10)
                prev = residual
            for a, b in product((u*.9, u*1.02, u), (v*.98, v*1.1, v)):
                val = recovery.pair_bound(a, b, 1, 1, 3, 2*d, "tent")
                self.assertGreaterEqual(val, plan.error-1e-10)

    def test_tent_on_actual_equations_and_on_extreme_trace(self):
        for width, spin in product((.004, .02), (-1, 1)):
            plan = recovery.schedule(1, 1e-6, probe.FINITE_JERK, width, "tent")
            raw = probe.readings(plan, spin, air=True)
            refined = probe.readings(plan, spin, air=True, steps=32)
            self.assertAlmostEqual(plan.estimate(raw), plan.estimate(refined), delta=2e-8)
            actual = probe.actual_rate(spin, 1, True, width, "tent")
            self.assertLess(abs(plan.estimate(raw)-actual), plan.error)

            # Test an extremal with the thrust and the extra input applied
            # separately. Stop at the pulse edges to avoid stepping across a kink.
            model, disturbance = probe.witness_trial(spin, plan)
            feedback = probe.radial_push(1, width, "tent")
            for t in plan.times:
                edge = math.copysign(min(abs(t), width/2), t)
                p, v = fm.simulate_state(model, abs(edge), 28, disturbance,
                                         backward=t < 0, feedback=feedback)
                if edge != t:
                    bodies = tuple(replace(b, pos=x, vel=u) for b, x, u in zip(model.bodies, p, v))
                    p, v = fm.simulate_state(replace(model, bodies=bodies), abs(t-edge), 14,
                                             lambda dt: disturbance(edge+dt), backward=t < 0)
                exact, speed, _ = probe.witness_state(t, spin, plan)
                self.assertLess(max(map(math.dist, p, exact)), 2e-11)
                self.assertLess(max(map(math.dist, v, speed)), 2e-10)


if __name__ == "__main__":
    unittest.main()
