"""Range-only tests of the pulse, estimator, error bound and sharp examples."""

from dataclasses import replace
from itertools import product
import math
import subprocess
import sys
import unittest

import forced_motion as fm
import perfect_spin
import spin_probe as probe
from angle_recovery import pair_bound, turning_points


def angular_acceleration(model):
    """Independent planar check using arg'' = Im(r''/r − (r'/r)²)."""
    p = tuple(b.pos for b in model.bodies)
    v = tuple(b.vel for b in model.bodies)
    acc = fm.accelerations(model, p, v)
    def ray(i):
        z, dz, ddz = (complex(rows[i][0]-rows[0][0], rows[i][2]-rows[0][2])
                      for rows in (p, v, acc))
        return (ddz/z - (dz/z)**2).imag
    return ray(2)-ray(1)


class PulseMotion(unittest.TestCase):
    def test_circular_equilateral_orbits_hide_spin(self):
        for t in [-1.1, 0.01, 0.9]:
            for spin in (-1, 1):
                p = probe.positions(t, spin, 0, steps=120)
                for i in range(3):
                    self.assertAlmostEqual(math.dist(p[i], p[i-1]), 1, delta=1e-9)

    def test_jump_is_independent_of_gravity_drag_and_lift(self):
        for spin, kick, air in product([-1, 1], [0.25, 1, 1.5], [False, True]):
            left = angular_acceleration(probe.system(spin, 0, air))
            right = angular_acceleration(probe.system(spin, kick, air))
            self.assertAlmostEqual(right-left, 2*kick*spin, delta=2e-14)

    def test_default_intervals_distinguish_both_spins_at_every_noise_corner(self):
        plan = probe.schedule(1, 1e-6, probe.JERK)
        self.assertAlmostEqual(plan.error, 0.56652213424769)
        for air, spin in product([False, True], [-1, 1]):
            y = probe.readings(plan, spin, air)
            refined = probe.readings(plan, spin, air, steps=32)
            self.assertAlmostEqual(plan.estimate(y), plan.estimate(refined), delta=1e-8)
            for noise in product([-plan.epsilon, plan.epsilon], repeat=4):
                w = plan.estimate([v+n for v, n in zip(y, noise)])
                self.assertLessEqual(abs(w-spin), plan.error)
                self.assertGreater(w*spin, plan.error)

    def test_scheduled_times_and_real_camera_clocks(self):
        plan = probe.schedule(1, 1e-6, probe.JERK)
        self.assertAlmostEqual(plan.far/plan.near, 2+math.sqrt(3))
        coarser = probe.schedule(1, 8e-6, probe.JERK)
        self.assertAlmostEqual(coarser.near, 2*plan.near)
        self.assertAlmostEqual(coarser.error, 2*plan.error)
        for rate in [40, 60, 240, 500, 1250]:
            grid = probe.fixed_rate(1, 1e-6, probe.JERK, rate)
            self.assertLessEqual(grid.far, probe.WINDOW)
            for t in grid.times:
                self.assertAlmostEqual(t*rate, round(t*rate))
            self.assertGreaterEqual(grid.error, plan.error)
            estimate = grid.estimate(probe.readings(grid, 1))
            self.assertEqual(estimate > grid.error, rate >= 240)

    def test_all_signed_errors_for_a_quadratic_angle(self):
        plan = probe.schedule(-0.7, 1e-5, 200)
        slope, w = 0.43, 1.2
        base = [1.25 + slope*t + (1.3 + (plan.kick*w if t > 0 else 0))*t*t
                for t in plan.times]
        self.assertAlmostEqual(plan.estimate(base), w, delta=2e-10)
        # Opposite signs chosen against the estimator weights.
        noisy = [v + s*plan.epsilon for v, s in zip(base, [-1, 1, -1, 1])]
        self.assertAlmostEqual(plan.estimate(noisy), w-plan.error/3, delta=2e-10)

    def test_ill_posed_parameters_and_cli(self):
        for args in [(0, 1e-6, 100), (1, 0, 100), (1, 2, 100), (1, 1e-6, -1),
                     (math.inf, 1e-6, 10), (math.nan, 0.5, 10)]:
            with self.assertRaises(ValueError):
                probe.schedule(*args)
        with self.assertRaises(ValueError):
            probe.fixed_rate(1, 1e-6, probe.JERK, 10)
        with self.assertRaises(ValueError):
            probe.readings(probe.schedule(1, 1e-2, probe.JERK), 1)
        result = subprocess.run([sys.executable, "-B", probe.__file__, "--angles", "1", "1", "1", "1"],
                                capture_output=True, text=True, timeout=5, check=True)
        self.assertIn("sign unresolved", result.stdout)


class WorstCase(unittest.TestCase):
    def test_even_perfect_ranges_can_hide_a_finite_pulse(self):
        for t in (-.75, -perfect_spin.HALF, 0, perfect_spin.HALF, .375, .75):
            sides = []
            for spin in (-1, 1):
                pos, vel = perfect_spin.integrate(t, spin)
                expected, speeds = perfect_spin.exact(t, spin)
                self.assertLess(max(map(math.dist, pos, expected)), 2e-10)
                self.assertLess(max(map(math.dist, vel, speeds)), 4e-10)
                self.assertAlmostEqual(probe.angle(pos), math.pi/2, delta=2e-10)
                x, _, z = pos[1]
                u, _, w = vel[1]
                self.assertAlmostEqual((x*w-z*u)/(x*x+z*z), spin*perfect_spin.SPEED, delta=4e-10)
                sides.append(perfect_spin.sides(pos))
            self.assertLess(math.dist(*sides), 3e-11)
        self.assertGreater(sides[0][0], 1.7)

    def test_saturation_for_instant_short_boundary_and_long_pulses(self):
        # Normalize h to one with ε=1, M=3. The two extreme readings
        # saturate the upper bound at each pair of calculated offsets.
        for d in (0, 0.001, 0.5, 0.99999, 1, 1.00001, 1.2, 2.8, 4, 10, 100):
            a, b, s = turning_points(d)
            self.assertLess(a, b)
            self.assertAlmostEqual(pair_bound(a,b,1,1,3,2*d), 3*s, places=10)
            self.assertLessEqual(b-s, 1+1e-10)
            for x, target in ((a,-1), (b,1)):
                g, dg, _ = probe.extremal(x,d)
                self.assertAlmostEqual(g, target)
                self.assertAlmostEqual(dg, 0)
            for i in range(301):
                x = b*i/120
                g, dg, ddg = probe.extremal(x,d)
                self.assertLessEqual(abs(g), 1+1e-11)
                if i <= 120:
                    ramp = min(x/d, 1) if d else 1
                    self.assertAlmostEqual(ddg, 3*(s*ramp-x), places=9)
            # A numeric challenge to local and global optimality.
            for p, q in product((0.3, 0.95, 1, 1.04, 2.5), repeat=2):
                if a*p < b*q:
                    self.assertGreaterEqual(pair_bound(a*p,b*q,1,1,3,2*d), 3*s-1e-9)

    def test_finite_pulse_works_with_gravity_and_air(self):
        for duration, air, spin in product([.004,.020], [False, True], [1,-1]):
            plan = probe.schedule(1, 1e-6, probe.FINITE_JERK, duration)
            true = probe.actual_rate(spin, 1, air, duration)
            samples = probe.readings(plan, spin, air)
            estimated = plan.estimate(samples)
            refined = plan.estimate(probe.readings(plan, spin, air, steps=32))
            self.assertAlmostEqual(estimated, refined, delta=3e-8)
            self.assertLess(abs(estimated-true), plan.error)
            self.assertEqual(abs(estimated) > plan.error, duration == .004)
            self.assertEqual(plan.near < duration/2, duration == .020)
            for signs in product([-1, 1], repeat=4):
                noisy = [x+y*plan.epsilon for x,y in zip(samples,signs)]
                self.assertLessEqual(abs(plan.estimate(noisy)-true), plan.error)

    def test_finite_pulse_reintegration_of_the_two_hidden_spins(self):
        for duration, spin in product([.004,.020], [1,-1]):
            plan = probe.schedule(1, 1e-6, probe.FINITE_JERK, duration)
            model, forcing = probe.witness_trial(spin, plan)
            for start in (-duration/2, duration/2):
                self.assertLess(max(map(math.dist, forcing(start-1e-10), forcing(start+1e-10))), 2e-6)
            for time in plan.times:
                # Split at the edge of the pulse to avoid integrating a
                # discontinuity as though it were a smooth acceleration.
                t = min(abs(time), duration/2)
                feedback = probe.radial_push(plan.kick, duration)
                p, v = fm.simulate_state(model, t, 12, forcing, backward=time < 0, feedback=feedback)
                if abs(time) > t:
                    new = tuple(replace(b, pos=x, vel=u) for b, x, u in zip(model.bodies, p, v))
                    shifted = replace(model, bodies=new)
                    p, v = fm.simulate_state(shifted, abs(time)-t, 12,
                                            lambda dt: forcing(math.copysign(t, time)+dt),
                                            backward=time < 0)
                true_p, true_v, _ = probe.witness_state(time, spin, plan)
                self.assertLess(max(map(math.dist, p, true_p)), 3e-12)
                self.assertLess(max(map(math.dist, v, true_v)), 3e-11)
                self.assertAlmostEqual(abs(probe.angle(p)-math.pi/2), plan.epsilon, delta=3e-12)

    def test_extremal_cubic_and_reflected_tail_obey_the_cap(self):
        r = math.sqrt(3)
        for x, value in [(0, 0), (r-1, -1), (r+1, 1), (r+3, -1), (r+5, 1)]:
            g, dg, _ = probe.extremal(x)
            self.assertAlmostEqual(g, value)
            if x != 0:
                self.assertAlmostEqual(dg, 0)
        for i in range(-900, 901):
            x = i/40
            g, _, dd = probe.extremal(x)
            self.assertLessEqual(abs(g), 1 + 1e-14)
            if i != -1:
                next_dd = probe.extremal(x + 1/40)[2]
                self.assertLessEqual(abs(dd-next_dd), 3/40 + 1e-12)

    def test_two_possible_worlds_give_the_same_angle_record(self):
        plan = probe.schedule(1, 1e-6, probe.JERK)
        for spin in [-1, 1]:
            model, forcing = probe.witness_trial(spin, plan)
            self.assertAlmostEqual(model.bodies[1].vel[2], spin*plan.error)
            for side in [-1, 1]:
                at_zero = forcing(0)
                nearby = forcing(side*1e-10)
                self.assertLess(max(map(math.dist, at_zero, nearby)), 1e-7)
            for i in range(-150, 151):
                t = i * plan.far/10
                p = probe.witness_state(t, spin, plan)[0]
                self.assertLessEqual(abs(probe.angle(p)-math.pi/2), plan.epsilon + 2e-15)
            for t in plan.times:
                model, forcing = probe.witness_trial(spin, plan, backward=t < 0)
                p, v = fm.simulate_state(model, abs(t), 12, forcing, backward=t < 0)
                truth_p, truth_v, _ = probe.witness_state(t, spin, plan)
                self.assertLess(max(map(math.dist, p, truth_p)), 2e-12)
                self.assertLess(max(map(math.dist, v, truth_v)), 2e-12)
                self.assertAlmostEqual(abs(probe.angle(p)-math.pi/2), plan.epsilon, delta=2e-13)
        self.assertEqual(plan.estimate([math.pi/2]*4), 0)


if __name__ == "__main__":
    unittest.main()
