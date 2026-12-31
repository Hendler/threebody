"""Compare the triangle law to direct Newtonian forces and independent RK4 paths."""

from dataclasses import replace
from itertools import permutations
import math
import unittest

import forced_motion as fm
import triangle as tr


class MovingPlane(unittest.TestCase):
    def assertClose(self, a, b, tolerance=2e-13):
        for u, v in zip(a, b, strict=True):
            self.assertLess(math.dist(u, v), tolerance)

    def test_complete_state_recovered_in_every_label_order_and_frame(self):
        base = tr.model_for(tr.presets()["tilt"])
        for order in permutations(base.bodies):
            bodies = tuple(replace(b, pos=tr.add(b.pos, (2, 4, -7)), vel=tr.add(b.vel, (3, -1, 1)))
                           for b in order)
            model = fm.Model(bodies)
            state = tr.State.from_model(model)
            x, v = state.bodies()
            self.assertClose(x, [b.pos for b in bodies])
            self.assertClose(v, [b.vel for b in bodies])
            actual = tr.acceleration(state.m, state.edges)
            expected = fm.accelerations(model, x, v)
            self.assertClose(tr.restore(state.m, actual), expected)
            self.assertAlmostEqual(state.plane().rate, tr.State.from_model(base).plane().rate)
            # The center keeps moving.
            after = state.step(.0125)
            self.assertClose((tr.center(after.m, after.bodies()[0]),),
                             (tr.add(state.origin, tr.scale(state.velocity,.0125)),))
            for a, b in zip(after.step(-.0125).bodies(), (x, v)):
                self.assertClose(a, b)

    def test_full_runs_against_independent_cartesian_rk4(self):
        for key, case in tr.presets().items():
            with self.subTest(key=key):
                model = tr.model_for(case)
                start = tr.State.from_model(model)
                reference = fm.simulate_state(model, case["duration"], 1400)
                error = []
                for count in (900, 1800):
                    for _, s in tr.simulate(start, case["duration"], count):
                        pass
                    error.append(max(math.dist(a, b) for row, ref in zip(s.bodies(), reference)
                                     for a, b in zip(row, ref)))
                    self.assertLess(math.dist(s.momentum(), start.momentum()), 1e-12)
                self.assertLess(error[-1], .0015)
                self.assertTrue(3.85 < error[0]/error[1] < 4.15, error)

    def test_positive_azimuth_and_integral_including_straight_crossings(self):
        for key in ("tilt", "pass"):
            case = tr.presets()[key]
            start = tr.State.from_model(tr.model_for(case))
            axis = start.momentum()
            axis = tr.scale(axis, 1/tr.norm(axis))
            last = None
            total = integrated = 0
            dt = case["duration"]/1800
            for t, s in tr.simulate(start, case["duration"], 1800):
                p = s.plane()
                self.assertIsNotNone(p)
                self.assertGreater(p.floor, 0)
                self.assertGreaterEqual(p.mass_floor, p.floor-1e-12)
                self.assertGreater(p.rate, p.mass_floor)
                if last:
                    # Measure actual geometric turn, modulo a half-turn.
                    angle = math.atan2(tr.dot(axis, tr.cross(last.line, p.line)), tr.dot(last.line, p.line))
                    turn = (angle+math.pi/2)%math.pi-math.pi/2
                    self.assertGreater(turn, 0)
                    total += turn
                    integrated += (last.rate+p.rate)*dt/2
                last = p
            self.assertGreater(total, math.tau)
            self.assertAlmostEqual(total, integrated, delta=1e-4)

    def test_alignment_continuation_and_flat_orbits(self):
        s = tr.State.from_model(tr.model_for(tr.presets()["pass"]))
        self.assertTrue(s.plane().lineup)
        self.assertAlmostEqual(s.plane().rate, .93)
        for dt in (-1e-5, 1e-5):
            self.assertAlmostEqual(s.step(dt).plane().rate, s.plane().rate)
            self.assertAlmostEqual(abs(tr.dot(s.step(dt).plane().line, s.plane().line)), 1)
        for key in ("ring", "eight"):
            state = tr.State.from_model(tr.model_for(tr.presets()[key]))
            self.assertIsNone(state.plane())
            self.assertIsNone(state.step(.01).plane())

    def test_flat_ring_starts_with_exact_reflection_symmetry(self):
        case = tr.presets()["ring"]
        a, b, c = case["x"]
        self.assertEqual(b[0], c[0])
        self.assertEqual(b[1], -c[1])
        self.assertEqual(tr.center(case["m"], case["x"]), tr.ZERO)
        self.assertEqual(tr.center(case["m"], case["v"]), tr.ZERO)
        self.assertAlmostEqual(math.dist(a, b), math.sqrt(3))

    def test_sharpness_for_different_mass_ratios(self):
        for masses in [(2,1,1), (1,1,1), (4,1,2), (.75,1.25,1)]:
            i = max(range(3), key=lambda i: masses[i]*(sum(masses)-masses[i]))
            j, k = tr.PAIRS[i]
            for eps in (.1, .01, .0001):
                x = [[0, 0, 0] for _ in masses]
                x[i][0] = 1
                x[j][1] = eps*masses[k]
                x[k][1] = -eps*masses[j]
                v = [[0,0,r[0]] for r in x]
                s = tr.State.from_model(tr.model_for(dict(x=x, v=v, m=masses)))
                p = s.plane()
                self.assertAlmostEqual(p.rate, 1)
                self.assertAlmostEqual(p.rate/p.mass_floor, 1+(eps*max(masses[j], masses[k]))**2)
                if masses == (2,1,1):
                    self.assertAlmostEqual(p.rate/p.floor, 1+eps**2)

    def test_bad_input_does_not_produce_a_plausible_orbit(self):
        model = tr.model_for(tr.presets()["tilt"])
        with self.assertRaises(ValueError):
            tr.State.from_model(fm.Model((replace(model.bodies[0], drag=.2), *model.bodies[1:])))
        s = tr.State.from_model(model)
        for duration, steps in ((-1, 2), (1, 0), (float("inf"), 20), (2, 1)):
            with self.assertRaises(ValueError):
                list(tr.simulate(s, duration, steps))
        with self.assertRaises(ValueError):
            tr.acceleration(s.m, (tr.ZERO, s.edges[1]))


if __name__ == "__main__":
    unittest.main()
