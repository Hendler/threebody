"""Analytic checks for the prescribed environment and the Cartesian integrator."""

import math
import unittest

import forced_motion as fm


BODY = dict(mass=1, pos=[0, 0, 0], vel=[0, 0, 0], charge=0)


class ForcedMotion(unittest.TestCase):
    def test_wind_at_fixed_height_and_step_halving(self):
        body = dict(BODY, drag=2, pos=[2, 1, 3], vel=[-1, 0.5, 0])
        env = dict(wind=[1, -0.5, 0], shear=0.5)
        model = fm.parse(dict(bodies=[body], environment=env))
        # At z=3 the local wind stays (2.5, -0.5, 0) and velocity relaxes exponentially.
        t = 0.5
        exact = tuple(x + w * t + (u - w) * (1 - math.exp(-2 * t)) / 2
                      for x, u, w in zip(body["pos"], body["vel"], (2.5, -0.5, 0)))
        errors = [math.dist(fm.simulate(model, t, n)[0], exact) for n in (8, 16, 32)]
        self.assertLess(errors[-1], 1e-8)
        for coarse, fine in zip(errors, errors[1:]):
            self.assertAlmostEqual(coarse / fine, 16, delta=1)

    def test_temperature_feedback(self):
        # z'' = 8 - 4z, so the vertical motion oscillates around z=2.
        model = fm.parse(dict(bodies=[dict(BODY, lift=2)],
                              environment=dict(offset=4, gradient=[0, 0, -2])))
        x, y, z = fm.simulate(model, 1)[0]
        self.assertEqual((x, y), (0, 0))
        self.assertAlmostEqual(z, 2 - 2 * math.cos(2), delta=1e-8)

    def test_prescribed_fields_use_supplied_frame(self):
        body = dict(BODY, pos=[1, 2, 3], vel=[1, -1, 2], drag=2, lift=3, bias=[2, 1, 4])
        env = dict(wind=[1, 2, 4], shear=-1, gradient=[3, -1, 2], offset=-2)
        model = fm.parse(dict(bodies=[body], environment=env, barycentric=True))
        b = model.bodies[0]
        # The local wind is (-2,2,4) and the local anomaly is 5.
        self.assertEqual(fm.accelerations(model, [b.pos], [b.vel]), ((-4, 7, 23),))

    def test_mutual_gravity_and_external_momentum_change(self):
        bodies = [dict(BODY, mass=2, bias=[1, 2, 3]), dict(BODY, mass=3, pos=[2, 0, 0])]
        model = fm.parse(dict(bodies=bodies))
        a, b = fm.accelerations(model, [p.pos for p in model.bodies], [fm.ZERO] * 2)
        self.assertEqual(a, (1.75, 2, 3))
        self.assertEqual(b, (-0.5, 0, 0))
        # The total force is the prescribed bias times the mass of the first body.
        self.assertEqual(tuple(2 * x + 3 * y for x, y in zip(a, b)), (2, 4, 6))
        p, q = fm.simulate(model, 0.2)
        for x, y, initial, force in zip(p, q, (6, 0, 0), (2, 4, 6)):
            self.assertAlmostEqual(2 * x + 3 * y, initial + force * 0.2**2 / 2)

    def test_time_dependent_disturbance(self):
        model = fm.parse(dict(bodies=[BODY]))
        self.assertEqual(fm.simulate(model, 1), (fm.ZERO,))
        final = fm.simulate(model, 1, steps=2, disturbance=lambda t: [(6 * t, -2, 0)])
        self.assertEqual(final, ((1, -1, 0),))

    def test_common_acceleration_cancels_in_gravity_only_distances(self):
        # A spatially uniform acceleration translates all three paths by
        # the same amount. It cannot conceal a difference in side lengths.
        model = fm.parse(dict(bodies=[dict(BODY, pos=p) for p in
                                     ([0, 0, 0], [2, 0, 0], [0, 3, 0])]))
        t = 0.25
        free = fm.simulate(model, t, steps=16)
        driven = fm.simulate(model, t, steps=16, disturbance=lambda s: [(6*s, 0, 0)] * 3)
        for p, q in zip(free, driven):
            self.assertLess(math.dist((p[0] + t**3, p[1], p[2]), q), 1e-13)
            self.assertAlmostEqual(math.dist(p, free[0]), math.dist(q, driven[0]), places=13)

    def test_bad_inputs(self):
        for data in (None, {}, dict(bodies=[]), dict(bodies=[BODY, BODY]),
                     dict(bodies=[BODY], wind=[1, 2, 3]),
                     dict(bodies=[dict(BODY, lift_force=5)]),
                     dict(bodies=[BODY], environment=dict(temperature=20)),
                     dict(bodies=[BODY], environment=dict(wind=[1, 2])),
                     dict(bodies=[BODY], environment=dict(shear=math.inf))):
            with self.subTest(data=data), self.assertRaises(ValueError):
                fm.parse(data)
        for field, value in (("mass", 0), ("mass", True), ("charge", 1), ("drag", -1),
                             ("lift", math.nan), ("pos", [0]), ("bias", [1, "2", 3])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                fm.parse(dict(bodies=[{**BODY, field: value}]))
        model = fm.parse(dict(bodies=[BODY]))
        for horizon, steps in ((-1, 1), (math.inf, 1), (1, 0), (1, 1.5)):
            with self.assertRaises(ValueError):
                fm.simulate(model, horizon, steps)
        for bad in ([], [[1, 2]], [[0, 0, math.nan]]):
            with self.assertRaises(ValueError):
                fm.simulate(model, 1, disturbance=lambda t: bad)
