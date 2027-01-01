"""Check the axial period inference against measured Newtonian returns."""

from math import isclose, sqrt, tau
import unittest

import detector_period as dp
import forced_motion as fm


class PeriodDetector(unittest.TestCase):
    def test_linear_inversion_and_small_finite_kick(self):
        for q in (0., .01, .02):
            spin = tau/sqrt(1+q)
            bob = tau/sqrt(1-2*q)
            self.assertAlmostEqual(dp.infer(spin, bob), q, places=14)
            measurement = dp.measure(q, steps=256)
            self.assertAlmostEqual(measurement.spin_period, spin, delta=1e-6)
            self.assertAlmostEqual(measurement.bob_period, bob, delta=1e-6)
            self.assertAlmostEqual(measurement.estimate, q, delta=2e-7)

    def test_larger_push_introduces_bias(self):
        small = dp.measure(.01, steps=256)
        large = dp.measure(.01, speed=.01, steps=256)
        self.assertLess(abs(small.estimate-.01), 1e-7)
        self.assertGreater(abs(large.estimate-.01), 2e-4)

    def test_moving_source_differs_from_launch_and_final_strength(self):
        model = dp.launch(.01, 1e-4, moving=True)
        self.assertEqual(len(model.bodies), 4)
        self.assertEqual(model.bodies[3], fm.Body(10., (0.,0.,10.), fm.ZERO))
        acc = fm.accelerations(model, [b.pos for b in model.bodies], [b.vel for b in model.bodies])
        # The fourth mass falls. The exact horizontal force balances launch spin.
        self.assertLess(acc[3][2], 0)
        self.assertTrue(isclose(acc[0][1], -model.bodies[0].vel[0]**2/model.bodies[0].pos[1]))
        coarse, fine = [dp.measure(.01, steps=n, moving=True) for n in (256, 512)]
        self.assertAlmostEqual(coarse.estimate, fine.estimate, delta=1e-7)
        self.assertAlmostEqual(coarse.tide_at_bob, fine.tide_at_bob, delta=2e-7)
        self.assertTrue(.0126 < fine.estimate < .0127)
        self.assertTrue(.0227 < fine.tide_at_bob < .0228)

    def test_missing_returns_and_bad_inputs(self):
        for arg in (float("inf"), float("nan"), 0, -1):
            with self.assertRaises(ValueError):
                dp.infer(tau, arg)
            with self.assertRaises(ValueError):
                dp.measure(.01, speed=arg)
        with self.assertRaisesRegex(ValueError, "no complete pair"):
            dp.measure(.1, steps=128)
        with self.assertRaises(ValueError):
            dp.measure(0, moving=True)
        with self.assertRaises(ValueError):
            dp.measure(.01, steps=1)
