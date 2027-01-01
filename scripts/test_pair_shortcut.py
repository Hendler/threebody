"""The scalar event predictor has an explicit uncertainty interval."""

from fractions import Fraction as F
import unittest
from unittest.mock import patch

import lineup_shortcut as model


class Shortcut(unittest.TestCase):
    def test_certificate_and_claimed_accuracy(self):
        for shift, left, right in model.verify():
            self.assertTrue(model._inside(shift, -model.RADIUS, model.RADIUS))
            self.assertLess(right.hi, left.lo)
        # The worst relative root uncertainty occurs at the minimum miss.
        for tau, limit in [(model.TOLERANCE, F(1, 10**8)), (model.WIDE_TOLERANCE, F(1, 1000))]:
            e = model.RADIUS/model.MIN_MISS
            lo = (1-tau)*(1-e)**2
            hi = (1+tau)*(1+e)**2
            self.assertLess(1/lo-1, limit)
            self.assertLess(1-1/hi, limit)

    def test_wider_domain_and_changed_precision(self):
        for x in (model.LEFT, model.RIGHT, model.INNER_LEFT-model.RADIUS,
                  model.INNER_RIGHT+model.RADIUS):
            result = model.predict(x)
            self.assertEqual(result.middle, "B" if x < model.X else "A")
            self.assertLess(1-result.gap/result.upper, F(1, 1000))
            self.assertLess(result.gap/result.lower-1, F(1, 1000))
            self.assertGreater(result.gap/result.lower-1, F(1, 10**8))
        for x in (model.INNER_LEFT, model.INNER_RIGHT):
            result = model.predict(x)
            self.assertLess(1-result.gap/result.upper, F(1, 10**8))
            self.assertLess(result.gap/result.lower-1, F(1, 10**8))

    def test_exact_queries_have_no_dynamics(self):
        with patch.object(model.cert, "enclosure", side_effect=AssertionError), \
             patch.object(model.orbit, "first", side_effect=AssertionError):
            for sign, middle, coefficient in [(-1, "B", model.CB), (1, "A", model.CA)]:
                offset = model.X + sign*model.MIN_MISS
                result = model.predict(offset)
                self.assertEqual(result.middle, middle)
                self.assertEqual(result.gap, coefficient*model.MIN_MISS**2)
                self.assertLess(result.lower, result.gap)
                self.assertLess(result.gap, result.upper)
                self.assertEqual(model.predict(2*offset-model.X).gap, 4*result.gap)
            x = float(model.X+F(1, 10**12))
            self.assertEqual(model.predict(x), model.predict(F.from_float(x)))

    def test_limits_and_unresolved_core(self):
        for x in (model.CENTER, model.X-model.RADIUS, model.X+model.RADIUS):
            result = model.predict(x)
            self.assertIsNone(result.middle)
            self.assertIsNone(result.gap)
            self.assertEqual(result.lower, 0)
            self.assertGreater(result.upper, 0)
            with self.assertRaises(ValueError):
                model.error_floor(0, result)
        self.assertEqual(model.predict(model.cert.BRACKET[0]).middle, "B")
        self.assertEqual(model.predict(model.cert.BRACKET[1]).middle, "A")
        for x in (model.LEFT-model.RADIUS, model.RIGHT+model.RADIUS):
            with self.assertRaises(ValueError):
                model.predict(x)

    def test_error_floor(self):
        result = model.Prediction("A", F(3), F(2), F(4))
        self.assertEqual(model.error_floor(1, result), F(1, 2))
        self.assertEqual(model.error_floor(3, result), 0)
        self.assertEqual(model.error_floor(5, result), F(1, 4))

    def test_rejects_bad_interval_step(self):
        initial = model.cert.start(model.cert.ZERO)
        initial[0] = model.cert.ZERO
        with patch.object(model.cert, "enclosure", return_value=(initial, initial)):
            with self.assertRaisesRegex(ArithmeticError, "earlier lineup"):
                model.verify()


if __name__ == "__main__":
    unittest.main()
