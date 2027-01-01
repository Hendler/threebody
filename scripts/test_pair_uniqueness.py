"""Regression checks for the bracket-wide variational certificate."""

from fractions import Fraction
from unittest import TestCase, main
from unittest.mock import patch

import certify_lineup as cert


class UniquenessTests(TestCase):
    def assert_contains(self, bound, value):
        self.assertLessEqual(bound.lo, cert.UNIT*value)
        self.assertGreaterEqual(bound.hi, cert.UNIT*value)

    def test_force_variation_series(self):
        # R = 1+s+x at x=0. Its x derivative agrees with its s derivative.
        r = cert.Series(lambda n, _: cert.exact(int(n <= 1)))
        dx = cert.Series(lambda n, _: cert.exact(int(n == 0)))
        force = cert.Variation(r, dx).inv_cube()
        coeff = Fraction(1)
        for n in range(14):
            self.assert_contains(force.value[n], coeff)
            coeff *= Fraction(-3-2*n, 2*(n+1))
            self.assert_contains(force.dx[n], (n+1)*coeff)

    def test_initial_acceleration_variation(self):
        # At x=0 both outer distances are 13/10. Only the imaginary part
        # of the differential acceleration has nonzero x derivative.
        state = cert.start(cert.ZERO) + [cert.ZERO]*4 + [cert.ONE] + [cert.ZERO]*4
        jet = cert.taylor(state, 2)
        self.assert_contains(jet[11][1], 0)
        expected = Fraction(9, 5)*Fraction(10, 13)**5
        self.assert_contains(jet[12][1], expected)
        self.assert_contains(jet[10][2], expected/2)
        self.assertLess(jet[12][1].hi-jet[12][1].lo, 500)

    def test_common_slab_and_separation_bounds(self):
        det, left, right = cert.certify_uniqueness()
        for box, lo, hi in [(det, -2140, -2120), (left, 456, 464), (right, 297, 302)]:
            self.assertLess(lo*cert.UNIT, 10000*box.lo)
            self.assertLessEqual(box.lo, box.hi)
            self.assertLess(10000*box.hi, hi*cert.UNIT)

    def test_reject_earlier_or_unresolved_events(self):
        positive = cert.start(cert.ZERO)
        early = positive.copy()
        early[0] = cert.ZERO
        for state, error in [(early, "earlier lineup"), (positive, "not trapped")]:
            with patch.object(cert, "enclosure", return_value=(state, state)):
                with self.assertRaisesRegex(ArithmeticError, error):
                    cert.certify_uniqueness()

    def test_reject_potentially_singular_jacobian(self):
        # Both columns could be zero in this box.
        state = cert.start(cert.ZERO) + [cert.ZERO]*9
        state[0] = cert.ZERO
        with self.assertRaisesRegex(ArithmeticError, "determinant"):
            cert.variation_bounds(state)


if __name__ == "__main__":
    main()
