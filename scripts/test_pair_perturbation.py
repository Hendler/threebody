"""Independent symmetry and change-of-variable tests for weak-gravity quadrature."""
from math import atan, pi, sqrt
import unittest
from focus_perturbation import event, gauss, response, shifts


class FirstVariationTests(unittest.TestCase):
    def test_gaussian_cone_and_complement(self):
        for k in (-3, -0.1, 0, 1, 2):
            w = sqrt(1+k*k)
            self.assertAlmostEqual(event(w, k, w), 0.5+(atan(k)+k/(1+k*k))/pi)
        a, b, c = 1+2j, 0.2-0.3j, 0.6-0.1j
        self.assertAlmostEqual(event(a,b,c)+event(a,-b,c), 1)

    def test_legendre_moments(self):
        for n in (4, 16, 32):
            for i in range(2*n):
                self.assertAlmostEqual(sum(w*x**i for x,w in gauss(n)), 1/(i+1))

    def test_swap_and_instantaneous_limit(self):
        # Zero strength is invariant under swapping A and B.
        self.assertAlmostEqual(response(0), 0)
        self.assertLess(abs(response(1, timing=1e4)), 1e-8)

    def test_lens_derivative(self):
        h = 5e-5
        for k in (0.5, 1, 2):
            direct = (response(k,dilation=h)-response(k,dilation=-h))/(2*h)
            self.assertAlmostEqual(response(k,moment=1), direct, delta=1e-9)

    def test_refined_stationary_shifts(self):
        coarse = shifts(1, 24, 0.00025)
        fine = shifts(1, 48, 0.000125)
        for x,y,expected in zip(coarse, fine, (-.014263, -.014363, .021548, .294441)):
            self.assertAlmostEqual(x, y, delta=1e-7)
            self.assertAlmostEqual(y, expected, delta=5e-7)
