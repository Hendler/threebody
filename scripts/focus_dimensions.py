"""Reproduce the high-dimensional comparisons in docs/focus.md, without sampling.

The strict finite-margin bounds use rational arithmetic. Simpson's rule
only supplies the illustrative n=5 tail ratios as the margin tends to one.
"""

from fractions import Fraction as F
from math import fsum, sqrt


def finite_margin_bounds():
    """Check the constants for k/nu = 10, d = 10^4 n^2, and return lower bounds."""
    def require(condition):
        if not condition:
            raise ArithmeticError("failed finite-margin comparison")

    # 1 + sqrt(1.01) < 2.005
    scale = F(401, 200)
    require((scale - 1)**2 > F(101, 100))
    # Transfer singular values in units of q, before shifting by their mean.
    spectrum = (17, 5, 5, 5, 5, 0, 0, 0, 0, 0)
    mean = F(sum(spectrum), 10)
    variance = sum((x - mean)**2 for x in spectrum) / 10
    require(mean == F(37, 10) and variance == F(2521, 100))
    require(1 + 289 * 100 / variance < 240 * 5)
    require(variance * scale**2 < F(1007, 100)**2)

    # t has density 3(1-t^2)/2. Use sqrt(25 + 264 t^2) >= intercept + slope*t.
    def moment(j):
        return F(3, (j + 1) * (j + 3))

    intercept, slope = F(15, 8), F(15)
    require(intercept**2 / 25 + slope**2 / 264 < 1)
    integral = sum(a * (intercept * moment(j) + slope * moment(j + 1))
                   for j, a in [(0, 25**2), (2, 2*25*264), (4, 264**2)])
    require(integral == F(1553001, 14))
    five = integral / F(1007, 100)**5
    require(five > F(107, 100))

    # n >= 6. The base n/(sqrt(2n-1)*scale) increases, and r_max/n decreases.
    require(F(1, 6) + F(400*6, 11) < 240)
    large = F(106, 100)
    for n, base in [(6, F(9, 10)), (7, F(19, 20)), (8, F(1))]:
        require(n**2 > (2*n - 1) * (scale * base)**2)
        require(2 * base**n > large)

    factor = 1 - F(240, 10000)
    require(factor * min(five, large) > F(103, 100))
    return factor * five, factor * large


def tail_five(noise_ratio, panels=128):
    """Tail probability ratio for n=5 and noise_ratio = nu/k, including zero limit."""
    variance = 25.21
    noise = variance * noise_ratio**2

    def integrand(t):
        return 1.5 * (1 - t*t) * (25 + noise + 264*t*t)**2.5

    average = fsum(integrand(i / panels) + 4*integrand((i + .5) / panels)
                   + integrand((i + 1) / panels) for i in range(panels)) / (6*panels)
    return average / (sqrt(variance) + sqrt(variance + noise))**5


def rank_one_limit(n):
    """Take the high-budget limit of the rank-one transfer's tail ratio."""
    return 2 * (n / (2 * sqrt(2*n - 1)))**n


if __name__ == "__main__":
    five, large = finite_margin_bounds()
    print("Exact lower bounds on probability ratios at k/nu=10, d=10000 n^2")
    print(f"n=5   > {five}")
    print(f"n>=6  > {large}")
    print("Tail ratios as margin approaches one (approximate)")
    print(f"n=5, k/nu=10        {tail_five(.1):.5f}")
    print("High-budget limit of the tail ratios")
    print(f"n=5                 {tail_five(0):.5f}")
    for dimension in (6, 7, 8):
        print(f"n={dimension}                 {rank_one_limit(dimension):.5f}")
