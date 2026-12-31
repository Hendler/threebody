"""The first change of a cloud of three-body shapes, and an exact spring example.

Use a symmetric 6 by 6 matrix on the two Jacobi vectors. Its 21 independent
entries affect the initial shape distribution through just two numbers.
See docs/shape-response.md for the hypotheses.
"""

import argparse
import math


def shape(x, y):
    """Unit disk. x = (A-B)/sqrt(2), y = (2C-A-B)/sqrt(6)."""
    xx, yy = math.hypot(*x)**2, math.hypot(*y)**2
    if not xx+yy:
        raise ValueError("a triple collision has no shape")
    xy = math.fsum(a*b for a, b in zip(x, y, strict=True))
    return 2*xy/(xx+yy), (yy-xx)/(xx+yy)


def project(matrix):
    """Two coefficients giving the complete first response to a quadratic phase."""
    if len(matrix) != 6 or any(len(row) != 6 for row in matrix):
        raise ValueError("expected a 6 by 6 matrix")
    if not all(math.isfinite(a) and a == matrix[j][i]
               for i, row in enumerate(matrix) for j, a in enumerate(row)):
        raise ValueError("expected a finite real symmetric matrix")

    def trace(i, j):
        return sum(matrix[i+k][j+k] for k in range(3))

    return trace(0, 3)/3, (trace(3, 3)-trace(0, 0))/6


def optimal(h, weighted_center=(0., 0.)):
    """Minimum mean squared speed at fixed response.

    weighted_center is the initial mean shape weighted by squared Jacobi radius.
    """
    u, v = h
    x, y = weighted_center
    if not math.hypot(x, y) < 1:
        raise ValueError("expected a mean strictly inside the disk")
    a = -u*x-v*y
    block = ((a-v, u), (u, a+v))
    return tuple(tuple(block[i//3][j//3] if i % 3 == j % 3 else 0.
                       for j in range(6)) for i in range(6))


def velocity(d, h):
    """Conditional mean change in shape velocity at the instant of the push."""
    x, y = d
    u, v = h
    dot = x*u+y*v
    return 2*(u-dot*x), 2*(v-dot*y)


def spring(t, h, spread):
    """An exact Gaussian example with spring frequency 1 and no dilation.

    Each Jacobi position component has variance 1/2. The quantum example has
    spread=1, equal to the classical case with matching momentum variance.
    """
    u, v = h
    if not spread > 0 or not all(map(math.isfinite, (t, u, v, spread))):
        raise ValueError("expected a positive spread and finite inputs")
    c, s = math.cos(t), math.sin(t)
    scale = 2*c*s/(c*c+(u*u+v*v+spread*spread)*s*s)
    return u*scale, v*scale


def density(d, b):
    """Shape probability density per unit disk area."""
    x, y = d
    u, v = b
    if not math.hypot(u, v) < 1:
        raise ValueError("covariance must be nonsingular")
    return (1-u*u-v*v)**1.5 / (math.pi*(1-x*u-y*v)**3) if math.hypot(x, y) <= 1 else 0.


def nearer_a(b):
    """Fraction of a Gaussian cloud with AC shorter than BC."""
    x, y = b
    if not math.hypot(x, y) < 1:
        raise ValueError("covariance must be nonsingular")
    r = x/math.sqrt(1-y*y)
    return .5+(math.asin(r)+r*math.sqrt(max(0., 1-r*r)))/math.pi


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--push", nargs=2, type=float, default=(1., 0.), metavar=("U", "V"))
    parser.add_argument("--time", type=float, default=.5, help="time in oscillator units")
    args = parser.parse_args()
    h = args.push
    if not all(map(math.isfinite, (*h, args.time))) or math.hypot(*h) > 1000:
        parser.error("use finite inputs and a push of length at most 1000")
    print(f"Uniform shape disk. Initial rate of P(AC < BC) = {4*h[0]/math.pi:.8f} per unit time.")
    print(f"Equal pair springs at t = {args.time:g}.")
    for label, spread in (("Classical, narrower spread", .5), ("Quantum or matched classical", 1.)):
        b = spring(args.time, h, spread)
        print(f"{label:30s} {nearer_a(b):.6%}")


if __name__ == "__main__":
    main()
