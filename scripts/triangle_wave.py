"""A three-body Schrödinger experiment with a computable error bound.

The two real waves are triples of nonnegative powers in the perimetric
coordinates x,y,z times exp(-decay*(x+y+z)).  The exact checks here use
integers and Fractions.  Floating point enters the display and playback.
See docs/triangle-wave.md for the measure, residual and error argument.
"""

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import permutations
import json
import math
from math import factorial as fac
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
STATES = ROOT / "examples/triangle-wave.json"
ZERO = (0, 0, 0)
CYCLES = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


class Poly(dict):
    """Sparse exact polynomial keyed by (power of x, power of y, power of z)."""

    def __add__(self, other):
        out = Poly(self)
        for key, value in other.items():
            out[key] = out.get(key, 0) + value
            if not out[key]:
                del out[key]
        return out

    def __sub__(self, other):
        return self + other * -1

    def __mul__(self, other):
        if not isinstance(other, Poly):
            return Poly({k: v*other for k, v in self.items()}) if other else Poly()
        out = Poly()
        for (i, j, k), v in self.items():
            for (a, b, c), w in other.items():
                key = i+a, j+b, k+c
                out[key] = out.get(key, 0) + v*w
        return Poly({k: v for k, v in out.items() if v})

    def diff(self, i):
        result = Poly()
        for key, value in self.items():
            if key[i]:
                exp = list(key)
                exp[i] -= 1
                result[tuple(exp)] = key[i]*value
        return result

    def at(self, x, y, z):
        return sum(v*x**i*y**j*z**k for (i, j, k), v in self.items())


X, Y, Z = VAR = tuple(Poly({tuple(int(i == j) for j in range(3)): 1}) for i in range(3))
S = X+Y+Z
A, B, C = SIDE = Y+Z, Z+X, X+Y
WEIGHT = A*B*C


def basis(key, odd):
    """Symmetrize over A,B,C or antisymmetrize under A <-> B."""
    i, j, k = key
    if odd:
        if not i < j:
            raise ValueError("odd seed must have i < j")
        return Poly({key: 1, (j, i, k): -1})
    if not i <= j <= k:
        raise ValueError("symmetric seed must have i <= j <= k")
    return Poly({t: 1 for t in set(permutations(key))})


@dataclass(frozen=True)
class Mode:
    decay: F
    energy: F
    poly: Poly


def load(path=STATES):
    data = json.loads(Path(path).read_text())
    modes = []
    for name in ("even", "odd"):
        block = data[name]
        poly = Poly()
        for i, j, k, coeff in block["terms"]:
            if min(i, j, k) < 0 or not all(type(t) is int for t in (i, j, k, coeff)):
                raise ValueError("expected nonnegative powers and integer coefficients")
            poly += basis((i, j, k), name == "odd") * coeff
        mode = Mode(F(block["decay"]), F(block["energy"]), poly)
        if mode.decay <= 0 or not poly:
            raise ValueError("expected a nonzero decaying wave")
        modes.append(mode)
    return tuple(modes)


def residual(mode):
    """abc times (H-E) wave, with its common exponential factored out."""
    p = mode.poly

    def d(f, i):
        # d/da = (-d/dx + d/dy + d/dz)/2. The exponential adds -decay/2.
        return (sum((f.diff(j)*(-1 if i == j else 1) for j in range(3)), Poly())
                - f*mode.decay) * F(1, 2)

    first = [d(p, i) for i in range(3)]
    out = WEIGHT * p * -mode.energy
    for i, j, k in CYCLES:
        out -= WEIGHT*d(first[i], i)
        out -= SIDE[j]*SIDE[k]*(first[i]*2 + p)
        # abc cos(angle i) = a_i (a_j a_k - 2 x_j x_k).
        cosine = SIDE[i]*(SIDE[j]*SIDE[k] - VAR[j]*VAR[k]*2)
        out -= cosine*d(first[j], k)
    return out


def moment(key):
    i, j, k = key
    return fac(i)*fac(j)*fac(k)


@cache
def half_moment(key):
    """At unit decay, integrate over y>x (C nearer A) by y=x+w."""
    i, j, k = key
    return sum(F(math.comb(j, h)*fac(i+j-h)*fac(h)*fac(k), 2**(i+j-h+1))
               for h in range(j+1))


def integral(poly, decay, half=False):
    """Integral of poly * exp(-decay*s) on the octant or on y>x."""
    coeff = half_moment if half else moment
    return sum(value*coeff(key)/F(decay)**(sum(key)+3) for key, value in poly.items())


@cache
def _double_pole(i, j, k):
    """Rational part of the unit-simplex integral X^i Y^j Z^k/((1-X)(1-Y)).
    Its omitted part is (-1)^k times zeta(2).
    """
    if i:
        return _double_pole(i-1, j, k) - F(fac(i-1)*fac(j)*fac(k), (i+k)*fac(i+j+k))
    if j:
        return _double_pole(j, i, k)
    if k:
        return F(2, k*k) - _double_pole(0, 0, k-1)
    return F(0)


def zeta_bounds(terms):
    # 2 sum H_n/(n 2^n), with H_n/n <= 1.
    h = lower = F(0)
    for n in range(1, terms+1):
        h += F(1, n)
        lower += h * F(2, n * 2**n)
    return lower, lower + F(2, 2**terms)


ZETA = zeta_bounds(96)


@cache
def inverse_moment(key):
    """Unit-decay integral of a monomial / abc as constant + coefficient*zeta(2)."""
    i, j, k = key
    if not i+j+k:
        raise ValueError("the constant inverse moment diverges at the origin")
    scale = F(fac(i+j+k-1), 2)
    return (scale*(_double_pole(i, j, k)+_double_pole(j, k, i)+_double_pole(k, i, j)),
            scale*((-1)**i+(-1)**j+(-1)**k))


def inverse_integral(poly, decay):
    """Enclose the integral of poly/abc * exp(-decay*s) with rational endpoints."""
    const = coeff = F(0)
    for key, value in poly.items():
        a, b = inverse_moment(tuple(sorted(key)))
        weight = value / F(decay)**sum(key)
        const += a*weight
        coeff += b*weight
    return tuple(sorted(const+coeff*z for z in ZETA))


# Published constants.  The comparisons in certify use squares of quantities
# known to be positive, so no approximate square root enters the certificate.
OMEGA = F(619, 1000)
AMP = F(1364, 10_000)
RESIDUAL = F(46, 100_000)
ROUNDING = F(1, 100_000)
HORIZON = F(51, 5)


@dataclass(frozen=True)
class Certificate:
    norms: tuple
    variances: tuple
    amplitude_squared: F

    @property
    def amplitude(self):
        return math.sqrt(self.amplitude_squared)

    @property
    def rate(self):
        return math.sqrt(sum(self.variances)/2)


def certify(modes):
    u, v = modes
    if v.energy-u.energy != OMEGA:
        raise ValueError("reference energy gap changed")
    norms, variances = [], []
    for mode in modes:
        p = mode.poly
        expected = -1 if mode is v else 1
        if any(p.get((j, i, k)) != expected*val for (i, j, k), val in p.items()):
            raise ValueError("wrong exchange parity")
        n = integral(WEIGHT*p*p, 2*mode.decay)
        r = residual(mode)
        lo, hi = inverse_integral(r*r, 2*mode.decay)
        if n <= 0 or not 0 <= lo <= hi:
            raise ValueError("invalid norm or squared residual")
        norms.append(n)
        variances.append(hi/n)
    cross = integral(WEIGHT*u.poly*v.poly, u.decay+v.decay, half=True)
    amp2 = cross**2/(norms[0]*norms[1])
    if cross <= 0 or not (AMP-ROUNDING)**2 < amp2 < AMP**2:
        raise ValueError("half-domain overlap lies outside the published range")
    if sum(variances) >= 2*RESIDUAL**2 or ROUNDING+HORIZON*RESIDUAL >= F(1,200):
        raise ValueError("the error budget is exceeded")
    return Certificate(tuple(norms), tuple(variances), amp2)


def _shape_terms(poly, rate, degree):
    """Integrate s analytically for X=x/s, Y=y/s, Z=z/s.

    Homogenize using X+Y+Z=1 to keep the browser evaluation small. The
    common (1-X)(1-Y)(1-Z) Jacobian factor stays outside this polynomial.
    """
    groups = [Poly() for _ in range(degree+1)]
    for key, value in poly.items():
        groups[sum(key)][key] = value
    result = Poly()
    for n, group in enumerate(groups):
        result = result*S + group*(fac(n+5)/rate**(n+6))
    return result


def shape_map(modes, check):
    """Return the two polynomials in the probability density on the shape map."""
    u, v = modes
    m, n = check.norms
    degree = 2*max(sum(k) for mode in modes for k in mode.poly)
    base = (_shape_terms(u.poly*u.poly, 2*u.decay, degree) * (1/(2*m)) +
            _shape_terms(v.poly*v.poly, 2*v.decay, degree) * (1/(2*n)))
    signal = _shape_terms(u.poly*v.poly, u.decay+v.decay, degree)
    # Both sums must integrate correctly on the simplex. Check before rounding.
    weight = Poly({ZERO: 1})
    for var in VAR:
        weight *= Poly({ZERO: 1}) - var
    for table, whole, left in [(base, F(1), F(1, 2)), (signal, F(0), None)]:
        total = part = F(0)
        for key, value in (table*weight).items():
            scale = value/fac(sum(key)+2)
            total += scale * moment(key)
            part += scale * half_moment(key)
        if total != whole or (left is not None and part != left):
            raise ValueError("shape map fails normalization or symmetry")
        if left is None and (part <= 0 or part**2/(m*n) != check.amplitude_squared):
            raise ValueError("map does not match the independently integrated event")
    # Within each degree, ascending X power and then ascending Y power.
    pairs = [[float(base.get((i, j, degree-i-j), 0)),
              float(signal.get((i, j, degree-i-j), 0))/math.sqrt(m*n)]
             for i in range(degree+1) for j in range(degree-i+1)]
    return dict(degree=degree, pairs=pairs)


def configuration():
    modes = load()
    check = certify(modes)
    return dict(omega=float(OMEGA), amplitude=check.amplitude, rate=float(RESIDUAL),
                horizon=float(HORIZON), shape=shape_map(modes, check))


def predict(t, phase, check):
    """P(AC < BC) for phase +i, -i or their 50/50 mixture, and error radius."""
    if phase not in (-1, 0, 1) or not math.isfinite(t) or not 0 <= t <= float(HORIZON):
        raise ValueError("choose a phase in -1, 0, 1 and a time in [0, 10.2]")
    p = .5 + phase*check.amplitude*math.sin(float(OMEGA)*t)
    return p, float(RESIDUAL)*t if phase else 0.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time", type=float, help="show one time from 0 to 10.2")
    parser.add_argument("--csv", action="store_true", help="write both phases and the error radius")
    args = parser.parse_args()
    check = certify(load())
    if args.time is not None and not 0 <= args.time <= float(HORIZON):
        parser.error("time must lie in [0, 10.2]")
    if args.csv:
        out = csv.writer(sys.stdout)
        out.writerow(["t", "P_AC_shorter_plus_i", "P_AC_shorter_minus_i", "P_mixture", "error_radius"])
        for i in range(511):
            t = i/50
            p, error = predict(t, 1, check)
            out.writerow([t, p, 1-p, .5, error])
        return
    print(f"Half-domain overlap {check.amplitude:.10f}. Residual norm at most {float(RESIDUAL)}.")
    print("P(AC < BC) = 0.5 ± 0.1364 sin(0.619 t) within 0.005 through t = 10.2.")
    times = [args.time] if args.time is not None else [k*math.pi/(2*float(OMEGA)) for k in range(5)]
    print("     t        +i        -i     mixture    error radius (before rounding)")
    for t in times:
        p, error = predict(t, 1, check)
        print(f"{t:7.4f}   {p:.6f}  {1-p:.6f}  0.500000    {error:.7f}")


if __name__ == "__main__":
    main()
