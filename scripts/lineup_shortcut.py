"""A certified scalar predictor for the first-lineup bracket.

Run with no arguments for a comparison, or --verify for the one-time
interval calculation. See docs/lineup-shortcut.md for the proof.
"""

import argparse
from fractions import Fraction
from time import perf_counter
from typing import NamedTuple

import certify_lineup as cert
import first_lineup as orbit

CENTER = "0.033548790582565716142809415"
CLOCK = "0.970458606928991039831585946"
COEFFICIENTS = ("0.04584011482", "0.02981752166")  # B and A in the middle
X = Fraction(CENTER)
WIDE = ("0.03353879", "0.03355879")
LEFT, RIGHT = map(Fraction, WIDE)
INNER_LEFT, INNER_RIGHT = map(Fraction, cert.BRACKET)
CB, CA = map(Fraction, COEFFICIENTS)
RADIUS = Fraction(2, 10**26)
TOLERANCE = Fraction(4, 10**9)
WIDE_TOLERANCE = Fraction(7, 10**4)
MIN_MISS = Fraction(1, 10**17)


class Prediction(NamedTuple):
    middle: str | None
    gap: Fraction | None
    lower: Fraction
    upper: Fraction


def predict(offset):
    """Exact rational operations. For decimal inputs, pass the original string.

    A float denotes its exact binary value. The gap is AB at first lineup.
    If the offset is inside the collision uncertainty interval, only the
    bounds are returned. The relative accuracy varies near that interval.
    """
    x = Fraction(offset)
    if not LEFT <= x <= RIGHT:
        raise ValueError("offset outside the certified bracket")
    tolerance = TOLERANCE if INNER_LEFT <= x <= INNER_RIGHT else WIDE_TOLERANCE
    distance = abs(x-X)
    if distance <= RADIUS:
        return Prediction(None, None, Fraction(0),
                          max(CB, CA)*(1+tolerance)*(distance+RADIUS)**2)
    middle, coefficient = ("B", CB) if x < X else ("A", CA)
    return Prediction(middle, coefficient*distance**2,
                      coefficient*(1-tolerance)*(distance-RADIUS)**2,
                      coefficient*(1+tolerance)*(distance+RADIUS)**2)


def _inside(interval, low, high):
    return low*cert.UNIT < interval.lo <= interval.hi < high*cert.UNIT


def _rectangle(bracket, dt, eps, tolerance, ceiling):
    """Trap all first lineups in one rectangle of regularized times and launches."""
    one, zero = cert.ONE, cert.ZERO
    lo, hi = map(cert.decimal_interval, bracket)
    state = cert.start(cert.Interval(lo.lo, hi.hi)) + [zero]*4 + [one] + [zero]*4
    h = one/128
    for _ in range(124):
        whole, state = cert.enclosure(state, h, order=7)
        if any(f.lo <= 0 for f in cert.factors(whole)):
            raise ArithmeticError("cannot exclude earlier lineup")
    whole, end = cert.enclosure(state, h, order=7)
    if any(f.hi >= 0 for f in cert.factors(end)):
        raise ArithmeticError("event factors did not cross")
    cert.variation_bounds(whole)  # includes both derivatives below -1

    # Both zero times are within eps of CLOCK for every launch in the bracket.
    window = cert.Interval(dt.lo-eps, dt.hi+eps)
    if not 0 < window.lo < window.hi < h.lo:
        raise ArithmeticError("clock interval outside crossing step")
    _, center = cert.enclosure(state, dt, order=7)
    if any(not -eps < f.lo <= f.hi < eps for f in cert.factors(center)):
        raise ArithmeticError("cannot trap the event times")
    _, tight = cert.enclosure(state, window, order=7)
    det, left, right = cert.variation_bounds(tight)
    for bound, coefficient in zip((left, right), (CB, CA), strict=True):
        if not _inside(bound, coefficient*(1-tolerance), coefficient*(1+tolerance)):
            raise ArithmeticError("quadratic coefficient outside tolerance")
    e = RADIUS/MIN_MISS
    if not (e < 1 and (1+ceiling)*(1-tolerance)*(1-e)**2 > 1
            and (1-ceiling)*(1+tolerance)*(1+e)**2 < 1):
        raise ArithmeticError("relative error bound failed")
    return tight, det, left, right


def verify():
    """Verify both event rectangles and one shared reference residual.

    Signs at both ends follow from the residual and the segment Jacobian
    bounds as described in the proof.
    """
    if not LEFT < INNER_LEFT < X-RADIUS < X+RADIUS < INNER_RIGHT < RIGHT:
        raise ArithmeticError("expected nested brackets around the collision")
    dt = cert.decimal_interval(CLOCK)-cert.ONE*31/32
    narrow = _rectangle(cert.BRACKET, dt, cert.UNIT//10**10, TOLERANCE, Fraction(1, 10**8))
    wide = _rectangle(WIDE, dt, cert.UNIT//10**4, WIDE_TOLERANCE, Fraction(1, 1000))

    # At the reference point, W need not be zero. Enclose it directly.
    point = cert.start(cert.decimal_interval(CENTER))
    for _ in range(62):
        _, point = cert.enclosure(point, cert.ONE/64, order=23)
    _, residual = cert.enclosure(point, dt, order=23)
    a, b = residual[:2]
    checks = []
    for tight, det, left, right in (narrow, wide):
        p, q = tight[2:4]
        # det < 0, while the interval division routine requires a positive divisor.
        shift = (p*b-q*a)/(det*(-1))
        if not _inside(shift, -RADIUS, RADIUS):
            raise ArithmeticError("collision offset outside tolerance")
        checks.append((shift, left, right))
    return checks


def error_floor(gap, prediction):
    """Rigorous lower bound on relative error for a positive true gap."""
    if prediction.lower <= 0:
        raise ValueError("gap might vanish")
    value = Fraction(gap)
    return max(Fraction(0), 1-value/prediction.lower, value/prediction.upper-1)


def compare(timing=False):
    """Send identical binary64 offsets to both algorithms."""
    samples = [(m, float(X+Fraction(m, 10**12))) for m in (-2, -1, 1, 2)]
    stepsizes = (128, 512, 2048)
    print("Model AB gap at first lineup, masses (4,1,1), height 1.2")
    print("Target miss   Middle   Predicted gap    RK4 error floors at 1/128, 1/512, 1/2048")
    for miss, x in samples:
        result = predict(x)
        cells = []
        for steps in stepsizes:
            w, _, y, *_ = orbit.first((4, 1, 1), x, ds=1/steps)
            # The outer position is beyond A and B. Read the ray directly,
            # avoiding subtraction of almost equal outer distances.
            middle = "A" if (w*w*y.conjugate()).real > 0 else "B"
            floor = error_floor(abs(w)**2, result)
            cells.append(f"{middle} {float(floor):.4g}")
        print(f"{miss:+d}e-12          {result.middle}       {float(result.gap):.8g}   "
              + "   ".join(cells))
    print("Floors are dimensionless and rounded for display. Each launch uses its actual float.")
    if timing:
        def elapsed(function, repeats):
            start = perf_counter()
            for _ in range(repeats):
                for _, x in samples:
                    function(x)
            return (perf_counter()-start)/(len(samples)*repeats)

        print(f"Predictor  {elapsed(predict, 1000)*1e6:.1f} microseconds per query")
        for steps in stepsizes:
            def run(x):
                return orbit.first((4, 1, 1), x, ds=1/steps)
            print(f"RK4 1/{steps}  {elapsed(run, 3)*1e6:.1f} microseconds per query")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="recompute the interval certificate")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--offset", help="decimal x in the certified interval")
    group.add_argument("--timing", action="store_true", help="time verification and repeated queries")
    args = parser.parse_args()
    if args.verify or args.timing:
        start = perf_counter()
        verify()
        if args.timing:
            print(f"One-time interval check took {perf_counter()-start:.3f} seconds")
        print(f"Certified |x* - {CENTER}| < 2e-26 and both coefficient tolerances.")
    if args.offset is None:
        compare(args.timing)
        return
    try:
        result = predict(args.offset)
    except (ValueError, ZeroDivisionError) as exc:
        parser.error(str(exc))
    if result.middle is None:
        print("Unresolved middle body. The gap could be zero.")
    else:
        print(f"Middle {result.middle}, predicted AB gap {float(result.gap):.12g}")
    print(f"Bounds (rounded) {float(result.lower):.12g} to {float(result.upper):.12g}")
    x = Fraction(args.offset)
    if abs(x-X) >= MIN_MISS:
        limit = "1e-8" if INNER_LEFT <= x <= INNER_RIGHT else "0.1%"
        print(f"The exact prediction has relative error below {limit}.")


if __name__ == "__main__":
    main()
