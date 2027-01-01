"""Sharp Gaussian shape probabilities and bounds for a gravitational wave packet."""

import argparse
from math import asin, asinh, atan, expm1, hypot, isfinite, log1p, pi, sqrt


def semicircle(r):
    if not -1 <= r <= 1:
        raise ValueError("expected a score in [-1,1]")
    return .5+(asin(r)+r*sqrt(1-r*r))/pi


def optimum(k, margin=0., spread=1.):
    """Return the first spring time, free-flight time and sharp cap probability."""
    if not (0 <= k <= 1e4 and 1e-3 <= spread <= 1e4 and -1 < margin < 1):
        raise ValueError("require k in [0,10000], spread in [.001,10000] and margin in (-1,1)")
    rate = hypot(k, spread)
    # Evaluate rate-k by rationalizing, even when spread is small.
    u, v = (1-margin)*(rate+k), (1+margin)*spread**2/(rate+k)
    return atan(1/rate), 1/rate, semicircle((u-v)/(u+v))


# Upper bound on the integrated free-state standard deviation times sqrt(1+k²).
CONSTANT = sqrt(1-2/pi)*(asinh(1)+asinh(2+sqrt(3))+asinh(2-sqrt(3)))


def gravity(k, coupling=1.):
    """One explicit push and time give a lower bound. The upper bound is for all."""
    if not (isfinite(coupling) and coupling >= 0):
        raise ValueError("expected a nonnegative finite coupling")
    _, time, free = optimum(k)
    upper = (1+sqrt(-expm1(-3*log1p(k*k))))/2
    error = coupling*CONSTANT*time
    lower = 1-min(1., sqrt(max(0., 1-free))+error)**2
    # An experiment may always choose to measure immediately.
    return time, lower, max(.5, lower), upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strength", type=float, default=1.)
    parser.add_argument("--margin", type=float, default=0.)
    args = parser.parse_args()
    try:
        spring, free, prob = optimum(args.strength, args.margin)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Quantum x > {args.margin:g}, k={args.strength:g}. Maximum {prob:.9%}")
    print(f"First optimal time with springs {spring:.7f}, free flight {free:.7f}")
    print("Newtonian gravity, g=1. Bounds for x > 0 only.")
    for k in dict.fromkeys((args.strength, 10., 25.)):
        t, low, best, high = gravity(k)
        print(f"k={k:g}  t={t:.7f}  chosen push ≥ {low:.8%}  optimum in [{best:.8%}, {high:.8%}]"
              " (rounded)")


if __name__ == "__main__":
    main()
