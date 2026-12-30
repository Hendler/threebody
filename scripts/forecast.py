"""Forecast the distance between bodies 0 and 1 from a known initial state.

Each body can receive an independent unknown acceleration of bounded norm.
The error bounds concern exact dynamics under this assumption.
"""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import forced_motion as fm


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "windy.json"


def bounds(model, horizon, unknown_accel):
    """Bracket the smallest achievable worst-case absolute range error."""
    t, a = horizon, unknown_accel
    if not (0 < t < math.inf and 0 <= a < math.inf):
        raise ValueError("expected a positive horizon and nonnegative finite unknown acceleration")
    bodies = model.bodies
    if not 2 <= len(bodies) <= 32:
        raise ValueError("this demo accepts 2 to 32 bodies")
    positions = tuple(b.pos for b in bodies)
    distance = min(math.dist(x, y) for x, y in combinations(positions, 2))
    rho = distance / 4
    delta = distance - 2 * rho
    if not 0 < delta < math.inf:
        raise ValueError("cannot resolve a positive finite initial separation")

    # Inside a radius-rho ball about each starting point, all pair distances
    # stay at least delta. Bound position sensitivity in the max-over-bodies norm.
    other_mass = math.fsum(sorted(b.mass for b in bodies)[1:])
    gamma = max(b.drag for b in bodies)
    gradient = math.hypot(*model.gradient)
    lipschitz = 4 * other_mass / delta**3 + max(
        b.drag * abs(model.shear) + abs(b.lift) * gradient for b in bodies
    )
    forces = fm.accelerations(model, positions, (fm.ZERO,) * len(bodies))
    force_bound = max(math.hypot(*f) for f in forces) + lipschitz * rho
    speed = max(math.hypot(*b.vel) for b in bodies)
    half = lipschitz * t**2 / 2
    travel = speed * t + (force_bound + a) * t**2 / 2
    signal = a * t**2
    if not (travel < rho and signal < delta and half < 1):
        raise ValueError("short-time conditions failed, try a shorter --horizon")
    lower = signal / (1 + gamma * t + half)
    upper = signal / (1 - half)
    if not (0 <= lower <= upper < math.inf) or (a > 0 and lower == 0):
        raise ValueError("cannot resolve the error bounds at this scale")
    return lower, upper


def forecast(model, horizon=0.1, unknown_accel=0.2, steps=100):
    """Return the nominal RK4 range and the lower and upper model error bounds."""
    if type(steps) is not int or not 1 <= steps <= 2000 or steps * len(model.bodies)**2 > 200_000:
        raise ValueError("use 1 to 2000 steps with steps × body count² at most 200000")
    lower, upper = bounds(model, horizon, unknown_accel)
    positions = fm.simulate(model, horizon, steps)
    nominal = math.dist(positions[0], positions[1])
    if not 0 < nominal < math.inf:
        raise ValueError("cannot resolve a finite nominal distance")
    return nominal, lower, upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ic", type=Path, default=SAMPLE, help="initial conditions (default windy.json)")
    parser.add_argument("--horizon", type=float, default=0.1, help="forecast time (default 0.1)")
    parser.add_argument("--unknown-accel", type=float, default=0.2, help="per-body norm bound (default 0.2)")
    parser.add_argument("--tolerance", type=float, default=0.001, help="absolute range tolerance (default 0.001)")
    parser.add_argument("--steps", type=int, default=100, help="nominal RK4 steps (default 100)")
    args = parser.parse_args()
    try:
        if not 0 <= args.tolerance < math.inf:
            raise ValueError("tolerance must be finite and nonnegative")
        with args.ic.open("rb") as stream:
            data = stream.read(65537)
        if len(data) > 65536:
            raise ValueError("use an initial-condition file no larger than 64 KiB")
        model = fm.parse(json.loads(data))
        nominal, lower, upper = forecast(model, args.horizon, args.unknown_accel, args.steps)
    except (OSError, ValueError, ArithmeticError, RecursionError) as exc:
        parser.error(str(exc))

    print(f"At t={args.horizon:g}, the nominal RK4 distance between bodies 0 and 1 is {nominal:.10g}.")
    print(f"With independent unknown accelerations ≤ {args.unknown_accel:g} per body, "
          f"the best possible worst-case distance error lies in [{lower:.10g}, {upper:.10g}].")
    if args.tolerance < lower:
        verdict = "is below the error floor. No forecast can guarantee it."
    elif args.tolerance >= upper:
        verdict = "covers the upper bound for the exact nominal forecast."
    else:
        verdict = "is inside the bracket. These bounds cannot decide feasibility."
    print(f"Tolerance {args.tolerance:g} {verdict}")
    print("These model bounds do not certify integration or rounding error.")


if __name__ == "__main__":
    main()
