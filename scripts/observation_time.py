"""When can two Newtonian trajectories produce the same noisy readings?

Compare the exact starting pair with one admissible perturbed pair. A finite
experiment gives a lower bound on the worst delay, not a search over all data.
"""

import argparse
import math

import pair_motion as pm

MASSES = pm.DEMO_MASSES
# At A=(0,0), B=(1,0), C=(0,2) start with velocity (-y,x,0).
SCALENE = pm.from_cartesian(
    MASSES, ((0, 0, 0), (1, 0, 0), (0, 2, 0)), ((0, 0, 0), (0, 1, 0), (-2, 0, 0))
)[:9]
# On the unit equilateral triangle use velocity (x-y,x,x+y).
STRETCH = (1, 1, 1, 2, 0.5, 0.5, -2, -3.5, -3.5)
EXAMPLES = (SCALENE, STRETCH, pm.DEMO_SNAPSHOT)


def leading_gap(masses, snapshot):
    """Return n,A for s_low(t) - s_high(t) = A*t**n + O(t**(n+1))."""
    lo, hi = pm.candidates(masses, snapshot)
    obs = pm.observation(masses, snapshot)
    if obs is None:
        raise ValueError("both candidates have identical distance histories")
    k = obs.order - 3
    if k == 0:
        f = [x**-1.5 for x in snapshot[:3]]
    else:
        # Lower-order derivatives agree across edges. Common terms cancel.
        f = [-1.5 * snapshot[0] ** -2.5 * x for x in snapshot[3 * k : 3 * k + 3]]
    scale = -2 * (lo - hi) / math.factorial(obs.order)
    gap = tuple(scale * masses[i - 1] * (f[(i + 1) % 3] - f[i - 1]) for i in range(3))
    return obs.order, gap


def pair(masses, snapshot, shift):
    """Oppose the leading signal with bounded changes to the first row."""
    states = []
    for index, sign in enumerate((-1, 1)):
        s = tuple(x + sign * delta for x, delta in zip(snapshot[:3], shift, strict=True))
        data = (*s, *snapshot[3:])
        b = pm.candidates(masses, data)[index]
        states.append((*data, b))
    return states


def first_separation(masses, states, error, cadence, samples, substeps=1):
    """Index of the first disjoint measurement intervals, or None by the cutoff."""
    if not math.isfinite(error) or error < 0 or not 0 < cadence < math.inf:
        raise ValueError("expected a finite nonnegative error and positive sampling interval")
    if samples < 0 or substeps < 1:
        raise ValueError("invalid step count")
    a, b = states
    if any(abs(x - y) > 2 * error for x, y in zip(a[:9], b[:9], strict=True)):
        return 0
    for sample in range(1, samples + 1):
        for _ in range(substeps):
            a = pm.step(masses, a, cadence / substeps)
            b = pm.step(masses, b, cadence / substeps)
        if any(abs(x - y) > 2 * error for x, y in zip(a[:3], b[:3], strict=True)):
            return sample
    return None


def experiment(snapshot, error, cadence, substeps=1):
    order, gap = leading_gap(MASSES, snapshot)
    amplitude = max(map(abs, gap))
    limit = (4 * error / amplitude) ** (1 / order)
    # The analytic construction uses vanishing slack for higher terms. In
    # floating point, also leave space for rounding the initial distances.
    slack = max(limit**2, 8 * math.ulp(max(snapshot[:3])) / error)
    samples = math.ceil(2 * limit / cadence)
    if slack >= 1 or samples > 10000:
        raise ValueError("use a smaller error or coarser sampling interval for this short experiment")
    shift = tuple((1 - slack) * error * x / amplitude for x in gap)
    exact = pair(MASSES, snapshot, (0, 0, 0))
    perturbed = pair(MASSES, snapshot, shift)
    return (
        order,
        limit,
        [
            first_separation(MASSES, states, error, cadence, samples, substeps)
            for states in (exact, perturbed)
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--error", type=float, default=2e-6, help="per-reading absolute error bound")
    parser.add_argument("--cadence", type=float, default=0.001, help="time between samples")
    args = parser.parse_args()
    if not 1e-11 <= args.error <= 1e-4 or not 0 < args.cadence <= 0.01:
        parser.error("use error 1e-11..1e-4 and cadence in (0, 0.01] for these numerical examples")
    print("order  exact start  shifted start  small-error estimate")
    try:
        for snapshot in EXAMPLES:
            order, estimate, indices = experiment(snapshot, args.error, args.cadence)
            times = ["unresolved" if i is None else f"{i * args.cadence:.6g}" for i in indices]
            print(f"{order:5}  {times[0]:>11}  {times[1]:>13}  {estimate:>20.6g}")
    except (ArithmeticError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
