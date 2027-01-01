"""Newtonian three-body motion in squared distances. G = 1, edge order AB, BC, CA.

The ten scalars are s, s', s'' (three each) and b = AB·AC' - AC·AB'.
See docs/pair-motion.md for the observation rule and its exact-data assumptions.
"""

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass

EDGES = ("AB", "BC", "CA")


def _check(masses, values, size):
    if len(masses) != 3 or any(not math.isfinite(m) or m <= 0 for m in masses):
        raise ValueError("expected three finite positive masses")
    if len(values) != size or not all(map(math.isfinite, values)):
        raise ValueError(f"expected {size} finite state values")
    if min(values[:3]) <= 0:
        raise ValueError("nonpositive squared distance, check for collision or reduce dt")


def _coefficients(masses, f, i):
    """For cyclic A,B,C, AB'' = a AB + c AC. Linear also in derivatives of f."""
    j, k = (i + 1) % 3, (i + 2) % 3
    a = -(masses[i] + masses[j]) * f[i] - masses[k] * f[j]
    c = masses[k] * (f[j] - f[k])
    return a, c


def _cross(s, i):
    """AB·AC by the cosine rule, also linear in s and its derivatives."""
    return (s[i] + s[i - 1] - s[(i + 1) % 3]) / 2


def _radial_products(masses, s):
    """Return r·r'' on each edge."""
    f = tuple(x**-1.5 for x in s)
    for i in range(3):
        a, c = _coefficients(masses, f, i)
        yield a * s[i] + c * _cross(s, i)


def from_cartesian(masses, positions, velocities):
    """Convert the Rust simulator's initial position and velocity triples."""
    if len(positions) != 3 or len(velocities) != 3:
        raise ValueError("expected three positions and three velocities")
    for row in (*positions, *velocities):
        if len(row) != 3 or not all(map(math.isfinite, row)):
            raise ValueError("expected finite 3D vectors")

    def edges(rows):
        return [tuple(b - a for a, b in zip(rows[i], rows[(i + 1) % 3])) for i in range(3)]

    def dot(p, q):
        return sum(a * b for a, b in zip(p, q))

    r, u = edges(positions), edges(velocities)
    s = tuple(dot(p, p) for p in r)
    _check(masses, s, 3)
    rate = tuple(2 * dot(p, v) for p, v in zip(r, u))
    second = [2 * (dot(v, v) + w) for v, w in zip(u, _radial_products(masses, s))]
    # CA points opposite to AC.
    b = dot(r[2], u[0]) - dot(r[0], u[2])
    state = (*s, *rate, *second, b)
    _check(masses, state, 10)
    return state


def candidates(masses, snapshot):
    """Find the two possible b values for a well-resolved 3D snapshot.

    This numerical search requires a noncollinear triangle and a positive
    interior margin. It declines ambiguous roundoff near a single solution.
    """
    _check(masses, snapshot, 9)
    s, rate = snapshot[:3], snapshot[3:6]
    x, _, z = s
    d, dd = _cross(s, 0), _cross(rate, 0)
    det = x * z - d * d
    if det <= 1e-12 * x * z:
        raise ValueError("degenerate triangle, use known Cartesian data")

    speeds = [a / 2 - w for a, w in zip(snapshot[6:], _radial_products(masses, s))]
    uu, _, vv = speeds
    uv = _cross(speeds, 0)
    if min(speeds) < 0:
        raise ValueError("negative squared speed, check the snapshot")

    def margin(b):
        # Eliminate p,q from the Gram matrix. The remaining 2x2 matrix
        # describes the parts of u,v perpendicular to the triangle.
        pu, qu = rate[0] / 2, (dd - b) / 2
        pv, qv = (dd + b) / 2, rate[2] / 2
        a = uu - (z * pu**2 - 2 * d * pu * qu + x * qu**2) / det
        c = vv - (z * pv**2 - 2 * d * pv * qv + x * qv**2) / det
        h = uv - (z * pu * pv - d * (pu * qv + qu * pv) + x * qu * qv) / det
        return (a + c - math.hypot(a - c, 2 * h)) / 2

    # The least eigenvalue is concave. Locate its peak, then bisect
    # toward each end of the Cauchy-Schwarz bound on p·v.
    radius = 2 * math.sqrt(x * vv)
    left, right = -dd - radius, -dd + radius
    low, high = left, right
    for _ in range(90):
        t = (high - low) / 3
        if margin(low + t) < margin(high - t):
            low += t
        else:
            high -= t
    peak = (low + high) / 2
    if not margin(peak) > 1e-12 * max(speeds):
        raise ValueError("no resolved pair of solutions, check data or use Cartesian input")

    def boundary(outside):
        inside = peak
        for _ in range(60):
            mid = (inside + outside) / 2
            if margin(mid) >= 0:
                inside = mid
            else:
                outside = mid
        return inside

    return boundary(left), boundary(right)


def _known(i, s, rate, coefficients, derivatives):
    a, c = coefficients
    da, dc = derivatives
    return 4 * a * rate[i] + 2 * da * s[i] + 4 * c * _cross(rate, i) + 2 * dc * _cross(s, i)


def _rhs(masses, state):
    _check(masses, state, 10)
    s, rate, b = state[:3], state[3:6], state[9]
    f = tuple(x**-1.5 for x in s)
    df = tuple(-1.5 * w * v / x for w, v, x in zip(f, rate, s))
    third = []
    for i in range(3):
        a, c = _coefficients(masses, f, i)
        third.append(_known(i, s, rate, (a, c), _coefficients(masses, df, i)) - 2 * c * b)

    # AC'' = d AC + e AB. Differentiate b, the velocity terms cancel.
    a, c = _coefficients(masses, f, 0)
    d = -(masses[0] + masses[2]) * f[2] - masses[1] * f[1]
    e = masses[1] * (f[1] - f[0])
    db = (d - a) * _cross(s, 0) + e * s[0] - c * s[2]
    return (*state[3:9], *third, db)


def step(masses, state, dt):
    """One fixed RK4 step of the reduced system, with no Cartesian reconstruction."""
    if not math.isfinite(dt):
        raise ValueError("expected finite dt")

    def shifted(slope, h):
        return tuple(x + h * dx for x, dx in zip(state, slope))

    k1 = _rhs(masses, state)
    k2 = _rhs(masses, shifted(k1, dt / 2))
    k3 = _rhs(masses, shifted(k2, dt / 2))
    k4 = _rhs(masses, shifted(k3, dt))
    result = shifted((a + 2 * b + 2 * c + d for a, b, c, d in zip(k1, k2, k3, k4)), dt / 6)
    _check(masses, result, 10)
    return result


@dataclass(frozen=True)
class Observation:
    """One derivative of s[edge] equals offset + gain * b."""

    edge: int
    order: int
    offset: float
    gain: float

    def recover(self, measurement):
        b = (measurement - self.offset) / self.gain
        if not math.isfinite(b):
            raise ValueError("nonfinite recovered b")
        return b


def observation(masses, snapshot):
    """Choose the largest absolute gain at the first split. Supply exact ties.

    Assumes a physically realizable snapshot. None means all three edges stay
    equal and b may be set to zero for predicting distances.
    """
    _check(masses, snapshot, 9)
    s, rate, second = snapshot[:3], snapshot[3:6], snapshot[6:9]
    rows = [s, rate, second]
    k = next((n for n, row in enumerate(rows) if min(row) != max(row)), None)
    if k is None:
        return None

    # For k=2 the offset needs s''', already independent of b at equality.
    if k == 2:
        rows.append(_rhs(masses, (*snapshot, 0.0))[6:9])

    # Differentiate s f' = -3/2 s' f to obtain f through order k+1.
    forces = [tuple(x**-1.5 for x in s)]
    for n in range(k + 1):

        def derivative(i):
            terms = sum(
                (1.5 * math.comb(n, j) + math.comb(n, j + 1)) * rows[j + 1][i] * forces[n - j][i]
                for j in range(n + 1)
            )
            return -terms / s[i]

        forces.append(tuple(derivative(i) for i in range(3)))

    gains = [-2 * _coefficients(masses, forces[k], i)[1] for i in range(3)]
    i = max(range(3), key=lambda index: abs(gains[index]))
    if gains[i] == 0 or not all(map(math.isfinite, gains)):
        raise ValueError("cannot resolve the edge difference at this precision")

    # Product rule for the known part 4a x' + 2a' x + 4c D' + 2c' D.
    offset = 0.0
    for j in range(k + 1):
        coeff = _coefficients(masses, forces[j], i)
        deriv = _coefficients(masses, forces[j + 1], i)
        offset += math.comb(k, j) * _known(i, rows[k - j], rows[k - j + 1], coeff, deriv)
    if not math.isfinite(offset):
        raise ValueError("nonfinite observation offset")
    return Observation(i, k + 3, offset, gains[i])


DEMO_MASSES = (1, 2, 1)
DEMO_SNAPSHOT = (1, 1, 1, 0, 0, 0, -6, -4, -4)


def demo_states():
    """Find both trajectories from just nine inputs, in positive then negative spin order."""
    return [(*DEMO_SNAPSHOT, b) for b in candidates(DEMO_MASSES, DEMO_SNAPSHOT)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ic", help="Rust initial conditions JSON, gravity only (default: fifth derivative example)"
    )
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--dt", type=float, default=0.001)
    parser.add_argument("--stride", type=int, default=100, help="emit every Nth step and the last")
    args = parser.parse_args()
    if not 0 <= args.steps <= 100000 or args.stride < 1 or not 0 < args.dt < math.inf:
        parser.error("use 0..100000 steps, a positive stride and a finite positive dt")

    out = csv.writer(sys.stdout, lineterminator="\n")
    try:
        if args.ic:
            with open(args.ic, encoding="utf8") as file:
                bodies = json.load(file)["bodies"]
            if any(body.get("charge", 0) != 0 for body in bodies):
                raise ValueError("only uncharged bodies are supported")
            masses = tuple(body["mass"] for body in bodies)
            states = [
                from_cartesian(
                    masses, [body["pos"] for body in bodies], [body["vel"] for body in bodies]
                )
            ]
            out.writerow(("t", "AB_squared", "BC_squared", "CA_squared"))
        else:
            masses, states = DEMO_MASSES, demo_states()
            out.writerow(("t", "CA_squared_plus", "CA_squared_minus", "difference"))

        for n in range(args.steps + 1):
            if n:
                states = [step(masses, state, args.dt) for state in states]
            if n % args.stride == 0 or n == args.steps:
                if args.ic:
                    values = states[0][:3]
                else:
                    plus, minus = (state[2] for state in states)
                    values = (plus, minus, plus - minus)
                out.writerow(format(x, ".12g") for x in (n * args.dt, *values))
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
