"""Infer masses from three equally spaced 3D frames. No mass or velocity columns read."""

import argparse
import csv
from dataclasses import dataclass
from itertools import islice
import math
from pathlib import Path

import triangle as tr


def inner(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class Fit:
    masses: tuple[float, float, float]
    residual: float
    gain: tuple[float, float, float]

    def radii(self, error):
        """Worst-case change per mass for a joint acceleration error and exact geometry."""
        if not math.isfinite(error) or error < 0:
            raise ValueError("the acceleration error must be finite and nonnegative")
        if error < self.residual:
            raise ValueError("no mass triple fits the stated acceleration error")
        available = math.sqrt(error - self.residual) * math.sqrt(error + self.residual)
        return tuple(available * k for k in self.gain)


def fit(samples):
    """Fit m_i*s - M*f_i to observed side accelerations. See docs/weighing.md."""
    rows = [(tr.pulls(e), a) for e, a in samples]
    if not rows:
        raise ValueError("need a sample")
    f = [[x for forces, _ in rows for x in forces[i]] for i in range(3)]
    a = [[x for _, observed in rows for x in observed[i]] for i in range(3)]
    s = [sum(axis) for axis in zip(*f)]
    ss = inner(s, s)
    scale = sum(inner(x, x) for x in f)
    if ss <= 1e-18 * scale:
        raise ValueError("equilateral or unresolved, cannot split the total mass")
    beta = [inner(x, s) / ss for x in f]
    transverse = [tr.sub(x, tr.scale(s, b)) for x, b in zip(f, beta)]
    size = sum(inner(x, x) for x in transverse)
    if size <= 1e-18 * scale:
        raise ValueError("fixed collinear shape or unresolved, need another shape")
    # The transverse components identify M. The parallel ones give the split.
    total = -sum(inner(x, y) for x, y in zip(transverse, a)) / size
    along = [inner(x, s) / ss for x in a]
    mean = sum(along) / 3  # The sum of fitted side accelerations must vanish.
    masses = tuple(b * total + value - mean for value, b in zip(along, beta))
    if not all(math.isfinite(m) and m > 0 for m in masses):
        raise ValueError("data do not give three finite positive masses")
    residual = math.sqrt(
        math.fsum(
            (y - (m * u - total * x)) ** 2
            for m, forces, observed in zip(masses, f, a, strict=True)
            for u, x, y in zip(s, forces, observed, strict=True)
        )
    )
    gain = tuple(math.sqrt(b**2 / size + 2 / (3 * ss)) for b in beta)
    return Fit(masses, residual, gain)


def infer(frames):
    """At the central date, reconstruct a complete candidate state for G=1."""
    if len(frames) != 3:
        raise ValueError("need three frames")
    (t0, left), (t, x), (t2, right) = frames
    h = t - t0
    if not 0 < h or not math.isclose(h, t2 - t, rel_tol=1e-9):
        raise ValueError("need three evenly spaced frames with increasing times")
    v = [tr.scale(tr.sub(b, a), 0.5 / h) for a, b in zip(left, right)]
    acc = [
        tr.scale(tr.add(tr.sub(a, c), tr.sub(b, c)), 1 / h**2) for a, c, b in zip(left, x, right)
    ]
    result = fit([(tr.close(tr.two(x)), tr.close(tr.two(acc)))])
    state = tr.State.from_model(tr.model_for(dict(m=result.masses, x=x, v=v)))
    return result, state


def read_csv(stream):
    for row in csv.DictReader(stream):
        t = float(row["t"])
        positions = tuple(tuple(float(row[b + "_" + k]) for k in "xyz") for b in "ABC")
        if not all(math.isfinite(v) for xyz in positions for v in xyz) or not math.isfinite(t):
            raise ValueError("nonfinite observation")
        yield t, positions


def example():
    case = tr.presets()["tilt"]
    state = tr.State.from_model(tr.model_for(case))
    for i, (t, s) in enumerate(tr.simulate(state, case["duration"], 4320)):
        if not i % 8:
            yield t, s.bodies()[0]


def check(frames):
    """Predict every later frame independently of the withheld observations."""
    frames = iter(frames)
    first = list(islice(frames, 3))
    result, state = infer(first)
    t = first[1][0]
    h = first[2][0] - t
    state = state.step(h)
    maximum = 0
    count = 0
    for count, (stamp, points) in enumerate(frames, 1):
        if not math.isclose(stamp - t, (count + 1) * h, rel_tol=1e-9):
            raise ValueError("frame cadence changed")
        state = state.step(h)
        distance = max(math.dist(p, q) for p, q in zip(points, state.bodies()[0], strict=True))
        if not math.isfinite(distance):
            raise ValueError("forecast diverged")
        maximum = max(maximum, distance)
    return result, count, maximum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", help="CSV from the 3D lab or triangle.py")
    parser.add_argument(
        "--acceleration-error",
        type=float,
        metavar="EPS",
        help="joint Euclidean error bound on all nine side acceleration "
        "components, including differencing error, with exact middle positions",
    )
    args = parser.parse_args()
    try:
        if args.csv:
            with args.csv.open(newline="", encoding="utf-8") as f:
                result, count, maximum = check(read_csv(f))
        else:
            result, count, maximum = check(example())
        if args.acceleration_error is not None:
            radii = result.radii(args.acceleration_error)
        print("Three-frame estimates for A, B, C with G=1:", *(f"{x:.7f}" for x in result.masses))
        print(f"Minimum joint acceleration residual: {result.residual:.7g}")
        if args.acceleration_error is not None:
            print("Worst-case ± mass errors with exact geometry:", *(f"{x:.7g}" for x in radii))
        if count:
            print(f"Maximum body position error over the next {count} frames: {maximum:.7g}")
    except (KeyError, ValueError, OSError, ArithmeticError, TypeError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
