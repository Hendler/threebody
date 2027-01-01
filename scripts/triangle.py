"""Evolve an entire three-body system using two sides and a free center. G = 1."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import forced_motion as fm

# Bodies A, B, C. Opposite directed edges BC, CA, AB, in that order.
PAIRS = ((1, 2), (2, 0), (0, 1))
ZERO = fm.ZERO
Vector = fm.Vector
Pair = tuple[Vector, Vector]


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def scale(a, k):
    return tuple(x*k for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def cross(a, b):
    return tuple(a[j]*b[k] - a[k]*b[j] for j, k in PAIRS)


def norm(a):
    return math.hypot(*a)


def center(m, points):
    return tuple(sum(w*x for w, x in zip(m, axis))/sum(m) for axis in zip(*points))


def two(points):
    return tuple(sub(points[k], points[j]) for j, k in PAIRS[:2])


def close(pair):
    return (*pair, scale(add(*pair), -1))


def restore(m, pair, origin=ZERO):
    e = close(pair)
    return tuple(add(origin, scale(sub(scale(e[j], m[k]), scale(e[k], m[j])), 1/sum(m)))
                 for j, k in PAIRS)


def pulls(edges):
    lengths = tuple(map(norm, edges))
    if min(lengths) == 0:
        raise ValueError("point collision")
    return tuple(scale(e, length**-3) for e, length in zip(edges, lengths))


def acceleration(m, pair):
    f = pulls(close(pair))
    # Cancel m_i*f_i symbolically first. In a tight pair with a distant
    # heavy third body, two large floating-point terms would nearly cancel.
    return tuple(sub(scale(add(f[j], f[k]), m[i]), scale(f[i], m[j]+m[k]))
                 for i, (j, k) in enumerate(PAIRS[:2]))


def shift(points, velocities, dt):
    return tuple(add(x, scale(v, dt)) for x, v in zip(points, velocities))


@dataclass(frozen=True)
class State:
    m: tuple[float, float, float]
    edges: Pair
    rates: Pair
    origin: Vector
    velocity: Vector

    @classmethod
    def from_model(cls, model):
        if len(model.bodies) != 3 or any(b.drag or b.lift or b.bias != ZERO for b in model.bodies):
            raise ValueError("use exactly three bodies with gravity alone")
        m = tuple(b.mass for b in model.bodies)
        x = tuple(b.pos for b in model.bodies)
        v = tuple(b.vel for b in model.bodies)
        return cls(m, two(x), two(v), center(m, x), center(m, v))

    def bodies(self):
        return restore(self.m, self.edges, self.origin), restore(self.m, self.rates, self.velocity)

    def step(self, dt):
        """Velocity Verlet in two independent directed sides."""
        mid = shift(self.rates, acceleration(self.m, self.edges), dt/2)
        edges = shift(self.edges, mid, dt)
        rates = shift(mid, acceleration(self.m, edges), dt/2)
        return State(self.m, edges, rates, add(self.origin, scale(self.velocity, dt)), self.velocity)

    def energy(self):
        # Center-of-mass frame.
        return sum(m*dot(v, v)/2 for m, v in zip(self.m, restore(self.m, self.rates))) - sum(
            self.m[j]*self.m[k]/norm(e) for (j, k), e in zip(PAIRS, close(self.edges)))

    def momentum(self):
        q, v = restore(self.m, self.edges), restore(self.m, self.rates)
        terms = [scale(cross(r, u), m) for m, r, u in zip(self.m, q, v)]
        return add(add(terms[0], terms[1]), terms[2])

    def plane(self):
        """Instantaneous geometry and the unwrapped line's rate, in radians/time."""
        x, y = self.edges
        u, v = self.rates
        normal = cross(x, y)
        area2 = norm(normal)
        diameter = max(map(norm, close(self.edges)))
        # At a straight crossing use the first nonzero area derivative.
        lineup = area2 <= 1e-12*diameter**2
        if lineup:
            normal = add(cross(u, y), cross(x, v))
        j = self.momentum()
        length = norm(j)
        mass = sum(self.m)
        speeds = restore(self.m, self.rates)
        axis_scale = mass*diameter*max(map(norm, speeds))
        if not norm(normal) or length <= 1e-12*axis_scale:
            return None
        n = scale(normal, 1/norm(normal))
        line = cross(j, n)
        if norm(line) <= 1e-10*length:
            return None  # planar, or too close to planar for this calculation
        s = sum(m*dot(n, vel)**2 for m, vel in zip(self.m, speeds))
        w = max(m*(mass-m)/mass for m in self.m)
        return Plane(scale(line, 1/norm(line)), length*s/dot(line, line),
                     4*length/(mass*diameter**2), length/(w*diameter**2), lineup)


@dataclass(frozen=True)
class Plane:
    line: Vector
    rate: float
    floor: float
    mass_floor: float
    lineup: bool


def presets():
    """Fixed inputs shared by tests, the paper and the standalone 3D lab."""
    a = (-.97000436, .24308753, 0)
    v = (.93240737, .86473146, 0)
    # Symmetry is exact. No platform-dependent sin/cos last bits in index.html.
    height = math.sqrt(3)/2
    ring = [(1, 0, 0), (-.5, height, 0), (-.5, -height, 0)]
    rate = 1/math.sqrt(math.sqrt(3))
    return {
        "tilt": dict(name="Tumbling triangle", duration=9, m=[1, 1.25, .75],
                     x=[[-1, -.55, 0], [.96, -.48, 0], [.18, 1, 0]],
                     v=[[.28, -.52, -.65], [.28, .49, -.18], [-.58, .03, .65]]),
        "pass": dict(name="Straight through", duration=8, m=[1, 1, 1],
                     x=[[-1, 0, 0], [1, 0, 0], ZERO],
                     v=[[0, -.93, 0], [0, .93, 0], [0, 0, 1.0]]),
        "eight": dict(name="Figure eight", duration=6.326, m=[1, 1, 1],
                      x=[a, scale(a, -1), ZERO], v=[scale(v, -.5), scale(v, -.5), v]),
        "ring": dict(name="Equilateral orbit", duration=8.27, m=[1, 1, 1],
                     x=ring, v=[(-rate*y, rate*x, 0) for x, y, _ in ring]),
    }


def model_for(case):
    return fm.parse({"bodies": [dict(mass=m, pos=x, vel=v)
                                for m, x, v in zip(case["m"], case["x"], case["v"], strict=True)]})


def simulate(state, duration, steps):
    if not math.isfinite(duration) or duration <= 0 or steps < 1:
        raise ValueError("duration and steps must be positive")
    dt = duration/steps
    for i in range(steps+1):
        if i:
            distance = min(map(norm, close(state.edges)))
            if dt*max(map(norm, close(state.rates))) > .05*distance or dt**2*sum(state.m) > .0025*distance**3:
                raise ValueError("step too large for this encounter, increase --steps")
            state = state.step(dt)
        yield i*dt, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--case", choices=presets(), default="tilt")
    inputs.add_argument("--input", type=Path, help="three-body JSON in the forced_motion format")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--csv", action="store_true", help="write positions, velocities and line rates")
    args = parser.parse_args()
    case = presets()[args.case]
    try:
        model = fm.parse(json.loads(args.input.read_text())) if args.input else model_for(case)
        state = State.from_model(model)
        duration = args.duration if args.duration is not None else case["duration"]
        writer = csv.writer(sys.stdout)
        if args.csv:
            writer.writerow(["t"]+[body+"_"+key for body in "ABC" for key in ("x","y","z","vx","vy","vz")]
                            + ["line_rate", "lower_bound"])
        sample = []
        for t, item in simulate(state, duration, args.steps):
            feature = item.plane()
            if feature:
                sample.append((feature.rate, feature.floor))
            if args.csv:
                x, v = item.bodies()
                writer.writerow([t]+[q for p, u in zip(x, v) for q in (*p, *u)]
                                + ([feature.rate, feature.floor] if feature else [None, None]))
        if not args.csv:
            print(f"t = {t:.6g}   |ΔE| = {abs(item.energy()-state.energy()):.3g}   "
                  f"|ΔL| = {math.dist(state.momentum(), item.momentum()):.3g}")
            for name, x, v in zip("ABC", *item.bodies()):
                print(name, "position", x, "velocity", v)
            if len(sample) == args.steps+1:
                print(f"Smallest sampled line speed / bound = {min(r/b for r, b in sample):.6g}")
            else:
                print("No reliable line of intersection for part or all of this run.")
    except (ValueError, ArithmeticError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
