"""Hide the range difference between two opposite spins with small accelerations.

The two motions start with the same triangle and different velocities. At each
time, force their squared side lengths to the mean of the two unforced values.
Second-order time derivatives give the required control without differencing.
"""

from dataclasses import dataclass
import math

import forced_motion as fm


ROOT3 = math.sqrt(3)
POSITIONS = ((0, 0, 0), (1, 0, 0), (0.5, ROOT3 / 2, 0))
EDGES = ((0, 1), (1, 2), (2, 0))
W = tuple((ROOT3 * x / 20, 3 * y / 20, 0) for x, y in [(-1, -1), (-1, 1), (1, 1)])


def model(spin):
    bodies = []
    for i, ((x, y, _), mass) in enumerate(zip(POSITIONS, (1, 4, 1))):
        bodies.append(fm.Body(mass, (x, y, 0), (-spin * y, spin * x, int(i == 2))))
    return fm.Model(tuple(bodies))


@dataclass(frozen=True)
class Jet:
    """Value, first derivative and second derivative with respect to time."""
    x: float
    d: float = 0
    dd: float = 0

    def __add__(self, b):
        if not isinstance(b, Jet):
            b = Jet(b)
        return Jet(self.x + b.x, self.d + b.d, self.dd + b.dd)

    __radd__ = __add__

    def __neg__(self):
        return Jet(-self.x, -self.d, -self.dd)

    def __sub__(self, b):
        return self + (-b)

    def __mul__(self, b):
        if not isinstance(b, Jet):
            b = Jet(b)
        return Jet(self.x * b.x, self.d * b.x + self.x * b.d,
                   self.dd * b.x + 2 * self.d * b.d + self.x * b.dd)

    __rmul__ = __mul__

    def __truediv__(self, b):
        if not isinstance(b, Jet):
            b = Jet(b)
        x = self.x / b.x
        d = (self.d - x * b.d) / b.x
        return Jet(x, d, (self.dd - 2 * d * b.d - x * b.dd) / b.x)

    def sqrt(self):
        x = math.sqrt(self.x)
        d = self.d / (2 * x)
        return Jet(x, d, (self.dd - 2 * d * d) / (2 * x))


def nominal(system, time, steps):
    """Construct time jets along the unforced trajectory."""
    p, v = fm.simulate_state(system, time, steps)
    acc = fm.accelerations(system, p, v)
    return tuple(tuple(Jet(*xyz) for xyz in zip(*rows)) for rows in zip(p, v, acc))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def along(origin, direction, scale):
    return tuple(x + scale * u for x, u in zip(origin, direction))


def unit(v):
    length = dot(v, v).sqrt()
    return tuple(x / length for x in v)


def squared(triangle):
    edges = (along(triangle[j], triangle[i], -1) for i, j in EDGES)
    return tuple(dot(r, r) for r in edges)


def paired_squared(paths):
    return zip(*map(squared, paths))


def reconstruct(triangle, target):
    """Keep A and the oriented frame of ABC, replacing only its side lengths."""
    a, b, c = triangle
    e = unit(along(b, a, -1))
    ac = along(c, a, -1)
    f = unit(along(ac, e, -dot(ac, e)))
    ab2, bc2, ca2 = target
    length = ab2.sqrt()
    x = (ab2 + ca2 - bc2) / (2 * length)
    y = (ca2 - x * x).sqrt()
    return a, along(a, e, length), along(along(a, e, x), f, y)


@dataclass(frozen=True)
class Trial:
    nominal: tuple
    masked: tuple
    control: tuple


def trials(time, steps=128):
    """Return the positive and negative spins at one time near zero."""
    systems = (model(1), model(-1))
    paths = [nominal(system, time, steps) for system in systems]
    target = tuple((p + q) / 2 for p, q in paired_squared(paths))
    t = Jet(time, 1)
    result = []
    for spin, system, path in zip((1, -1), systems, paths):
        # Cancel the leading fifth-order gap before imposing the exact lengths.
        scale = -spin * t * t * t * t * t / 2
        adjusted = tuple(along(row, w, scale) for row, w in zip(path, W))
        z = reconstruct(adjusted, target)
        p = tuple(tuple(x.x for x in row) for row in z)
        v = tuple(tuple(x.d for x in row) for row in z)
        g = fm.accelerations(system, p, v)
        control = tuple(tuple(x.dd - a for x, a in zip(row, gravity)) for row, gravity in zip(z, g))
        result.append(Trial(path, z, control))
    return tuple(result)


def summary(time, steps=128):
    """Peak over bodies and spins at this instant, then the two maximum edge gaps."""
    pair = trials(time, steps)
    peak = max(math.hypot(*u) for trial in pair for u in trial.control)
    before = max(abs(p.x - q.x) for p, q in paired_squared(t.nominal for t in pair))
    after = max(abs(p.x - q.x) for p, q in paired_squared(t.masked for t in pair))
    return peak / (ROOT3 * time**3), before, after


if __name__ == "__main__":
    print("time     peak |u|/(√3 t³)   max squared gap   masked gap")
    for time in (0.08, 0.04, 0.02, 0.01, 0.005):
        ratio, before, after = summary(time)
        print(f"{time:.3f}    {ratio:14.9f}   {before:15.6e}   {after:10.3e}")
