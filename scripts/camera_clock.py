"""A camera where any five frames can fail but six always reveal ±1.

The integer frames and witnesses use 110 frames/time, k = 1, M = 108
and an angle error cap of 1 microradian. See docs/camera.md.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
import math
from pathlib import Path
import re

import forced_motion as fm
import spin_probe as probe

RATE = 110
FRAMES = tuple(range(-5, 6))
SIX = (-3, -2, -1, 1, 2, 3)
WEIGHTS = (1, -9, 15, -15, 9, -1)
SCALE = 44_000_000
CAP = 532_400
LEAN = Path(__file__).resolve().parents[1] / "formal" / "Camera.lean"


@dataclass(frozen=True)
class Witness:
    name: str
    first: tuple
    jerk: tuple

    def integral(self, x, order=0):
        """Integrate the half-frame jerk directly, independently of Lean's recurrence."""
        z = 2*(x+5)
        power = 3-order
        scale = (1, 6, 24)[order]
        return scale * sum(w * (max(0, z-j)**power - max(0, z-j-1)**power)
                           for j, w in enumerate(self.jerk))

    def polynomial(self, x, order=0):
        a, b, c = [y-self.integral(i-5) for i, y in enumerate(self.first)]
        # Newton interpolation of the first three values. Keep integer
        # arithmetic at the sample frames so there is no tolerance test.
        z = x+5
        diff = c-2*b+a
        if order == 0:
            term = z*(z-1)
            divisor = term//2 if isinstance(term, int) else term/2
            return a+z*(b-a)+diff*divisor+SCALE*max(0, x)**2
        if order == 1:
            return b-a+diff*(z-.5)+2*SCALE*max(0, x)
        return diff+2*SCALE*(x >= 0)

    def value(self, x, order=0):
        return self.polynomial(x, order)+self.integral(x, order)

    def jet(self, t, mirrored=False):
        """Exact construction of angle displacement, rate and curvature at t."""
        x = (-1 if mirrored else 1)*RATE*t
        value = self.value(x)/(SCALE*RATE**2)
        slope = self.value(x, 1)/(SCALE*RATE)
        curvature = self.value(x, 2)/SCALE
        if mirrored:
            return -value, slope, -curvature if t else 2-curvature
        return value, slope, curvature

    def readings(self):
        return tuple(self.value(i) for i in FRAMES)

    def state(self, t, sign, mirrored=False):
        """The +1 or −1 physical trajectory, using the post-impulse convention at zero."""
        angles = (sign*v for v in self.jet(t, mirrored))
        return probe.oriented_triangle(1+max(0, t), sign*t, int(t >= 0), sign,
                                       fm.ZERO, sign, *angles)


def integrate(witness, sign, mirrored=False, steps=4):
    """Reintegrate continuous background forces on each half-frame interval."""
    pos, vel, _ = witness.state(0, sign, mirrored)
    base = fm.Model(tuple(fm.Body(1/3, x, u) for x, u in zip(pos, vel)))
    angles = {0: probe.angle(pos)}
    for side in (-1, 1):
        pos, vel, _ = witness.state(0, sign, mirrored)
        if side < 0:
            vel = (vel[0], (0, 0, sign), vel[2])
        for half in range(10):
            start = side*half/(2*RATE)

            def background(dt):
                x, u, a = witness.state(start+dt, sign, mirrored)
                gravity = fm.accelerations(base, x, u)
                return tuple(tuple(v-g for v, g in zip(row, grav)) for row, grav in zip(a, gravity))

            model = fm.Model(tuple(fm.Body(1/3, x, u) for x, u in zip(pos, vel)))
            pos, vel = fm.simulate_state(model, 1/(2*RATE), steps, background, backward=side < 0)
            if half % 2:
                angles[side*((half+1)//2)] = probe.angle(pos)
    return angles


def witnesses():
    """Use the literal integer data checked in Camera.lean, without running Lean."""
    source = LEAN.read_text(encoding="utf-8")
    entries = re.findall(r"def ([A-E]) : Witness := ⟨([0-9,\s\-\[\]]+)⟩", source)
    if [name for name, _ in entries] != list("ABCDE"):
        raise ValueError("missing camera witness")
    result = []
    for name, numbers in entries:
        a, b, c, jerk = json.loads("["+numbers+"]")
        if (len(jerk) != 20 or max(map(abs, jerk)) > 900_000 or
                max(map(abs, (a, b, c))) > SCALE):
            raise ValueError("invalid camera witness")
        result.append(Witness(name, (a, b, c), tuple(jerk)))
    return result


def examples():
    """All hidden-angle candidates, in integer units of Δ²/SCALE."""
    result = {}
    for witness in witnesses():
        values = witness.readings()
        result[witness.name] = values
        result[witness.name+"′"] = tuple(-v for v in reversed(values))
    return result


def hides(values, frames):
    return all(abs(values[i+5]) <= CAP for i in frames)


def six_estimate(angles, hz=RATE, kick=1):
    if len(angles) != 6 or not all(map(math.isfinite, angles)) or kick == 0:
        raise ValueError("six angles in time order and a nonzero kick are required")
    return math.fsum(c*y for c, y in zip(WEIGHTS, angles)) * hz**2/(12*kick)


def six_bound(hz=RATE):
    """Exact bound at k=1, M=108 and one microradian."""
    return Fraction(23*108, 24*hz)+Fraction(25*hz**2, 6*10**6)


def comparison(hz, air, sign):
    four = probe.fixed_rate(1, 1e-6, probe.JERK, hz)
    estimate = four.estimate(probe.readings(four, sign, air))
    angles = [probe.angle(probe.positions(i/hz, sign, 1, air)) for i in SIX]
    return estimate, four.error, six_estimate(angles, hz), float(six_bound(hz))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, nargs=5, default=[-2, -1, 0, 1, 2],
                        help="five frame indices from -5 to +5")
    args = parser.parse_args()
    if len(set(args.frames)) != 5 or not set(args.frames).issubset(FRAMES):
        parser.error("choose five distinct indices from -5 to +5")
    rows = examples()
    if not all(any(hides(v, subset) for v in rows.values()) for subset in combinations(FRAMES, 5)):
        raise ArithmeticError("uncovered five-frame selection")
    print("All 462 five-frame choices can report a constant 90° for opposite unit spins.")
    name, row = next((name, v) for name, v in rows.items() if hides(v, args.frames))
    print(f"Witness {name}. True angle offsets for the +1 trial in µrad. Reverse signs for −1.")
    for i in args.frames:
        print(f"  frame {i:+d}  {row[i+5]/CAP:+.8f}")
    witness = next(r for r in witnesses() if r.name == name[0])
    errors = []
    for sign in (1, -1):
        readings = integrate(witness, sign, len(name) > 1)
        errors.extend(abs(readings[i]-math.pi/2-sign*row[i+5]/CAP*1e-6) for i in FRAMES)
    print(f"Max deviation after independent Newtonian integration = {max(errors):.3g} rad")
    print(f"Six frames {SIX} have error ≤ {six_bound()} < 1. The sign is guaranteed for ±1.")
    for hz in (110, 114):
        for air in (False, True):
            a, b, c, d = comparison(hz, air, 1)
            print(f"{hz}  {'air' if air else 'vacuum':6}  four {a:.6f} ± {b:.6f}    six {c:.6f} ± {d:.6f}")


if __name__ == "__main__":
    main()
