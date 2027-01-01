"""Measure the spin and bob of a Newtonian triangle from signed crossings.

G, total inner mass and side length are one. Compare an imposed constant
linear tide with a freely moving fourth mass initially on the spin axis.
Only the two measured return times enter the inference.
"""

from dataclasses import dataclass
from math import dist, isfinite, sqrt, tau

import forced_motion as fm

RADIUS = 10.
WINDOW = 6.75


def infer(spin_period, bob_period):
    """Return the inferred axial tide in inverse time squared."""
    if not all(isfinite(t) and t > 0 for t in (spin_period, bob_period)):
        raise ValueError("both return times must be positive and finite")
    return ((tau/spin_period)**2 - (tau/bob_period)**2)/3


@dataclass(frozen=True)
class Reading:
    spin_period: float
    bob_period: float
    tide_at_bob: float

    @property
    def estimate(self):
        return infer(self.spin_period, self.bob_period)


def launch(q, speed, moving):
    """Set the spin to balance the exact horizontal gravity at launch."""
    if not isfinite(q) or q < 0 or (moving and q == 0):
        raise ValueError("need a nonnegative tide and positive fourth mass if present")
    if not isfinite(speed) or speed <= 0:
        raise ValueError("the vertical speed must be positive and finite")
    mass = q*RADIUS**3
    horizontal = mass/(RADIUS**2 + 1/3)**1.5 if moving else q
    spin = sqrt(1 + horizontal)
    y = 1/sqrt(3)
    points = [(0., y), (-.5, -y/2), (.5, -y/2)]
    bodies = [fm.Body(1/3, (x,y,0.), (-spin*y, spin*x, speed if i == 0 else 0.))
              for i,(x,y) in enumerate(points)]
    if moving:
        bodies.append(fm.Body(mass, (0.,0.,RADIUS), fm.ZERO))
    return fm.Model(tuple(bodies))


def measure(q, *, speed=1e-4, steps=512, moving=False):
    """First upward returns of (C−B)_y and (A−B)_z within a fixed window.

    Linear interpolation uses two adjacent position samples. For a moving
    source, tide_at_bob is M/R(t)^3 at the vertical crossing and serves as
    a reference strength only, not as a coefficient in the integration.
    """
    if type(steps) is not int or steps < 32:
        raise ValueError("use at least 32 steps")
    model = launch(q, speed, moving)
    h = WINDOW/steps

    def imposed(t, positions, velocities):
        return [(-q*x, -q*y, 2*q*z) for x,y,z in positions]

    periods = [None, None]
    old = (0., 0.)
    tide_at_bob = q
    for j in range(steps):
        pos, vel = fm.simulate_state(model, h, 1, feedback=None if moving else imposed)
        a,b,c = pos[:3]
        signals = (c[1]-b[1], a[2]-b[2])
        for k, (before, after) in enumerate(zip(old, signals)):
            if periods[k] is None and before < 0 <= after:
                fraction = -before/(after-before)
                periods[k] = h*(j+fraction)
                if moving and k == 1:
                    at_crossing = [tuple(x+fraction*(y-x) for x,y in zip(body.pos, p))
                                   for body,p in zip(model.bodies, pos)]
                    center = tuple(sum(row)/3 for row in zip(*at_crossing[:3]))
                    tide_at_bob = model.bodies[3].mass/dist(center, at_crossing[3])**3
        if None not in periods:
            return Reading(*periods, tide_at_bob)
        model = fm.Model(tuple(fm.Body(body.mass, p, v)
                               for body,p,v in zip(model.bodies, pos, vel)))
        old = signals
    raise ValueError("no complete pair of upward returns within the observation window")


def main():
    print("Fixed observation window 6.75. Moving source starts at (0,0,10) at rest.")
    print("field   q_launch   upward_speed  steps   spin_return   bob_return    inferred_q     q_at_bob")
    for q,speed,moving in [(0.,1e-4,False), (.01,1e-4,False), (.02,1e-4,False),
                           (.01,.01,False), (.01,1e-4,True)]:
        for n in (256,512):
            r = measure(q, speed=speed, steps=n, moving=moving)
            field = "moving" if moving else "fixed"
            print(f"{field:6}  {q:8.4f}    {speed:10.4g}   {n:4}   {r.spin_period:.8f}    "
                  f"{r.bob_period:.8f}   {r.estimate: .10f}   {r.tide_at_bob:.8f}")


if __name__ == "__main__":
    main()
