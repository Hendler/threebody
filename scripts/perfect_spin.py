"""Opposite constant spins that keep all distances identical during a real push.

Uses a deliberately controlled system. Both trials use the same feedback law.
Independent RK4 integration checks the exact trajectories used in the browser.
"""

from dataclasses import replace
from itertools import combinations
import math

import forced_motion as fm
from spin_probe import FINITE_JERK, radial_push


KICK = 1.0
DURATION = 0.020
HALF = DURATION/2
SPEED = FINITE_JERK*HALF/KICK


def exact(time, spin):
    """A is at the origin, C follows the unit circle, and AB grows radially."""
    active = max(0.0, min(DURATION, time+HALF))
    rate = math.sqrt(KICK/DURATION)
    length = math.cosh(rate*active)
    radial = rate*math.sinh(rate*active)
    length += radial*max(0.0, time-HALF)
    w = spin*SPEED
    c, s = math.cos(w*time), math.sin(w*time)
    pos = (fm.ZERO, (length*c, 0, length*s), (-s, 0, c))
    vel = (fm.ZERO, (radial*c-w*length*s, 0, radial*s+w*length*c), (-w*c, 0, -w*s))
    return pos, vel


def integrate(time, spin, step=1/256):
    """Integrate the same continuous background forces for either spin sign."""
    p, v = exact(-HALF, spin)
    model = fm.Model(tuple(fm.Body(1/3, x, u) for x, u in zip(p, v)))
    push = radial_push(KICK, DURATION)

    def control(t, pos, vel):
        # A stays fixed. Cancel mutual gravity and apply a central force
        # plus a tangential term that holds B's angular speed constant.
        gravity = fm.accelerations(model, pos, vel)
        b, c = pos[1:]
        speed = vel[1]
        beta = sum(x*u for x,u in zip(b, speed))/sum(x*x for x in b)
        field = (fm.ZERO,
                 tuple(-SPEED**2*x + 2*beta*(u-beta*x) for x, u in zip(b, speed)),
                 tuple(-SPEED**2*x for x in c))
        return tuple(tuple(x-g for x,g in zip(row, grav)) for row, grav in zip(field, gravity))

    def driven(t, pos, vel):
        return tuple(tuple(x+y for x,y in zip(left, right))
                     for left, right in zip(control(t, pos, vel), push(t, pos, vel)))

    elapsed = time+HALF
    if elapsed <= 0:
        return fm.simulate_state(model, -elapsed, max(1, math.ceil(-elapsed/step)),
                                 backward=True, feedback=control)
    pos, vel = fm.simulate_state(model, min(elapsed, DURATION), 16, feedback=driven)
    if elapsed <= DURATION:
        return pos, vel
    next_bodies = tuple(replace(b, pos=x, vel=u) for b, x, u in zip(model.bodies, pos, vel))
    return fm.simulate_state(fm.Model(next_bodies), elapsed-DURATION,
                             math.ceil((elapsed-DURATION)/step), feedback=control)


def sides(points):
    return tuple(math.dist(x, y) for x, y in combinations(points, 2))


if __name__ == "__main__":
    print(f"Controlled spins ±{SPEED:g} rad/time, pulse width {DURATION:g}, k = {KICK:g}.")
    print("time       AB           AC           BC       largest gap")
    for t in (-0.75, -HALF, 0, HALF, 0.375, 0.75):
        a, b = (sides(integrate(t, sign)[0]) for sign in (1, -1))
        gap = max(abs(x-y) for x, y in zip(a, b))
        print(f"{t:+.3f}   {a[0]:.8f}   {a[1]:.8f}   {a[2]:.8f}   {gap:.2e}")
