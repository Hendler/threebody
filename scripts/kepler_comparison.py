"""Jacobi Kepler splitting for the bound satellite experiment.

Laskar & Robutel's SABA1 (Strang), SABA2 and SABA3, with no corrector.
See docs/kepler-comparison.md. Each drift solves two elliptic Kepler
problems. Each kick evaluates the remaining gravitational acceleration.
"""

from math import cos, dist, hypot, isfinite, sin, sqrt

from fitted_orbit import satellite
from triangle import add, cross, dot, scale, sub

METRES = 1_000_000_000  # Same length unit as the satellite experiment.
# Time and strength of each kick within a unit macrostep.
RULES = {
    "Strang": ((.5, 1.),),
    "SABA2": ((.5-sqrt(3)/6, .5), (.5+sqrt(3)/6, .5)),
    "SABA3": ((.5-sqrt(15)/10, 5/18), (.5, 4/9), (.5+sqrt(15)/10, 5/18)),
}


def _kepler(mu, r, v, dt):
    """Elliptic f and g propagation, using the increment of eccentric anomaly."""
    length = hypot(*r)
    if not (mu > 0 and length > 0 and hypot(*cross(r, v)) > 0):
        raise ValueError("expected positive mass and a nonradial orbit")
    inverse = 2/length-dot(v, v)/mu
    if not inverse > 0:
        raise ValueError("Kepler drift requires a bound orbit")
    a = 1/inverse
    mean_rate = sqrt(mu/a**3)
    c = 1-length/a
    s = dot(r, v)/sqrt(mu*a)
    if not hypot(c, s) < 1:
        raise ValueError("Kepler drift could not resolve a regular ellipse")
    mean = mean_rate*dt
    # Newton solves z - c sin(z) + s (1-cos(z)) = mean. For e < 1
    # the derivative is positive and the correction to mean is at most 2.
    low, high = mean-2, mean+2
    z = mean
    for _ in range(48):
        residual = z-mean-c*sin(z)+2*s*sin(z/2)**2
        derivative = 1-c*cos(z)+s*sin(z)
        if not derivative > 0:
            raise ArithmeticError("degenerate Kepler anomaly")
        delta = residual/derivative
        if abs(delta) <= 4e-16*max(1., abs(z)):
            z -= delta
            break
        if residual > 0:
            high = z
        else:
            low = z
        trial = z-delta
        z = trial if low < trial < high else (low+high)/2
    else:
        raise ArithmeticError("Kepler anomaly failed to converge")
    d = 2*a*sin(z/2)**2
    position = add(scale(r, 1-d/length), scale(v, dt+(sin(z)-z)/mean_rate))
    end = hypot(*position)
    if not end > 0:
        raise ArithmeticError("Kepler drift reached zero separation")
    velocity = add(scale(r, -sqrt(mu*a)*sin(z)/(length*end)), scale(v, 1-d/end))
    return position, velocity


def _force(r):
    length = hypot(*r)
    if not (length > 0 and isfinite(length)):
        raise ValueError("invalid separation at a perturbation kick")
    return scale(r, length**-3)


def _kick(m, r, y):
    """Correction to the inner and outer Kepler accelerations in Jacobi vectors."""
    a, b, c = m
    p, q = b/(b+c), c/(b+c)
    ab = _force(add(y, scale(r, q)))
    ac = _force(sub(y, scale(r, p)))
    inner = scale(sub(ac, ab), a)
    outer = scale(sub(_force(y), add(scale(ab, p), scale(ac, q))), a+b+c)
    return inner, outer


def propagate(case, steps, method="SABA3", *, all_edges=False):
    """Return the final moon-minus-planet position vector in simulation units.

    'steps' is a kick budget. Use as many whole macrosteps as fit, adjusting
    their duration so all comparisons reach the same physical time.
    """
    nodes = RULES[method]
    if type(steps) is not int or steps < len(nodes):
        raise ValueError("need a positive kick budget covering a whole macrostep")
    count = steps//len(nodes)
    h = case["duration"]/count
    a, b, c = m = case["m"]
    if not all(isfinite(t) and t > 0 for t in (*m, h)):
        raise ValueError("expected positive finite masses and duration")

    def jacobi(row):
        x, planet, moon = row
        center = add(scale(planet, b/(b+c)), scale(moon, c/(b+c)))
        return sub(moon, planet), sub(x, center)

    r, y = jacobi(case["x"])
    u, w = jacobi(case["v"])
    # Adjacent end and start drifts combine into one paired solve.
    tail = 0.
    for _ in range(count):
        previous = 0.
        for node, weight in nodes:
            dt = (tail+node-previous)*h
            r, u = _kepler(b+c, r, u, dt)
            y, w = _kepler(a+b+c, y, w, dt)
            inner, outer = _kick(m, r, y)
            u = add(u, scale(inner, weight*h))
            w = add(w, scale(outer, weight*h))
            previous, tail = node, 0.
        tail = 1-previous
    r, _ = _kepler(b+c, r, u, tail*h)
    y, _ = _kepler(a+b+c, y, w, tail*h)
    if all_edges:
        return r, sub(y,scale(r,b/(b+c))), sub(scale(r,-c/(b+c)),y)
    return r


def miss(eccentricity, steps, ref, method="SABA3"):
    """Metres of inner relative-position error after one nominal period."""
    case = satellite(eccentricity=eccentricity)
    return METRES*dist(propagate(case, steps, method), ref)
