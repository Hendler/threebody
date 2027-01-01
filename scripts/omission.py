"""First-day error from omitting mutual gravity among the seven extra planets.

The calculation uses only starting data. All operations after parsing are
exact rational or integer operations. See docs/omission.md for the proof.
"""

from fractions import Fraction as Q
from math import isqrt
import json

from planet_check import DATA, BODIES, GM, SOURCES

# Upper bounds in km^3/s^2 for both sets of gravitational parameters.
MU = (398601, 4903, 132712440042, 22032, 324859, 42829, 126712765, 37940586, 5794557, 6836528)
# Radii around straight, uniformly moving paths in km, not physical radii.
RADII = (30000, 50000) + (500000,)*8
T = 86400
L_CAP = Q(7, 10**11)
B_CAP = Q(5, 10**10)
E_CAP = Q(16, 10**19)


def squared(v):
    return sum(x*x for x in v)


def distance_floor(a, b, duration):
    """Floor of the closest distance between two straight extrapolations."""
    diff = [x-y for x, y in zip(a, b, strict=True)]
    r, v = diff[:3], diff[3:]
    vv = squared(v)
    time = min(duration, max(0, -sum(x*y for x, y in zip(r, v))/vv)) if vv else 0
    return isqrt(int(squared([x+time*y for x, y in zip(r, v)])))


def constants(states, duration=T):
    if len(states) != len(MU) or any(len(s) != 6 for s in states):
        raise ValueError("expected ten positions and velocities")
    states = [[Q(v) for v in s] for s in states]
    stiffness, omitted, coupling = Q(0), Q(0), Q(0)
    for i, a in enumerate(states):
        force, lipschitz, missing, external = Q(0), Q(0), Q(0), Q(0)
        for j, b in enumerate(states):
            if i == j:
                continue
            d = distance_floor(a, b, duration) - RADII[i] - RADII[j]
            if d <= 0:
                raise ValueError("two enclosures overlap")
            force += Q(MU[j], d**2)
            if i >= 3 and j >= 3:
                missing += Q(MU[j], d**2)
            else:
                lipschitz += Q(4*MU[j], d**3)
            if i < 3 <= j:
                external += Q(2*MU[j], d**3)
        if force*duration**2 >= 2*RADII[i]:
            raise ValueError("acceleration bound does not keep " + BODIES[i] + " inside")
        stiffness = max(stiffness, lipschitz)
        omitted = max(omitted, missing)
        coupling = max(coupling, external)
    return stiffness, omitted, coupling


def micrometres(stiffness, omitted, coupling, duration=T):
    h = duration**2
    if stiffness*h >= 12:
        raise ValueError("interval too long for this estimate")
    return 10**9 * 30*coupling*omitted*h*h / ((12-stiffness*h)*(30-stiffness*h))


def check():
    data = json.loads(DATA.read_text(encoding="utf-8"), parse_float=Q)
    if data["bodies"] != list(BODIES):
        raise ValueError("wrong body order")
    limits = (L_CAP, B_CAP, E_CAP)
    results = {}
    for source in SOURCES:
        if not all(0 < m <= cap for m, cap in zip(GM[source], MU, strict=True)):
            raise ValueError("mass bound failed")
        for month in range(1, 13):
            name = f"2024-{month:02}"
            bounds = constants(data[source][name])
            if any(x > cap for x, cap in zip(bounds, limits, strict=True)):
                raise ValueError(f"check {source} {name}")
            results[source, name] = micrometres(*bounds)
    return results


if __name__ == "__main__":
    estimates = check()
    print(f"Verified {len(estimates)} starting states. Newtonian point masses only.")
    print(f"Largest separate upper bound {float(max(estimates.values())):.6f} micrometres")
    print(f"Common upper bound {float(micrometres(L_CAP, B_CAP, E_CAP)):.6f} micrometres")
    print("Only the effect of dropping 21 links during the first 86400 seconds is bounded.")
