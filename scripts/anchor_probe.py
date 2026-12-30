"""Recover velocities in 3D with two simultaneous radial kicks.

The observer uses only squared ranges, initial rates and six curvature jumps.
See docs/pulse-physics.md. This is an exact-data example, not a noisy solver.
"""

import argparse
from itertools import combinations
import math

import forced_motion as fm
from range_snapshot import _dot, _solve_for


RAYS = (1, 2, 3)
KICKS = (1.0, .4, 0.0)


def difference(x, y):
    return tuple(a-b for a, b in zip(x, y))


def reconstruct(n, links, jumps, kicks=KICKS):
    """Return (relative position, relative velocity) in the frozen anchor basis.

    links[i,j] = (s,s') just before the push for i < 4 and i < j.
    jumps[i,j] = right minus left s'' on the six anchor links.
    kicks gives the three signed fractional increments relative to point 0.
    """
    if type(n) is not int or n < 4 or len(links) != 4*n-10 or len(jumps) != 6:
        raise ValueError("expected four anchors, 4n−10 links and six jumps")
    if len(kicks) != 3 or len(set(kicks)) < 3 or not all(map(math.isfinite, kicks)):
        raise ValueError("need three distinct finite kick rates including any zero rate")
    for i in range(4):
        for j in range(i+1, n):
            row = links.get((i, j))
            if (not isinstance(row, (tuple, list)) or len(row) != 2 or
                    not all(isinstance(x, (int, float)) and math.isfinite(x) for x in row)
                    or row[0] <= 0):
                raise ValueError(f"invalid or missing squared range and rate for {(i,j)}")
            if j < 4 and not math.isfinite(jumps.get((i, j), math.nan)):
                raise ValueError(f"invalid or missing jump for {(i,j)}")

    def product(i, j, order):
        def read(a, b):
            if a == b:
                return 0.0
            key = min(a, b), max(a, b)
            return jumps[key] if order == 2 else links[key][order]
        return (read(0, i)+read(0, j)-read(i, j))/2

    gram = [[product(i, j, 0) for j in RAYS] for i in RAYS]
    solve = _solve_for(gram)
    k = dict(zip(RAYS, kicks))
    # P_i is the ith ray vector and U_i its pre-kick velocity.
    # c_i P_i is the unknown radial jump in its ordinary acceleration.
    c, mixed = {}, {}
    for i in RAYS:
        length, rate = links[0, i]
        c[i] = (jumps[0, i]-2*k[i]*rate)/(2*length)-k[i]**2
        mixed[i, i] = rate/2
    for i, j in combinations(RAYS, 2):
        rate = product(i, j, 1)
        jump = product(i, j, 2) - (c[i]+c[j]+2*k[i]*k[j])*product(i, j, 0)
        mixed[i, j] = (2*k[i]*rate-jump)/(2*(k[i]-k[j]))  # U_i · P_j
        mixed[j, i] = rate-mixed[i, j]

    rows = [(fm.ZERO, fm.ZERO)]
    for i in range(1, n):
        pos = solve([product(i, j, 0) for j in RAYS])
        if i in RAYS:
            proj = [mixed[i, j] for j in RAYS]
        else:
            proj = [product(i, j, 1)-_dot(pos, [mixed[j, l] for l in RAYS]) for j in RAYS]
        vel = solve(proj)
        if not all(map(math.isfinite, (*pos, *vel))):
            raise ValueError("ill-conditioned or nonfinite reconstruction")
        if i > 3:
            g = [product(i, j, 0) for j in RAYS]
            measured = links[0, i]
            predicted = _dot(pos, g), 2*_dot(vel, g)
            if not all(math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-8)
                       for a, b in zip(measured, predicted)):
                raise ValueError(f"inconsistent anchor observations for body {i}")
        rows.append((tuple(pos), tuple(vel)))
    return rows


def observe(model, kicks=KICKS):
    """Generate noiseless observations from the Cartesian equations of motion."""
    p, v = zip(*((body.pos, body.vel) for body in model.bodies))
    after = list(v)
    for i, k in zip(RAYS, kicks):
        after[i] = tuple(u+k*x for u, x in zip(v[i], difference(p[i], p[0])))
    left, right = (fm.accelerations(model, p, speeds) for speeds in (v, after))
    links, jumps = {}, {}
    for i in range(4):
        for j in range(i+1, len(p)):
            edge, pre = difference(p[i], p[j]), difference(v[i], v[j])
            links[i, j] = _dot(edge, edge), 2*_dot(edge, pre)
            if j < 4:
                post = difference(after[i], after[j])
                acc = difference(difference(right[i], right[j]), difference(left[i], left[j]))
                jumps[i, j] = 2*(_dot(post, post)-_dot(pre, pre)+_dot(edge, acc))
    return links, jumps


def demo_model(n):
    points = [(1, 2, 1), (2, 2, 1), (1.5, 3, 1), (.5, 2.5, 2)]
    points.extend((3+math.cos(i), 2+math.sin(i), i/8) for i in range(4, n))
    bodies = tuple(fm.Body(1/n, pos, (math.cos(i), math.sin(i/7), math.sin(i)),
                           drag=.01*(1+i%12), lift=.03) for i, pos in enumerate(points))
    return fm.Model(bodies, wind=(.32, 0, 0), shear=.15, offset=1.2, gradient=(.1, 0, -.2))


def errors(model, states):
    """Check reconstructed coordinates after restoring the actual basis."""
    origin = model.bodies[0]
    axes = [difference(model.bodies[j].pos, origin.pos) for j in RAYS]
    for body, (x, u) in zip(model.bodies, states):
        for coords, actual in [(x, difference(body.pos, origin.pos)), (u, difference(body.vel, origin.vel))]:
            yield math.dist([_dot(coords, row) for row in zip(*axes)], actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int, nargs="?", default=6)
    args = parser.parse_args()
    if not 4 <= args.n <= 200:
        parser.error("the small gravity demo uses 4 to 200 bodies")
    model = demo_model(args.n)
    links, jumps = observe(model)
    states = reconstruct(args.n, links, jumps)
    print(f"{args.n} bodies, {len(links)} links, {len(jumps)} curvature jumps, 2 pushed bodies.")
    print(f"Maximum position or velocity error after alignment = {max(errors(model, states)):.3e}")
