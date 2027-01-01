"""Two-arrow Hermite with a separate force-curve fit for each edge. G = 1.

Run this file to reproduce docs/fitted-orbit.md. No third-party libraries.
"""

from math import dist, hypot, isfinite, pi, sin, sinh, sqrt, tan, tanh
import argparse

import forced_motion as fm
import triangle as tr


def _combine(m, pulls, pairs=tr.PAIRS[:2]):
    """Convert three directed pair pulls to the two relative accelerations."""
    return tuple(tuple(m[i]*(b+c)-(m[j]+m[k])*a
                       for a, b, c in zip(pulls[i], pulls[j], pulls[k]))
                 for i, (j, k) in enumerate(pairs))


def _sample(m, x, v, fitted):
    edges, rates = tr.close(x), tr.close(v)
    lengths = tuple(hypot(*edge) for edge in edges)
    if not min(lengths) > 0 or not all(map(isfinite, lengths)):
        raise ValueError("pair collision or nonfinite separation")
    inverse = tuple(r**-3 for r in lengths)
    forces = [tr.scale(edge, factor) for edge, factor in zip(edges, inverse)]
    acc = _combine(m, forces, tr.PAIRS) if fitted else (None,)*3
    result = []
    for r, u, a, f, inv in zip(edges, rates, acc, forces, inverse):
        rr = tr.dot(r, r)
        radial = tr.dot(r, u)/rr
        jerk = tuple(inv*(w-3*radial*y) for y, w in zip(r, u))
        # Signed squared frequency that minimizes |F'' + k F|.
        k = (3*tr.dot(u, u)+2*tr.dot(r, a))/rr-9*radial**2 if fitted else 0.
        result.append((f, jerk, k))
    return result


def _weights(s):
    """s = h² k may be negative. Power series avoid cancellation at zero."""
    if not isfinite(s) or abs(s) >= pi*pi:
        raise ValueError("unresolved fitted frequency, reduce the step")
    if abs(s) < .001:
        return (1-s*(1/6-s*(1/120-s/5040)),
                .5-s*(1/24-s*(1/720-s/40320)),
                1/6-s*(1/120-s*(1/5040-s/362880)),
                1/12+s*(1/720+s*(1/30240+s/1209600)))
    z = sqrt(abs(s))
    wave, slope = (sin, tan) if s > 0 else (sinh, tanh)
    sinc = wave(z)/z
    return sinc, 2*(wave(z/2)/z)**2, (1-sinc)/s, (1-z/(2*slope(z/2)))/s


def _update(m, x, v, h, dx, dv, correct=False):
    vp = tr.shift(v, _combine(m, dv), h)
    if correct:
        v = tuple(tuple((p+q)/2 for p, q in zip(i, j)) for i, j in zip(v, vp))
    return tr.shift(tr.shift(x, v, h), _combine(m, dx), h*h), vp


def _step(m, x, v, h, sample, fitted):
    dx, dv = [], []
    for f, j, k in sample:
        s, c, d, _ = _weights(h*h*k)
        dx.append(tuple(c*a+h*d*b for a, b in zip(f, j)))
        dv.append(tuple(s*a+h*c*b for a, b in zip(f, j)))
    xp, vp = _update(m, x, v, h, dx, dv)
    end = _sample(m, xp, vp, fitted)
    dx, dv = [], []
    for (f, j, k), (g, j1, t) in zip(sample, end):
        beta = _weights(h*h*(k+t)/2)[3]
        dx.append(tuple(beta*(a-b) for a, b in zip(f, g)))
        dv.append(tuple((a+b)/2+h*beta*(c-d) for a, b, c, d in zip(f, g, j, j1)))
    return *_update(m, x, v, h, dx, dv, correct=True), end


def integrate(start, duration, steps, method="fitted"):
    """Fixed-step relative motion. As with Hermite, check by refining the grid."""
    if type(steps) is not int or steps < 1 or not isfinite(duration) or duration <= 0:
        raise ValueError("expected positive duration and integer step count")
    if method not in ("fitted", "hermite", "sixth"):
        raise ValueError("unknown integration method")
    m, x, v = start.m, start.edges, start.rates
    h, fitted = duration/steps, method == "fitted"
    sample = _sample(m, x, v, fitted)
    if method == "sixth":
        # One backward fourth-order step provides the extra history.
        x0, v0, _ = _step(m, x, v, -h, sample, False)
        old = _sample(m, x0, v0, False)
    for _ in range(steps):
        if method == "sixth":
            xp, vp = _three_points(m, x, v, h, old, sample)
            end = _sample(m, xp, vp, False)
            x, v = _three_points(m, x, v, h, old, sample, end)
            old, sample = sample, end
        else:
            x, v, sample = _step(m, x, v, h, sample, fitted)
    return tr.State(m, x, v, tr.add(start.origin, tr.scale(start.velocity, duration)),
                    start.velocity)


# Baselines and independent reference for the paper.
def _three_points(m, x, v, h, *samples):
    """Integrate the Hermite polynomial through nodes -1,0 or -1,0,1."""
    if len(samples) == 2:
        cx = (7/20, 3/20, 2/15, 23/60)
        cv = (3/2, -1/2, 7/12, 17/12)
    else:
        cx = (37/1680, 11/30, 187/1680, 1/168, 19/210, -2/105)
        cv = (11/240, 8/15, 101/240, 1/80, 1/6, -13/240)
    dx, dv = [], []
    for nodes in zip(*samples):
        f, j, _ = zip(*nodes)
        data = (*f, *(tr.scale(u, h) for u in j))
        dx.append(tuple(tr.dot(cx, col) for col in zip(*data)))
        dv.append(tuple(tr.dot(cv, col) for col in zip(*data)))
    return _update(m, x, v, h, dx, dv)


def reference(case, steps, order=18):
    """Cartesian Taylor series from scratch, without fitting or Hermite weights."""
    h = case["duration"]/steps
    m, x, v = case["m"], case["x"], case["v"]
    for _ in range(steps):
        q = [x, v]
        series = [([], [], []) for _ in range(3)]
        for n in range(order-1):
            acc = [[0., 0., 0.] for _ in x]
            for (i, j), (r, s, f) in zip(((0, 1), (0, 2), (1, 2)), series):
                r.append(tr.sub(q[n][j], q[n][i]))
                s.append(sum(tr.dot(r[k], r[n-k]) for k in range(n+1)))
                # For f=s^(-3/2) use 2 s f' = -3 s' f.
                f.append(-sum((2*n+k)*s[k]*f[n-k] for k in range(1, n+1))/(2*n*s[0])
                         if n else s[0]**(-1.5))
                for d in range(3):
                    field = sum(f[k]*r[n-k][d] for k in range(n+1))
                    acc[i][d] += m[j]*field
                    acc[j][d] -= m[i]*field
            q.append([tr.scale(a, 1/((n+1)*(n+2))) for a in acc])
        x = [tr.scale(p, h**order) for p in q[-1]]
        v = [tr.scale(p, order*h**(order-1)) for p in q[-1]]
        for n in range(order-1, 0, -1):
            x = tr.shift(x, q[n], h**n)
            v = tr.shift(v, q[n], n*h**(n-1))
        x = tr.shift(x, q[0], 1.)
    return tr.two(x), tr.two(v)


def satellite(radius=.001, eccentricity=0.):
    """Inclined binary orbiting a third mass, specified at pericenter."""
    a, b, c = 1., .001, .000001
    length = radius*(1-eccentricity)
    speed = sqrt((b+c)*(1+eccentricity)/length)
    outer = sqrt(a+b+c)
    offsets = (-c/(b+c), b/(b+c))
    return dict(m=[a, b, c], duration=2*pi*sqrt(radius**3/(b+c)),
                x=[(-1., 0., 0.)]+[(d*length, 0., 0.) for d in offsets],
                v=[(0., -outer, 0.)]+[(0., .7*d*speed, sqrt(.51)*d*speed) for d in offsets])


def error(values, ref, start):
    """Dimensionless errors use each starting length and two-body speed."""
    lengths = [hypot(*e) for e in tr.close(start.edges)]
    speeds = [sqrt((start.m[i]+start.m[j])/r) for r, (i, j) in zip(lengths, tr.PAIRS)]
    return max(dist(a, b)/unit for x, y, units in zip(values, ref, (lengths, speeds))
               for a, b, unit in zip(tr.close(x), tr.close(y), units))


def compare(case, n):
    model = tr.model_for(case)
    start = tr.State.from_model(model)
    ref = reference(case, 128)
    results = {"refinement": error(reference(case, 64), ref, start)}
    for steps in (n//4, n):
        x, v = fm.simulate_state(model, case["duration"], steps)
        results[f"RK4/{steps}"] = error((tr.two(x), tr.two(v)), ref, start)
    for method in ("hermite", "fitted", "sixth"):
        s = integrate(start, case["duration"], n, method)
        results[method] = error((s.edges, s.rates), ref, start)
    return results


def cases():
    return {**tr.presets(), "inclined": satellite(), "wide": satellite(.03),
            "eccentric": satellite(eccentricity=.3)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--case", choices=cases().keys())
    args = parser.parse_args()
    if args.steps < 4 or args.steps % 4:
        parser.error("steps must be a positive multiple of four")
    for key, case in cases().items():
        if not args.case or args.case == key:
            row = compare(case, args.steps)
            print(key, *(f"{name}={val:.5g}" for name, val in row.items()))
