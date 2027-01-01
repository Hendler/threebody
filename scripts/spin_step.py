"""Force-only, rotation-fitted Numerov steps. See docs/spinning-triangle.md."""

from math import cos, isfinite, pi, sin

import triangle as tr


def coefficients(theta):
    """Dimensionless position shift and centered velocity correction."""
    if not 0 <= theta < pi:
        raise ValueError("resolve the nominal rotation with more than two steps per turn")
    t = theta**2
    if t < .001:
        return (1/12+t*(1/240+t*(1/6048+t/172800)),
                1/12+t*(7/720+t*(31/30240+t*127/1209600)))
    return 1/(4*sin(theta/2)**2)-1/t, (theta/sin(theta)-1)/(2*t)


def path(start, duration, steps, frequency):
    """Yield steps+1 complete 3D states. Frequency is an angular speed, in radians per time.

    Zero gives the unfitted fourth-order rule. No period search or reference is used.
    The centered velocity at the last time uses one auxiliary sample past the finish.
    """
    if type(steps) is not int or steps < 1 or not isfinite(duration) or duration <= 0:
        raise ValueError("expected a positive duration and integer step count")
    if not isfinite(frequency) or frequency < 0:
        raise ValueError("expected a finite nonnegative angular speed")
    h, w = duration/steps, frequency
    theta = h*w
    beta, d = coefficients(theta)
    b, c = beta*h*h, cos(theta)
    shift = tr.shift

    def gravity(x):
        return tr.acceleration(start.m, x)

    # Start with a midpoint gravity sample, exact for the nominal spin.
    x0, v0 = start.edges, start.rates
    a0 = gravity(x0)

    def launch(t):
        u = sin(w*t)/w if w else t
        r = 2*(sin(w*t/2)/w)**2 if w else t*t/2
        return shift(shift(x0, v0, u), a0, r)

    residual = shift(shift(gravity(launch(h/2)), a0, -cos(theta/2)), v0, w*sin(theta/2))
    x = shift(launch(h), residual, h*h/3)
    a = gravity(x)
    prev, z = shift(x0, a0, -b), shift(x, a, -b)
    older, last = shift(shift(a0, a0, 2*c-1), a, -1), a0
    yield start

    for i in range(1, steps+1):
        # Extrapolate the pull, evaluate it once, then undo the shift.
        new = shift(shift(shift(z, z, 1), prev, -1), a, h*h)
        guess = shift(older, shift(a, last, -1), 1+2*c)
        fresh = gravity(shift(new, guess, b))
        next_x = shift(new, fresh, b)

        slope = tuple(tr.scale(tr.sub(p, q), .5/h) for p, q in zip(next_x, x0))
        v = shift(slope, shift(fresh, last, -1), -h*d)
        center = tr.add(start.origin, tr.scale(start.velocity, i*h))
        yield tr.State(start.m, x, v, center, start.velocity)
        prev, z, x0, x = z, new, x, next_x
        older, last, a = last, a, fresh


def integrate(start, duration, steps, frequency):
    for state in path(start, duration, steps, frequency):
        pass
    return state


if __name__ == "__main__":
    import curve_lab as lab
    for nudge in (.001, .002, .1):
        case = lab.triangle_case(nudge)
        start = tr.State.from_model(tr.model_for(case))
        ref = lab.oracle(case, all_edges=True)
        print(f"Push {100*nudge:g}%, 64 steps. Nominal rate multiplier, maximum miss in metres")
        for ratio in (0., .99, .9999, 1., 1.0001, 1.01):
            end = integrate(start, case["duration"], 64, ratio*sum(start.m)**.5)
            print(f"{ratio:8.4f}   {lab.worst(tr.close(end.edges), ref):.8g}")
