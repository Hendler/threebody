"""Newtonian free fall from a horizontal base, regularized at AB. G = 1.

Levi-Civita coordinates u=A-B=w², y=C-CM_AB, dt/ds=|w|². The state
also carries dw/ds, dy/dt and the specific Kepler energy of AB. We stop
at the first lineup. No collision continuation or small-radius force cutoff.
"""

import argparse
from cmath import sqrt
from math import isfinite


def start(m, x, height):
    a, b, _ = m
    return 1+0j, 0j, complex(x-(a-b)/(2*(a+b)), height), 0j, -a-b, 0.


def rhs(m, state):
    a, b, c = m
    w, p, y, v, energy, _ = state
    total = a+b
    r = abs(w)**2
    ca, cb = y-b/total*w*w, y+a/total*w*w
    fa, fb = ca/abs(ca)**3, cb/abs(cb)**3
    f = c*(fa-fb)
    return (p, (energy*w+r*w.conjugate()*f)/2, r*v,
            -r*(1+c/total)*(a*fa+b*fb), 2*((w*p).conjugate()*f).real, r)


def step(m, state, ds):
    def shift(delta, size):
        return tuple(x+size*d for x, d in zip(state, delta))
    a = rhs(m, state)
    b = rhs(m, shift(a, ds/2))
    c = rhs(m, shift(b, ds/2))
    d = rhs(m, shift(c, ds))
    return shift((i+2*j+2*k+l for i, j, k, l in zip(a, b, c, d)), ds/6)


def points(m, state):
    w, _, y, *_ = state
    a, b, _ = m
    return b/(a+b)*w*w, -a/(a+b)*w*w, y


def lengths(m, state):
    a, b, c = points(m, state)
    return abs(b-c), abs(c-a), abs(a-b)


def margin(state):
    # These two factors of the oriented area start positive. In the
    # displayed family y remains in the upper half-plane until lineup.
    w, _, y, *_ = state
    root = w*sqrt(y.conjugate())
    return min(root.real, -root.imag)


def first(m, x, height=1.2, ds=1/128):
    if not all(isfinite(r) and r > 0 for r in (*m, height, ds)) or not isfinite(x):
        raise ValueError("expected positive masses, height and step, finite offset")
    state = start(m, x, height)
    for _ in range(4096):
        trial = step(m, state, ds)
        if trial[2].imag <= 0:
            raise ValueError("outside the upper half-plane chart")
        if margin(trial) <= 0:
            lo, hi = 0., ds
            for _ in range(44):
                mid = (lo+hi)/2
                if margin(step(m, state, mid)) > 0:
                    lo = mid
                else:
                    hi = mid
            return step(m, state, (lo+hi)/2)
        state = trial
    raise ValueError("no first lineup resolved")


def boundary(height=1.2, ds=1/128):
    """Locate one change of middle label. Neither uniqueness nor a rigorous enclosure."""
    m = (4, 1, 1)

    def direction(x):
        w, _, y, *_ = first(m, x, height, ds)
        root = w*sqrt(y.conjugate())
        return root.real+root.imag

    low, high = 0., .3
    if not direction(low) < 0 < direction(high):
        raise ValueError("expected opposite middle labels")
    for _ in range(36):
        center = (low+high)/2
        if direction(center) > 0:
            high = center
        else:
            low = center
    return (low+high)/2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=128, help="steps per unit of regularized time")
    args = parser.parse_args()
    if not 32 <= args.steps <= 1024:
        parser.error("choose 32 to 1024 steps")
    ds = 1/args.steps
    print("A=(1/2,0), B=(-1/2,0), C=(x,1.2), released from rest")
    for m, x in [((1, 4, 1), .02), ((4, 1, 1), .02), ((4, 1, 1), .05), ((4, 1, 1), .30)]:
        state = first(m, x, ds=ds)
        a, b, c = lengths(m, state)
        print(f"m={m}  x={x:.2f}  t={state[-1]:.7f}  BC={a:.8f} AC={b:.8f} AB={c:.8f}  "
              f"middle={'ABC'[(a,b,c).index(max(a,b,c))]}")
    print(f"One numerical transition at x ≈ {boundary(ds=ds):.9f}. Existence is proved separately.")


if __name__ == "__main__":
    main()
