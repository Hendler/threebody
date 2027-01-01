"""Outward-rounded Taylor integration for the first-lineup example, G=1.
No continuation of the physical solution through a collision is needed.
"""
from math import isqrt

UNIT = 1 << 128


class Interval:
    """[lo/UNIT, hi/UNIT], with floor and ceiling at every division."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def __add__(self, x):
        return Interval(self.lo+x.lo, self.hi+x.hi)

    def __sub__(self, x):
        return Interval(self.lo-x.hi, self.hi-x.lo)

    def __mul__(self, x):
        if isinstance(x, int):
            a, b = self.lo*x, self.hi*x
            return Interval(min(a, b), max(a, b))
        p = (self.lo*x.lo, self.lo*x.hi, self.hi*x.lo, self.hi*x.hi)
        return Interval(min(p)//UNIT, -(-max(p)//UNIT))

    def __truediv__(self, d):
        if isinstance(d, int):
            if d <= 0:
                raise ValueError("positive divisor required")
            return Interval(self.lo//d, -(-self.hi//d))
        if d.lo <= 0:
            raise ValueError("denominator not separated from zero")
        return self * Interval(UNIT**2//d.hi, -(-UNIT**2//d.lo))

    def sqrt(self):
        if self.lo < 0:
            raise ValueError("negative radicand")
        return Interval(isqrt(self.lo*UNIT), isqrt(self.hi*UNIT)+1)


def exact(n):
    return Interval(n*UNIT, n*UNIT)


ZERO, ONE = exact(0), exact(1)


class Series:
    """Lazy coefficient stream, with the coefficient of order j scaled by 1/j!."""
    def __init__(self, rule=None):
        self.coeff = []
        self.rule = rule

    def __getitem__(self, j):
        while len(self.coeff) <= j:
            self.coeff.append(self.rule(len(self.coeff), self.coeff))
        return self.coeff[j]

    def __add__(self, x):
        return Series(lambda n, _: self[n]+x[n])

    def __sub__(self, x):
        return Series(lambda n, _: self[n]-x[n])

    def __mul__(self, x):
        if isinstance(x, int):
            return Series(lambda n, _: self[n]*x)
        return Series(lambda n, _: sum((self[k]*x[n-k] for k in range(n+1)), ZERO))

    def __truediv__(self, d):
        return Series(lambda n, _: self[n]/d)

    def inv_cube(self):
        return self.inverse_distance_power(3)

    def inverse_distance_power(self, power):
        # If z=R^(-power/2), then 2R z' = -power R' z.
        if power not in (3, 5):
            raise ValueError("expected inverse cube or inverse fifth power")

        def term(n, z):
            if n == 0:
                z0 = ONE/(self[0]*self[0].sqrt())
                return z0 if power == 3 else z0/self[0]
            return sum((self[k]*z[n-k]*(-2*n+(2-power)*k)
                        for k in range(1, n+1)), ZERO)/(self[0]*(2*n))
        return Series(term)


class Variation:
    """A series and its first derivative in the initial horizontal offset."""
    def __init__(self, value, dx):
        self.value, self.dx = value, dx

    def __add__(self, x):
        return Variation(self.value+x.value, self.dx+x.dx)

    def __sub__(self, x):
        return Variation(self.value-x.value, self.dx-x.dx)

    def __mul__(self, x):
        if isinstance(x, int):
            return Variation(self.value*x, self.dx*x)
        return Variation(self.value*x.value, self.dx*x.value+self.value*x.dx)

    def __truediv__(self, d):
        return Variation(self.value/d, self.dx/d)

    def inv_cube(self):
        return Variation(self.value.inv_cube(), self.value.inverse_distance_power(5)*self.dx*(-3)/2)


def taylor(state, order):
    """Taylor coefficients in regularized time, with masses (4, 1, 1)."""
    # Real and imaginary parts of w, p, y, v and the inner specific energy.
    variables = [Series() for _ in state]
    for var, start in zip(variables, state, strict=True):
        var.coeff.append(start)
    with_variation = len(variables) == 18
    if with_variation:
        phase = [Variation(t, d) for t, d in zip(variables[:9], variables[9:], strict=True)]
    else:
        phase = variables
    a, b, p, q, x, y, v, s, e = phase
    r, u, z = a*a+b*b, a*a-b*b, a*b*2

    def force(k):
        # C-A = y-w²/5, C-B = y+4w²/5 in complex notation.
        dx, dy = x+u*k/5, y+z*k/5
        scale = (dx*dx+dy*dy).inv_cube()
        return dx*scale, dy*scale

    ax, ay = force(-1)
    bx, by = force(4)
    fx, fy = ax-bx, ay-by
    rhs = (p, q, (e*a+r*(a*fx+b*fy))/2, (e*b+r*(a*fy-b*fx))/2,
           r*v, r*s, r*(ax*4+bx)*(-6)/5, r*(ay*4+by)*(-6)/5,
           ((a*p-b*q)*fx+(b*p+a*q)*fy)*2)
    if with_variation:
        rhs = [t.value for t in rhs] + [t.dx for t in rhs]
    for n in range(order):
        for var, derivative in zip(variables, rhs, strict=True):
            var.coeff.append(derivative[n]/(n+1))
    return [var.coeff for var in variables]


def enclosure(state, h, order=13):
    # Strict Picard inclusion gives a box valid throughout the step.
    span, pad = Interval(0, h.hi), Interval(-h.hi, h.hi)
    box = [a+span*b+pad for a, b in taylor(state, 1)]
    top = taylor(box, order)
    for start, coeff, bound in zip(state, top, box, strict=True):
        reach = start+span*coeff[1]
        if not bound.lo < reach.lo <= reach.hi < bound.hi:
            raise ValueError("cannot verify Picard inclusion")

    base = taylor(state, order-1)

    def evaluate(dt):
        out = []
        for poly, tail in zip(base, top, strict=True):
            val = tail[order]
            for c in reversed(poly):
                val = c + dt*val
            out.append(val)
        return out

    return evaluate(span), evaluate(h)


def factors(state):
    # A positive multiplier times the real and negative imaginary parts
    # of w sqrt(conj(y)). Both factors are positive at release.
    a, b, _, _, x, y, *_ = state
    if y.lo <= 0:
        raise ValueError("upper half-plane not verified")
    d = (x*x+y*y).sqrt()-x
    return a*y+b*d, a*d-b*y


def decimal_interval(offset):
    integer, fraction = offset.split(".")
    return exact(int(integer + fraction))/10**len(fraction)


def start(x):
    return [ONE, ZERO, ZERO, ZERO, x-exact(3)/10, exact(6)/5, ZERO, ZERO, exact(-5)]


def certify(offset):
    state = start(decimal_interval(offset))
    h = ONE/64
    for i in range(300):
        whole, end = enclosure(state, h)
        f, g = factors(whole)
        if f.lo > 0 and g.lo > 0:
            state = end
            continue
        a, b, _, _, _, y, *_ = whole
        last_f, last_g = factors(end)
        # One factor must stay positive across the whole final step.
        # The third body lies beyond the inner pair at the crossing.
        if (a*a+b*b).hi < y.lo:
            if f.lo > 0 and last_g.hi < 0:
                return "A", i+1
            if g.lo > 0 and last_f.hi < 0:
                return "B", i+1
        h = h/2
        if h.lo <= 1:
            raise ValueError("endpoint not resolved")
    raise ValueError("step budget exceeded")


BRACKET = ("0.03354879058", "0.03354879059")


def variation_bounds(whole):
    """Enclose all segment-average Jacobians and both separation coefficients."""
    a, b, p, q, x, y, vx, vy = whole[:8]
    ax, bx = whole[9:11]
    r = a*a+b*b
    if y.lo <= r.hi:
        raise ArithmeticError("cannot separate C in the event box")
    # Take an interval determinant of the four independent entry ranges.
    # This includes the determinant of *every* average over the common slab.
    det = p*bx-q*ax
    if not -214*UNIT < 1000*det.lo <= 1000*det.hi < -212*UNIT:
        raise ArithmeticError("Jacobian determinant bound failed")

    # First lineup with f=0 gives the ray (d,-y), g=0 gives (y,d).
    norm = (x*x+y*y).sqrt()
    d = norm-x
    cross_b = ZERO-(p*y+q*d)
    cross_a = p*d-q*y
    if cross_b.lo <= 0 or cross_a.hi >= 0:
        raise ArithmeticError("unresolved ray directions")

    # Both event factors are strictly decreasing in regularized time,
    # so their zero times vary continuously even at a simultaneous zero.
    xs, ys = r*vx, r*vy
    ds = (x*xs+y*ys)/norm-xs
    fs = a*ys+b*ds-cross_b
    gs = cross_a+a*ds-b*ys
    if fs.hi >= -UNIT or gs.hi >= -UNIT:
        raise ArithmeticError("event factor derivative bound failed")

    numerator = det*det*(y*y+d*d)
    left = numerator/(cross_b*cross_b)
    right = numerator/(cross_a*cross_a)
    if not (456*UNIT < 10000*left.lo <= 10000*left.hi < 464*UNIT and
            297*UNIT < 10000*right.lo <= 10000*right.hi < 302*UNIT):
        raise ArithmeticError("quadratic separation bounds failed")
    return det, left, right


def certify_uniqueness():
    """At most one collision at the first lineup, over the full closed bracket."""
    left, right = map(decimal_interval, BRACKET)
    if left.hi >= right.lo:
        raise ValueError("expected ordered, disjoint endpoint intervals")
    # Only Re(y) varies at release. Integrate the full 18-dimensional
    # variational system at fixed regularized time, including w=0.
    state = start(Interval(left.lo, right.hi)) + [ZERO]*4 + [ONE] + [ZERO]*4
    h = ONE/128
    for _ in range(124):
        whole, state = enclosure(state, h, order=7)
        if any(f.lo <= 0 for f in factors(whole)):
            raise ArithmeticError("cannot exclude an earlier lineup")
    whole, end = enclosure(state, h, order=7)
    if any(f.hi >= 0 for f in factors(end)):
        raise ArithmeticError("first lineup not trapped in the event box")
    return variation_bounds(whole)


def verify():
    certify_uniqueness()
    for offset, expected in zip(BRACKET, "BA", strict=True):
        middle, attempts = certify(offset)
        if middle != expected:
            raise ArithmeticError("unexpected first middle label")
        yield offset, middle, attempts


if __name__ == "__main__":
    for offset, middle, attempts in verify():
        print(f"x = {offset}   first middle = {middle}   Taylor steps tried = {attempts}")
    print("Unique first-lineup AB collision inside this bracket. "
          "Segment determinant in (-0.214,-0.212).")
