"""Optimal sampling of a radial push with bounded readout and force errors.

The shortest way to use this file is moment_schedule. A short pulse needs
only its timing variance and a bound on its support. See docs/four-readings.md.
"""

from dataclasses import dataclass
from functools import lru_cache
import math


def response(t, delta, profile="box"):
    """L(t) = E[(t-|T|)₊²]/t for push time T and positive sample time t."""
    if t >= delta:
        if profile == "tent":
            return t - 2*delta/3 + delta*(delta/t)/6
        return t - delta + delta*(delta/t)/3
    if profile == "tent":
        return t*(t/delta)*(4-t/delta)/6
    return t*(t/delta)/3


def _gain(a, b, delta, profile, variance):
    if a >= delta:
        return (b-a)*(1-variance/(a*b))
    return response(b, delta, profile) - response(a, delta, profile)


@dataclass(frozen=True)
class Schedule:
    kick: float
    epsilon: float
    jerk: float
    duration: float
    near: float
    far: float
    error: float
    profile: str
    variance: float

    @property
    def times(self):
        return -self.far, -self.near, self.near, self.far

    @property
    def scale(self):
        return (3*self.epsilon/self.jerk)**(1/3)

    def estimate(self, angles):
        """Four radians in time order. Differences cancel any constant offset."""
        if len(angles) != 4 or not all(math.isfinite(v) for v in angles):
            raise ValueError("provide four finite angle readings in radians")
        outer = (angles[3] - angles[0]) / (2*self.far)
        inner = (angles[2] - angles[1]) / (2*self.near)
        gain = _gain(self.near, self.far, self.duration/2, self.profile, self.variance)
        rate = 2*(outer-inner) / (self.kick*gain)
        if not math.isfinite(rate):
            raise ValueError("angle readings exceed the numerical range")
        return rate


def _scale(kick, epsilon, jerk):
    if not math.isfinite(kick) or kick == 0:
        raise ValueError("the fractional radial kick must be finite and nonzero")
    if not 0 < epsilon < math.pi/2 or not 0 < jerk < math.inf:
        raise ValueError("use 0 < angle error < π/2 and a positive finite jerk bound")
    h = (3*epsilon/jerk)**(1/3)
    if not 0 < h < math.inf:
        raise ValueError("cannot resolve this measurement scale")
    return h


def moment_schedule(kick, epsilon, jerk, variance, half_support):
    """Sharp even for unknown pulse shape. Times are relative to the centroid.

    Pass timing variance in squared time units. All the nonnegative thrust
    must occur within ±half_support. The impulse is variance = half_support = 0.
    """
    h = _scale(kick, epsilon, jerk)
    if not (0 <= half_support < math.inf and 0 <= variance <= half_support**2
            and variance <= h*h/3 and (variance < half_support**2 or half_support == 0)):
        raise ValueError("need a realizable short push with variance at most h²/3")
    c = math.sqrt(3*(h*h+variance))
    if half_support > c-h:
        raise ValueError("push must fit between the inner two readings")
    radius = jerk*c/abs(kick)
    if not 0 < c-h < c+h < math.inf or not 0 < radius < math.inf:
        raise ValueError("cannot resolve this measurement scale")
    return Schedule(kick, epsilon, jerk, 2*half_support, c-h, c+h, radius, "moment", variance)


def _tent_points(d):
    """Solve the two contact equations for a triangular pulse.

    With stationary slope, g(x) = x³ - 3s∫₀ˣ tR(t)dt. Find the trough and
    peak for each trial rate, then match their required initial derivatives.
    """
    if d <= 2*(math.sqrt(2)-1):
        s = math.sqrt(3+d*d/2)
        return s-1, s+1, s

    def gap(s):
        pivot = s if s >= d else d*(2-d/s)

        def height(t):
            moment = t**3/d*(2/3-t/d/4) if t < d else t*t/2-d*d/12
            return t**3-3*s*moment

        if height(pivot) > -1:
            return -math.inf, 0, 0

        def root(lo, hi, sign):
            for _ in range(55):
                x = (lo+hi)/2
                if sign*height(x) < 1:
                    lo = x
                else:
                    hi = x
            return x

        def slope(t):
            z_prime = t*t/d*(1-t/(3*d)) if t < d else t-d/3
            return 3*s*z_prime-1.5*t*t

        u = root(0, pivot, -1)
        v = root(pivot, 2*s+2, 1)
        return slope(v)-slope(u), u, v

    lo, hi = d/2, d+3
    for _ in range(55):
        s = (lo+hi)/2
        if gap(s)[0] < 0:
            lo = s
        else:
            hi = s
    _, a, b = gap(hi)
    return a, b, hi


@lru_cache(maxsize=64)
def turning_points(d, profile="box"):
    """Return the normalized inner and outer times and sharp normalized rate."""
    if profile not in ("box", "tent") or not 0 <= d < math.inf:
        raise ValueError("expected a box or tent with nonnegative finite half-duration")
    if profile == "tent":
        return _tent_points(d)
    if d <= 1:
        s = math.sqrt(3+d*d)
        return s-1, s+1, s

    # For a long rectangle the inner samples are during the push.
    # The peak is monotone in p = d / inner.
    lo, hi = 1.0, 2.0
    for _ in range(54):
        p = (lo+hi)/2
        extra = p**3/d/d
        w = extra + math.sqrt(extra**2 + p*(p*p-1)/d)
        peak = p*(p*p-3)/2 + w*w*(w-1.5*extra)
        if peak < 1:
            lo = p
        else:
            hi = p
    return d/p, d+w, d+extra


def schedule(kick, epsilon, jerk, duration=0.0, profile="box"):
    """Optimal symmetric sampling. jerk limits the residual, in rad/time³."""
    h = _scale(kick, epsilon, jerk)
    a, b, s = turning_points(duration/(2*h), profile)
    radius = s*jerk*h/abs(kick)
    if not 0 < a*h < b*h < math.inf or not 0 < radius < math.inf:
        raise ValueError("cannot resolve this measurement scale")
    check = pair_bound(a*h, b*h, kick, epsilon, jerk, duration, profile)
    if not math.isclose(radius, check, rel_tol=1e-10):
        raise ValueError("cannot resolve the contact equations at this scale")
    return Schedule(kick, epsilon, jerk, duration, a*h, b*h, radius, profile,
                    duration**2/(24 if profile == "tent" else 12))


def pair_bound(a, b, kick, epsilon, jerk, duration, profile="box"):
    """Worst-case error of the symmetric four-reading estimator at ±a and ±b."""
    variance = duration**2/(24 if profile == "tent" else 12)
    gain = _gain(a, b, duration/2, profile, variance)
    return (jerk*(b*b-a*a)/3 + 2*epsilon*(1/a+1/b)) / (abs(kick)*gain)


def fixed_rate(kick, epsilon, jerk, rate, duration=0.0, window=0.05, profile="box"):
    """Best four-reading bound over frame pairs in a symmetric time window.

    The pulse is centered on a frame. More general grid estimators may use
    additional samples. We make no optimality claim for them.
    """
    plan = schedule(kick, epsilon, jerk, duration, profile)
    if type(rate) is not int or not 40 <= rate <= 2000 or not 2/rate <= window <= 0.05:
        raise ValueError("use 40 to 2000 frames per unit time and at least two positive frames")
    count = math.floor(window * rate)
    radius, a, b = min((pair_bound(i/rate, j/rate, kick, epsilon, jerk, duration, profile), i/rate, j/rate)
                       for j in range(2, count+1) for i in range(1, j))
    if not 0 < radius < math.inf:
        raise ValueError("cannot resolve this measurement scale")
    return Schedule(kick, epsilon, jerk, duration, a, b, radius, profile, plan.variance)


def tail(d, profile, b, s):
    """At the far sample g'' = −3L. A reflected cubic of jerk ±3κ fits."""
    if profile == "tent" and b < d:
        return b-s*b/d*(2-b/d), 1-2*s/d*(1-b/d)
    return b-s, 1.0


def extremal(x, d=0.0, profile="box"):
    """Odd normalized worst-case deviation, first and second derivatives.

    At zero use the right-hand second derivative. After the positive peak,
    extend by a reflected cubic of amplitude at most one, with matched jets.
    """
    t, sign = abs(x), 1 if x >= 0 else -1
    a, b, s = turning_points(d, profile)
    length, kappa = tail(d, profile, b, s)
    if t > b:
        period = 4*length/kappa
        phase = (t-b) % period
        z = min(phase, period-phase)
        value = 1 - z*z*(3*length-kappa*z)/2
        rate = 1.5*z*(kappa*z-2*length) * (1 if phase <= period/2 else -1)
        curvature = 3*(kappa*z-length)
    elif t < d and profile == "tent":
        zprime = a*a/d*(1-a/(3*d)) if a < d else a-d/3
        slope = 1.5*a*a-3*s*zprime
        value = slope*t + (s/d-.5)*t**3 - s*t**4/(4*d*d)
        rate = slope + 3*(s/d-.5)*t*t-s*t**3/(d*d)
        curvature = 3*(s*t/d*(2-t/d)-t)
    elif t < d:
        if d <= 1:
            value = ((s-d)*t*t/d - 3*(s*(s-d)-1))*t/2
            rate = 1.5*((s-d)*t*t/d - (s*(s-d)-1))
            curvature = 3*(s-d)*t/d
        else:
            z = t/a
            value, rate, curvature = z*(z*z-3)/2, 1.5*(z*z-1)/a, 3*z/a**2
    else:
        z = t-b
        value = 1-z*z*(3*length+z)/2
        rate = -1.5*z*(2*length+z)
        curvature = -3*(length+z)
    return sign*value, rate, sign*curvature
