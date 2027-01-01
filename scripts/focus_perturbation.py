"""First variation for a weak attractive 1/r interaction. See docs/weak-gravity.md."""
from cmath import atan, sqrt as complex_sqrt
from functools import lru_cache
from math import cos, fsum, pi, sqrt


@lru_cache(maxsize=8)
def gauss(order):
    """Gauss-Legendre nodes and weights on (0,1), reflected about 1/2."""
    if order < 2 or order % 2:
        raise ValueError("use a positive even quadrature order >= 2")
    nodes = []
    for j in range(order//2):
        x = cos(pi*(j + 0.75)/(order + 0.5))
        for _ in range(16):
            p, q = x, 1.0
            for i in range(2, order+1):
                p, q = ((2*i-1)*x*p-(i-1)*q)/i, p
            slope = order*(q-x*p)/(1-x*x)
            dx = p/slope
            x -= dx
            if abs(dx) < 5e-16:
                break
        else:
            raise ArithmeticError("Legendre root did not converge")
        weight = 1/((1-x*x)*slope**2)
        nodes.extend([((1+x)/2,weight), ((1-x)/2,weight)])
    return tuple(sorted(nodes))


def event(a, b, c):
    """Analytic continuation for complex symmetric covariance [[a,b],[b,c]]."""
    z = b/complex_sqrt(a*c-b*b)
    return 0.5 + (atan(z)+z/(1+z*z))/pi


PAIRS = ((sqrt(2),0), (1/sqrt(2),sqrt(1.5)), (1/sqrt(2),-sqrt(1.5)))


def response(k, order=32, *, dilation=0, tilt=0, timing=0, pairs=PAIRS, moment=0):
    """Coefficient of g at fixed phase and inverse-time coordinates.

    The optional first time moment gives an independent dilation derivative.
    """
    u = sqrt(k*k-dilation*dilation-tilt*tilt)
    lam = sqrt(1+k*k)+timing-dilation
    if lam <= 0:
        raise ValueError("measurement time must be positive")
    p, q = dilation+tilt, dilation-tilt
    a = ((lam+p)**2+u*u+1)/2
    b = u*(2*lam+p+q)/2
    c = ((lam+q)**2+u*u+1)/2
    nodes = gauss(order)
    terms = []
    for h, weight in nodes:
        # Cluster samples at s=t and y=1, the integrable corner.
        s = (1-h*h)/lam
        for x,y in pairs:
            m, n = (1+s*p)*x+s*u*y, (1+s*q)*y+s*u*x
            d = (m*m+n*n+s*s*(x*x+y*y))/2
            f = ((lam+p)*m+u*n+(s-1j*h*h)*x)/2
            j = ((lam+q)*n+u*m+(s-1j*h*h)*y)/2
            inner = []
            for l, w in nodes:
                r = (1-l*l)**2/d
                inner.append(2*l*w*event(a-r*f*f, b-r*f*j, c-r*j*j).imag)
            terms.append(2*h*weight/lam*s**moment*sqrt(2/pi/d)*fsum(inner))
    return -2*fsum(terms)


def shifts(k, order=32, step=0.0002):
    """First-order coefficients of Pmax, dilation, tilt and 1/t at fixed k."""
    if not 0 < step < k:
        raise ValueError("require 0 < step < k")

    def derivative(name):
        def at(h):
            return response(k, order, **{name:h})
        return (at(step)-at(-step))/(2*step)

    fp = 2/(pi*(1+k*k)**2)
    dilation = k*response(k, order, moment=1)/fp
    tilt = k*derivative("tilt")/fp
    timing = derivative("timing")/(k*fp)
    return response(k, order), dilation, tilt, timing-dilation


if __name__ == "__main__":
    print("Floating-point first variations (not certified intervals)")
    print("k     order     probability      dilation          tilt      inverse time")
    for strength in (0.5, 1, 2):
        for n in (24, 48, 72):
            row = shifts(strength, n, step=0.006/n)
            print(f"{strength:3.1f}   {n:4d}    "+"  ".join(f"{v:13.8f}" for v in row))
