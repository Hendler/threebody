"""Full 3D Jacobi motion with a shared evaluation of two gravitational pulls.

p = (B-A)/2, R = C - center(A,B). Keep these differences as state.
See docs/gap.md. Standard library only, G absorbed into the three masses.
"""
from math import sqrt, isfinite

LIMIT = 1e-3
METHODS = ("direct", "battin", "symmetric", "shared")


def dot(x, y):
    return x[0]*y[0] + x[1]*y[1] + x[2]*y[2]


def combine(a, x, b, y):
    return tuple(a*u+b*v for u,v in zip(x,y,strict=True))


def cube(x):
    q = dot(x, x)
    if not q > 0:
        raise ValueError("collision or invalid squared distance")
    return q*sqrt(q)


def fields(p, z, method="shared"):
    """Return the mean H and half difference T of F(z+p), F(z-p).

    'symmetric' is the exact rationalization. 'shared' uses a controlled
    degree-five shortcut for almost equal distances and symmetric elsewhere.
    Both direct and Battin use the same input arrows and time stepper.
    """
    if method == "shared":
        l2 = dot(z,z)+dot(p,p)
        if not l2 > 0:
            raise ValueError("triple collision")
        s = 2*dot(p,z)/l2
        if abs(s) <= LIMIT:
            r = s*s
            inv = 1/(l2*sqrt(l2))
            even = (1+r*(15/8+r*(315/128)))*inv
            odd = -s*(3/2+r*(35/16+r*(693/256)))*inv
            return combine(even,z,odd,p), combine(even,p,odd,z)
    u = combine(1,z,1,p)
    v = combine(1,z,-1,p)
    if method == "battin":
        # EnckeHH eqs. 4–9, oriented so q >= 0. Reuse both roots for the mean.
        cross = dot(p,z)
        sign = 1 if cross >= 0 else -1
        long, short = (u,v) if sign == 1 else (v,u)
        b2 = dot(short,short)
        if not b2 > 0:
            raise ValueError("point collision")
        b3 = b2*sqrt(b2)
        q = 4*abs(cross)/b2
        t = (1+q)*sqrt(1+q)
        f = q*(3+q*(3+q))/(t*(1+t))
        return (combine(.5/b3,short,.5/(b3*t),long),
                combine(1/b3,p,-sign*f/(2*b3),long))
    a, b = sqrt(dot(u,u)), sqrt(dot(v,v))
    if min(a,b) <= 0:
        raise ValueError("point collision")
    a3, b3 = a*a*a, b*b*b
    mean = combine(0.5/a3,u,0.5/b3,v)
    if method == "direct":
        return mean, combine(0.5/a3,u,-0.5/b3,v)
    if method not in ("symmetric", "shared"):
        raise ValueError("unknown gravity method")
    gamma = 4*dot(p,z)*(a*a+a*b+b*b)/(a+b)
    if dot(z,z) >= dot(p,p):
        return mean, combine(2/(a3+b3),p,-gamma/(a3+b3),mean)
    half = combine(0.5/a3,u,-0.5/b3,v)
    return combine(2/(a3+b3),z,-gamma/(a3+b3),half), half


def acceleration(m, p, outer, method="shared"):
    """Return p'' and R''. Label the tight pair A,B before starting."""
    a, b, c = m
    pair = a+b
    skew = (a-b)/pair
    z = combine(1,outer,-skew,p)
    h, t = fields(p,z,method)
    return combine(-pair/(8*cube(p)),p,-c,t), combine(-(pair+c),h,-(pair+c)*skew,t)


def cartesian(m, p, outer, center=(0.,0.,0.)):
    """Recover positions (or velocities) given the two vectors and barycenter."""
    a,b,c = m
    pair = a+b
    base = combine(1,center,-c/(pair+c),outer)
    return (combine(1,base,-2*b/pair,p), combine(1,base,2*a/pair,p),
            combine(1,center,pair/(pair+c),outer))


def from_cartesian(m, xyz):
    """Use separately measured p instead when absolute positions lose digits."""
    a,b,c = m
    x,y,w = xyz
    p = combine(.5,y,-.5,x)
    outer = combine(1,combine(1,w,-1,x),-2*b/(a+b),p)
    center = combine(1,w,-(a+b)/(a+b+c),outer)
    return p, outer, center


def step(m, state, dt, method="shared"):
    """Classical RK4 for all comparisons. No special treatment of test orbits."""
    def flow(y):
        p, r, v, w = y
        return v, w, *acceleration(m,p,r,method)

    def drift(k, span):
        return tuple(combine(1,x,span,dx) for x,dx in zip(state,k))

    a = flow(state)
    b = flow(drift(a,dt/2))
    c = flow(drift(b,dt/2))
    d = flow(drift(c,dt))
    return tuple(tuple(x + dt/6*(i+2*(j+k)+l) for x,i,j,k,l in zip(*row))
                 for row in zip(state,a,b,c,d))


def integrate(m, state, duration, steps, method="shared"):
    """Propagate a regular interval. Use step refinement to check resolution."""
    if (len(m) != 3 or not all(isfinite(x) and x > 0 for x in m)
            or len(state) != 4 or any(len(x)!=3 or not all(map(isfinite,x)) for x in state)
            or not isfinite(duration) or not isinstance(steps,int) or steps <= 0):
        raise ValueError("need three positive masses, four finite triples and a positive step count")
    for _ in range(steps):
        state = step(m,state,duration/steps,method)
        if not all(isfinite(x) for row in state for x in row):
            raise ArithmeticError("nonfinite trajectory, rescale units or reduce the step")
    return state
