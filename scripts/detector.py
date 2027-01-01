"""Recover one off-plane Newtonian point source from three relative accelerations.

Input the probe positions and the remaining accelerations after subtracting
known mutual gravity. Only differences of the readings enter.
See docs/triangle-detector.md for the hypotheses and error bound.
"""

from dataclasses import dataclass
from math import dist, isfinite, sqrt

from triangle import add, cross, dot, norm, scale, sub

PAIRS = ((0, 1), (1, 2), (2, 0))
TOL = 1e-11  # numerical rank decision, not a physical resolution guarantee


class Unresolved(ValueError):
    """The readings do not support this reconstruction."""


@dataclass(frozen=True)
class Detection:
    position: tuple
    mu: float  # gravitational parameter G times source mass
    method: str
    misfit: float  # largest pair residual in acceleration units
    bound: float | None  # location only, conditional on input error budget


def unit(x):
    length = norm(x)
    if not length or not isfinite(length):
        raise Unresolved("undefined direction")
    return scale(x, 1/length)


def field(source, points):
    """Acceleration per unit source parameter at each probe."""
    def pull(v):
        length = norm(v)
        if not length:
            raise Unresolved("point-source collision")
        return scale(v, length**-3)
    return tuple(pull(sub(source, p)) for p in points)


def differences(vectors):
    return tuple(sub(vectors[i], vectors[j]) for i,j in PAIRS)


def total(vectors):
    return tuple(map(sum, zip(*vectors)))


def solve_planes(points, edges, normals, noise):
    """Cramer's rule in a local frame, with a data-dependent error radius."""
    lengths = tuple(map(norm, normals))
    rows = tuple(map(unit, normals))
    dual = [cross(rows[j], rows[k]) for j,k in ((1,2),(2,0),(0,1))]
    det = dot(rows[0], dual[0])
    if abs(det) < TOL:
        raise Unresolved("planes almost linearly dependent")
    cols = [scale(c, 1/det) for c in dual]
    base = points[0]
    offset = total(scale(col, dot(row,sub(point,base)))
                   for col,row,point in zip(cols,rows,points))
    source = add(base, offset)
    if not noise:
        return source, None
    weights = [noise*norm(col)/length for col,length in zip(cols,lengths)]
    contraction = sum(w*norm(e) for w,e in zip(weights,edges))
    if contraction >= 1:
        raise Unresolved("measurement uncertainty too large for these planes")
    radius = sum(w*norm(cross(edge,sub(source,p)))
                 for w,edge,p in zip(weights,edges,points))/(1-contraction)
    return source, radius


def solve_tie(points, readings, normals, tied):
    """Two distinct planes determine a line. Invert the radial secant on it."""
    i,j = PAIRS[tied]
    c = 3-i-j
    n = unit(cross(normals[(tied+1)%3], normals[(tied+2)%3]))
    x = sub(points[i], points[c])
    d = sub(readings[i], readings[c])
    side = norm(x)
    # d = alpha*n - k*x. Project out the unknown component parallel to n.
    perp = sub(x, scale(n, dot(x,n)))
    k = -dot(d,perp)/dot(perp,perp)
    if k <= 0:
        raise Unresolved("nonpositive force coefficient")
    target = dot(add(d,scale(x,k)),n)/k

    def slope(t):
        # (1 - |n-t*x|^3)/t extended through t=0 without cancellation.
        r = norm(sub(n,scale(x,t)))
        return (2*dot(n,x)-t*side**2)*(1+r+r*r)/(1+r)

    lo,hi = -1/side,1/side
    for _ in range(60):
        if slope(lo) >= target >= slope(hi):
            break
        lo,hi = 2*lo,2*hi
    else:
        raise Unresolved("inverse range could not be bracketed")
    for _ in range(64):
        t = (lo+hi)/2
        if slope(t) > target:
            lo = t
        else:
            hi = t
    if abs(t)*side < TOL:
        raise Unresolved("source effectively at infinity")
    return add(points[c],scale(n,1/t))


def solve_axis(points, e, d, jump, normal):
    """All distances equal. Use the residual A-minus-B jerk jump per unit kick."""
    if jump is None:
        raise Unresolved("equal distances leave a line of possible sources")
    a,b,c = points
    x,y = sub(b,a),sub(c,a)
    # In-plane vector from A to the circumcenter.
    w = cross(x,y)
    arm = scale(add(scale(cross(y,w),dot(x,x)), scale(cross(w,x),dot(y,y))),
                .5/dot(w,w))
    k = -dot(e,d)/dot(e,e)
    ray = add(jump, scale(normal,k))
    den = dot(ray,arm)
    if abs(den) <= TOL*norm(arm)*norm(ray):
        raise Unresolved("no usable jerk jump")
    offset = scale(ray,dot(arm,arm)/den)
    # The ray direction alone cannot rule out an incompatible jump size.
    height = dot(offset,normal)
    predicted = scale(offset,3*k*height/dot(offset,offset))
    if (dist(ray,predicted) > 1e-8*abs(k) or
            dist(offset,add(arm,scale(normal,height))) > 1e-8*norm(offset)):
        raise Unresolved("jerk jump inconsistent with the circumcenter axis")
    return add(a,offset)


def locate(points, readings, *, noise=0., jump=None):
    """Return a candidate source and Gm, or raise Unresolved.

    Input readings may include any common acceleration. 'noise' bounds the
    Euclidean error of EACH PAIR DIFFERENCE after internal gravity removal.
    'jump' is the A-minus-B jump in external jerk divided by the signed change
    in A's speed along the oriented ABC normal. The tie rules require exact data.
    """
    if len(points)!=3 or len(readings)!=3 or not isfinite(noise) or noise<0:
        raise ValueError("expected three probes and a nonnegative noise bound")
    if jump is not None and noise:
        raise ValueError("kick correction requires exact readings")
    for v in (*points,*readings,*(() if jump is None else (jump,))):
        if len(v)!=3 or not all(map(isfinite,v)):
            raise ValueError("expected finite 3-vectors")
    edges = differences(points)
    spread = max(map(norm,edges))
    axis = cross(edges[0],edges[1])
    if norm(axis) <= TOL*spread**2:
        raise Unresolved("need a noncollinear triangle")
    measured = differences(readings)
    signal = max(map(norm,measured))
    if signal <= noise:
        raise Unresolved("no resolved differential signal")
    normals = [cross(e,d) for e,d in zip(edges,measured)]
    ties = [i for i,(e,n) in enumerate(zip(edges,normals))
            if norm(n) <= max(TOL*signal,noise)*norm(e)]
    bound = None
    if not ties:
        position,bound = solve_planes(points,edges,normals,noise)
        method = "three planes"
    elif noise:
        raise Unresolved("a plane is unresolved at this noise level")
    elif len(ties)==1:
        position = solve_tie(points,readings,normals,ties[0])
        method = "two planes"
    elif len(ties)==3:
        position = solve_axis(points,edges[0],measured[0],jump,unit(axis))
        method = "one kick"
    else:
        raise Unresolved("inconsistent plane ranks")
    if abs(dot(sub(position,points[0]),unit(axis))) <= TOL*spread:
        raise Unresolved("coplanar or nearly coplanar source")
    design = differences(field(position,points))
    denom = sum(dot(v,v) for v in design)
    if denom <= 0:
        raise Unresolved("no resolvable mass scale")
    mu = sum(dot(a,b) for a,b in zip(measured,design))/denom
    misfit = max(dist(a,scale(b,mu)) for a,b in zip(measured,design))
    if not isfinite(mu) or mu <= 0 or not isfinite(misfit):
        raise Unresolved("no positive point-source fit")
    if not noise and misfit > 1e-7*signal:
        raise Unresolved("inconsistent with a single off-plane point source")
    return Detection(position,mu,method,misfit,bound)
